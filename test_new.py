import importlib
import random
from pathlib import Path

import cv2
import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def build_tta_old(test_img_size, base):
    return [
        A.Compose(base),
        A.Compose([A.HorizontalFlip(p=1)] + base),
        A.Compose([A.VerticalFlip(p=1)] + base),
        A.Compose([A.GaussianBlur(blur_limit=3, p=1)] + base),
        A.Compose([A.MotionBlur(blur_limit=5, p=1)] + base),
        A.Compose([A.RandomGamma(gamma_limit=(80, 120), p=1)] + base),
        A.Compose([A.OpticalDistortion(distort_limit=0.05, p=1)] + base),
        A.Compose([A.RandomFog(p=1)] + base),
    ]


def build_tta_us(test_img_size, base):
    return [
        A.Compose(base),
        A.Compose([A.HorizontalFlip(p=1)] + base),
        A.Compose([A.VerticalFlip(p=1)] + base),
        A.Compose([A.GaussianBlur(blur_limit=3, p=1)] + base),
        A.Compose([A.MotionBlur(blur_limit=5, p=1)] + base),
        A.Compose([A.RandomGamma(gamma_limit=(80, 120), p=1)] + base),
        A.Compose([A.RandomResizedCrop((int(test_img_size), int(test_img_size)), scale=(0.6, 0.8), p=1)] + base[1:]),
        A.Compose([A.RandomResizedCrop((int(test_img_size), int(test_img_size)), scale=(0.6, 0.8), p=1)] + base[1:]),
        A.Compose([A.RandomResizedCrop((int(test_img_size), int(test_img_size)), scale=(0.6, 0.8), p=1)] + base[1:]),
    ]

def build_base(size):
    return [
        A.Resize(size, size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        A.ToTensorV2()
    ]

class TestDataset(Dataset):
    def __init__(self, img_size: int, tta=None):
        self.dataset = pd.read_csv('data/animals_sample.csv')
        base = build_base(img_size)
        if tta is None:
            self.transforms = [A.Compose(base)]
        else:
            if isinstance(tta[0], A.core.composition.Compose):
                self.transforms = tta
            else:
                self.transforms = [A.Compose(t + base) for t in tta]
        self.use_tta = len(self.transforms) > 1

    def __getitem__(self, idx: int):
        row = self.dataset.iloc[idx]
        img = cv2.imread('data/test/' + row.filename)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        outs = [t(image=img)['image'] for t in self.transforms]
        return torch.stack(outs) if self.use_tta else outs[0]

    def __len__(self):
        return len(self.dataset)

def load_model_from_run(run_id: str, model_name: str):
    artifact_dir = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="")
    ckpt_files = list(Path(artifact_dir).rglob("*.ckpt"))
    main_path = Path(artifact_dir) / "main.py"
    spec = importlib.util.spec_from_file_location("trained_main", main_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ModelOld = getattr(module, "Model")
    model = ModelOld(model_name=model_name, run_id=run_id)
    state = torch.load(str(ckpt_files[0]), map_location="cpu")
    model.load_state_dict(state["state_dict"])
    return model

def _predict_logits(model, loader, device, use_tta):
    out = []
    with torch.no_grad():
        for batch in loader:
            if use_tta:
                b, tta, c, h, w = batch.shape
                logits = model(batch.to(device).view(b * tta, c, h, w)).view(b, tta, -1).mean(dim=1)
            else:
                logits = model(batch.to(device))
            out.append(torch.softmax(logits, dim=1).cpu())
    return torch.cat(out, dim=0)

def infer(run_id: str, model_name: str, img_size: int, batch_size: int, tta=None, out_path: str = 'data/animals_submission.csv'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_from_run(run_id, model_name).to(device).eval()
    ds = TestDataset(img_size, tta=tta)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    logits = _predict_logits(model, loader, device, ds.use_tta)
    preds = torch.argmax(logits, dim=1).numpy()
    df = pd.read_csv('data/animals_sample.csv')
    df['label'] = preds
    df.to_csv(out_path, index=False)
    return out_path

if __name__ == "__main__":
    set_seed(5235)
    infer('1f8babe954f14d96a1f5bb1c1514f9cf', 'convnextv2_base.fcmae_ft_in22k_in1k', 288, 16, build_tta_old(288, base=build_base(288)))

