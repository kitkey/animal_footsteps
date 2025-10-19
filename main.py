import io
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from matplotlib import pyplot as plt
from pytorch_lightning.utilities.types import OptimizerLRScheduler, STEP_OUTPUT
from timm.data import Mixup
from torch import nn

from data_proc import ImageDataModule, ImageDataset
import timm
import pytorch_lightning as pl
import torchmetrics
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import MLFlowLogger
import mlflow
from pytorch_lightning.callbacks import ModelCheckpoint
import seaborn as sns

from torchmetrics import MeanMetric
import torch.nn.functional as F

from torchmetrics.classification import MulticlassConfusionMatrix, MulticlassPrecision, MulticlassRecall

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class Model(pl.LightningModule):
    def __init__(self, model_name: str, run_id = None, num_classes: int = 6):
        super().__init__()
        self.save_hyperparameters()

        self.model_backbone = timm.create_model(model_name, pretrained=True)
        in_features = self.model_backbone.head.fc.in_features
        self.model_backbone.head.fc = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, 512),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes)
        )

        self.mixup = Mixup(
            mixup_alpha=0.6,
            cutmix_alpha=0.4,
            prob=0.5,
            switch_prob=0.5,
            mode='batch',
            label_smoothing=0.01,
            num_classes=num_classes
        )
        self.loss = nn.CrossEntropyLoss(weight=torch.as_tensor([1, 1, 4, 2, 2, 1.]), label_smoothing=0.1)

        self.val_nll = MeanMetric()
        self.val_brier = MeanMetric()

        self.train_f1_micro = torchmetrics.classification.F1Score(task="multiclass", num_classes=num_classes, average='micro')
        self.train_f1_macro = torchmetrics.classification.F1Score(task="multiclass", num_classes=num_classes, average='macro')

        self.val_f1_micro = torchmetrics.classification.F1Score(task="multiclass", num_classes=num_classes, average='micro')
        self.val_f1_macro = torchmetrics.classification.F1Score(task="multiclass", num_classes=num_classes, average='macro')

        self.val_confmat = MulticlassConfusionMatrix(num_classes=num_classes)
        self.val_precision = MulticlassPrecision(num_classes=num_classes, average=None)
        self.val_recall = MulticlassRecall(num_classes=num_classes, average=None)

        self.num_classes = num_classes
        self.run_id = run_id
    def forward(self, x) -> Any:
        return self.model_backbone(x)

    def training_step(self, batch, batch_idx):
        x, y_c = batch
        x, y = self.mixup(x, y_c)
        logits = self.forward(x)
        loss = self.loss(logits, y)
        preds = torch.argmax(logits, dim=1)
        self.train_f1_micro.update(preds, y_c)
        self.train_f1_macro.update(preds, y_c)
        self.log("train/loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss(logits, y)
        preds = torch.argmax(logits, dim=1)

        self.val_f1_micro.update(preds, y)
        self.val_f1_macro.update(preds, y)
        self.val_confmat.update(preds, y)
        self.val_precision.update(preds, y)
        self.val_recall.update(preds, y)

        nll_raw = F.cross_entropy(logits, y, reduction='mean')
        self.val_nll.update(nll_raw.detach())

        probs = torch.softmax(logits, dim=1)
        oh = F.one_hot(y, num_classes=self.num_classes).float()
        brier = torch.mean(torch.sum((probs - oh) ** 2, dim=1))
        self.val_brier.update(brier.detach())


        self.log("val/loss", loss, prog_bar=True)

    def on_validation_epoch_end(self):
        classes = ['bear', 'bird', 'cat', 'dog', 'leopard', 'otter']
        self.log("val/f1_micro", self.val_f1_micro.compute(), prog_bar=True)
        self.log("val/f1_macro", self.val_f1_macro.compute(), prog_bar=True)

        cm = self.val_confmat.compute().cpu().numpy()
        df_cm = pd.DataFrame(cm, index=classes, columns=classes)

        prec = self.val_precision.compute().cpu().numpy()
        rec = self.val_recall.compute().cpu().numpy()

        self.log("val/nll", self.val_nll.compute(), prog_bar=True)
        self.log("val/brier", self.val_brier.compute())


        df_stats = pd.DataFrame({
            "precision": prec,
            "recall": rec,
            "errors": cm.sum(axis=1) - np.diag(cm),
            "error_rate": (cm.sum(axis=1) - np.diag(cm)) / cm.sum(axis=1)
        })
        epoch_num = self.current_epoch


        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(df_cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        plt.ylabel("True label")
        plt.xlabel("Predicted label")

        buf = io.BytesIO()
        plt.savefig(buf, format="png")
        buf.seek(0)
        img = Image.open(buf)

        mlflow.MlflowClient().log_image(
            run_id=self.run_id,
            image=img,
            artifact_file=f"confusion_matrix/epoch_{self.current_epoch:03d}.png"
        )
        plt.close(fig)


        mlflow.log_text(df_stats.to_csv(), artifact_file=f"per_class_stats/epoch_{epoch_num:03d}.csv", run_id=self.run_id)

        self.val_nll.reset()
        self.val_brier.reset()
        self.val_f1_micro.reset()
        self.val_f1_macro.reset()
        self.val_confmat.reset()
        self.val_precision.reset()
        self.val_recall.reset()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-4)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=10,
            T_mult=1,
            eta_min=1.5e-5
        )
        return [optimizer], [lr_scheduler]


if __name__ == '__main__':
    params = {
        "img_train_size": 224,
        "img_val_size": 288,
        "model_name": 'convnextv2_base.fcmae_ft_in22k_in1k',
        "sampler": None,
        "seed": 53231,
        "train_batch_size": 4,
        "val_batch_size": 16,
        "accumulate_grad_batches": 64,
        "epochs": 40,
        "run_name": 'V1.0.0',
        "num_classes": 6
    }
    set_seed(params["seed"])

    checkpoint_callback = ModelCheckpoint(
        monitor="val/nll", mode="min", save_top_k=1,
        filename="best-model-{epoch:02d}-{val_nll:.4f}"
    )

    mlf_logger = MLFlowLogger(experiment_name="num3", log_model=True, run_name=params['run_name'])
    mlflow.log_artifact("main.py", run_id=mlf_logger.run_id)
    mlflow.log_artifact("data_proc.py", run_id=mlf_logger.run_id)
    mlflow.log_params(params, run_id=mlf_logger.run_id)
    model = Model(model_name=params["model_name"], num_classes=params["num_classes"], run_id=mlf_logger.run_id)
    datamodule = ImageDataModule(train_img_size=params["img_train_size"], val_img_size=params["img_val_size"], train_batch_size=params["train_batch_size"], val_batch_size=params["val_batch_size"])
    trainer = Trainer(logger=mlf_logger, callbacks=[checkpoint_callback], max_epochs=params["epochs"], accumulate_grad_batches=params["accumulate_grad_batches"])
    trainer.fit(model=model, datamodule=datamodule)