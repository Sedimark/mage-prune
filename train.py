from crossformer.model.crossformer import CrossFormer
from crossformer.data_tools.data_interface import DataInterface
from crossformer.utils.tools import Preprocessor, Postprocessor
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch import Trainer
import pandas as pd
import torch

cfg = {
    "data_dim": 8,
    "in_len": 96,
    "out_len": 24,
    "seg_len": 2,
    "window_size": 4,
    "factor": 10,
    "model_dim": 256,
    "feedforward_dim": 512,
    "head_num": 4,
    "layer_num": 2,
    "dropout": 0.2,
    "baseline": False,
    "learning_rate": 0.1,
    "batch_size": 32,
    "csv_path": "demo.csv",
    "split": [0.7, 0.2, 0.1],
    "seed": 2024,
    "accelerator": "auto",
    "min_epochs": 1,
    "max_epochs": 100,
    "precision": 32,
    "patience": 15,
    "num_workers": 31,
    "tracking_uri": "http://localhost:5000",
    "registry_uri": "http://localhost:5000",
    "experiment_name": "air",
    "method": "minmax",
    "per_feature": True,
}

# callbacks
model_ckpt = ModelCheckpoint(
    monitor="val_SCORE",
    mode="min",
    save_top_k=1,
    save_weights_only=False,
)

early_stop = EarlyStopping(
    monitor="val_SCORE",
    patience=cfg["patience"],
    mode="min",
)

# trainer
trainer = Trainer(
    accelerator=cfg["accelerator"],
    precision=cfg["precision"],
    min_epochs=cfg["min_epochs"],
    max_epochs=cfg["max_epochs"],
    check_val_every_n_epoch=1,
    fast_dev_run=False,
    callbacks=[model_ckpt, early_stop],
)


df = pd.read_csv(cfg["csv_path"])

# init model & data
model = CrossFormer(cfg=cfg)
data = DataInterface(df, **cfg)

trainer.fit(model, data)
torch.save(model, "model.pth")
