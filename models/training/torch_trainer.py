"""PyTorch / Braindecode neural EEG decoder trainer with checkpointing and profiling."""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from braindecode.models import ATCNet, EEGConformer, EEGNet, ShallowFBCSPNet
from torch.utils.data import DataLoader, TensorDataset


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class TrainConfig:
    arch: str = "eegnet"
    epochs: int = 30
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-3
    patience: int = 7
    seed: int = 42
    device: str = "cpu"


class TorchEEGDecoder:
    """Unified wrapper around Braindecode architectures (EEGNet, ShallowFBCSPNet, Conformer, ATCNet)."""

    def __init__(
        self,
        n_chans: int,
        n_outputs: int,
        n_times: int,
        sfreq: float = 250.0,
        config: TrainConfig | None = None,
    ) -> None:
        self.cfg = config or TrainConfig()
        self.name = f"torch_{self.cfg.arch.lower()}"
        self.n_chans = n_chans
        self.n_outputs = n_outputs
        self.n_times = n_times
        self.sfreq = sfreq
        self.device = torch.device(self.cfg.device)
        self._ch_mean: np.ndarray | None = None
        self._ch_std: np.ndarray | None = None
        self.history: list[dict[str, float]] = []

        _set_seed(self.cfg.seed)
        self.model = self._build_model().to(self.device)

    def _build_model(self) -> nn.Module:
        arch = self.cfg.arch.lower()
        if arch == "eegnet":
            return EEGNet(
                n_chans=self.n_chans,
                n_outputs=self.n_outputs,
                n_times=self.n_times,
                drop_prob=0.35,
                final_layer_with_constraint=True,
            )
        if arch == "shallow":
            return ShallowFBCSPNet(
                n_chans=self.n_chans,
                n_outputs=self.n_outputs,
                n_times=self.n_times,
                final_conv_length="auto",
            )
        if arch == "conformer":
            # Braindecode renamed these arguments in its newer constructor.
            attention = (
                {"num_layers": 2, "num_heads": 4}
                if "num_layers" in inspect.signature(EEGConformer).parameters
                else {"att_depth": 2, "att_heads": 4}
            )
            return EEGConformer(
                n_chans=self.n_chans,
                n_outputs=self.n_outputs,
                n_times=self.n_times,
                n_filters_time=24,
                **attention,
            )
        if arch == "atcnet":
            return ATCNet(
                n_chans=self.n_chans,
                n_outputs=self.n_outputs,
                n_times=self.n_times,
                sfreq=self.sfreq,
            )
        raise ValueError(f"Unsupported architecture '{self.cfg.arch}'.")

    def _fit_scaler(self, X: np.ndarray) -> np.ndarray:
        self._ch_mean = X.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        self._ch_std = (X.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)
        return (X - self._ch_mean) / self._ch_std

    def _apply_scaler(self, X: np.ndarray) -> np.ndarray:
        if self._ch_mean is None or self._ch_std is None:
            return X.astype(np.float32)
        return ((X - self._ch_mean) / self._ch_std).astype(np.float32)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> TorchEEGDecoder:
        _set_seed(self.cfg.seed)
        Xn = self._fit_scaler(X_train.astype(np.float32))
        yn = y_train.astype(np.int64)

        # Class-balanced weights (essential for imbalanced P300 target/non-target ratios)
        counts = np.bincount(yn, minlength=self.n_outputs).astype(np.float64)
        weights = np.where(counts > 0, len(yn) / (self.n_outputs * np.maximum(counts, 1.0)), 1.0)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=self.device))

        ds = TensorDataset(torch.from_numpy(Xn), torch.from_numpy(yn))
        loader = DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=True, drop_last=False)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.cfg.epochs)

        best_val_loss = float("inf")
        best_state = None
        stale = 0

        Xv_t = None
        yv_t = None
        if X_val is not None and y_val is not None and len(X_val) > 0:
            Xv_t = torch.from_numpy(self._apply_scaler(X_val.astype(np.float32))).to(self.device)
            yv_t = torch.from_numpy(y_val.astype(np.int64)).to(self.device)

        for ep in range(1, self.cfg.epochs + 1):
            self.model.train()
            train_loss = 0.0
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                out = self.model(xb)
                loss = criterion(out, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                optimizer.step()
                train_loss += float(loss.item()) * len(xb)
            scheduler.step()
            train_loss /= max(len(Xn), 1)

            val_loss = train_loss
            if Xv_t is not None and yv_t is not None:
                self.model.eval()
                with torch.no_grad():
                    val_logits = self.model(Xv_t)
                    val_loss = float(criterion(val_logits, yv_t).item())

            self.history.append({"epoch": float(ep), "train_loss": train_loss, "val_loss": val_loss})
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= self.cfg.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict_logits(self, X: np.ndarray) -> tuple[np.ndarray, float]:
        self.model.eval()
        Xn = self._apply_scaler(X.astype(np.float32))
        tensor_x = torch.from_numpy(Xn).to(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(tensor_x).cpu().numpy().astype(np.float64)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return logits, elapsed_ms / max(len(X), 1)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arch": self.cfg.arch,
                "n_chans": self.n_chans,
                "n_outputs": self.n_outputs,
                "n_times": self.n_times,
                "sfreq": self.sfreq,
                "ch_mean": self._ch_mean,
                "ch_std": self._ch_std,
                "state_dict": self.model.state_dict(),
                "history": self.history,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> TorchEEGDecoder:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = TrainConfig(arch=ckpt["arch"], device=device)
        dec = cls(
            n_chans=ckpt["n_chans"],
            n_outputs=ckpt["n_outputs"],
            n_times=ckpt["n_times"],
            sfreq=ckpt["sfreq"],
            config=cfg,
        )
        dec._ch_mean = ckpt["ch_mean"]
        dec._ch_std = ckpt["ch_std"]
        dec.model.load_state_dict(ckpt["state_dict"])
        dec.history = ckpt.get("history", [])
        return dec
