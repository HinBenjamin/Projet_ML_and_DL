from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import NotFittedError
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from amr.data.schemas import as_binary_labels


class TorchMLPClassifier:
    """Binary MLP matching the notebook architecture and early-stopping loop."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] | list[int] = (512, 128, 32),
        dropout: tuple[float, ...] | list[float] = (0.3, 0.2, 0.0),
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        max_epochs: int = 200,
        patience: int = 15,
        random_state: int | None = None,
    ) -> None:
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state

    def _validate_X(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if hasattr(self, "feature_names_in_") and list(X.columns) != list(
                self.feature_names_in_
            ):
                raise ValueError("X columns must match the training feature names and order")
            return X.to_numpy(dtype=np.float32)
        return np.asarray(X, dtype=np.float32)

    def _build_network(self, n_features: int) -> nn.Module:
        if len(self.hidden_dims) != len(self.dropout):
            raise ValueError("dropout must have one value per hidden layer")
        layers: list[nn.Module] = []
        in_dim = n_features
        last = len(self.hidden_dims) - 1
        for i, (hidden, drop) in enumerate(zip(self.hidden_dims, self.dropout, strict=True)):
            layers.append(nn.Linear(in_dim, int(hidden)))
            if i < last:
                layers.append(nn.BatchNorm1d(int(hidden)))
            layers.extend([nn.ReLU(), nn.Dropout(float(drop))])
            in_dim = int(hidden)
        layers.append(nn.Linear(in_dim, 1))
        return nn.Sequential(*layers)

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        eval_set: tuple[pd.DataFrame | np.ndarray, pd.Series | np.ndarray] | None = None,
    ) -> TorchMLPClassifier:
        torch.set_num_threads(1)
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        X_np = self._validate_X(X)
        y_np = as_binary_labels(y, "y").astype(np.int64)
        if len(X_np) != len(y_np):
            raise ValueError("X and y must have the same length")
        self.n_features_in_ = X_np.shape[1]

        if eval_set is None:
            idx = np.arange(len(y_np))
            stratify = y_np if np.unique(y_np).size == 2 and np.bincount(y_np).min() >= 2 else None
            fit_idx, eval_idx = train_test_split(
                idx,
                test_size=0.15,
                random_state=self.random_state,
                stratify=stratify,
            )
            X_fit, y_fit = X_np[fit_idx], y_np[fit_idx]
            X_eval, y_eval = X_np[eval_idx], y_np[eval_idx]
        else:
            X_fit, y_fit = X_np, y_np
            X_eval_raw, y_eval_raw = eval_set
            X_eval = self._validate_X(X_eval_raw)
            y_eval = as_binary_labels(y_eval_raw, "eval_set y").astype(np.int64)

        if self.random_state is not None:
            torch.manual_seed(int(self.random_state))
        generator = torch.Generator().manual_seed(
            0 if self.random_state is None else int(self.random_state)
        )
        device = torch.device("cpu")
        model = self._build_network(self.n_features_in_).to(device)
        n_pos = int(y_fit.sum())
        n_neg = int(len(y_fit) - n_pos)
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(self.lr), weight_decay=float(self.weight_decay)
        )

        train_tensor = TensorDataset(
            torch.tensor(X_fit, dtype=torch.float32),
            torch.tensor(y_fit, dtype=torch.float32),
        )
        loader = DataLoader(
            train_tensor,
            batch_size=min(int(self.batch_size), max(len(X_fit), 1)),
            shuffle=True,
            generator=generator,
        )
        X_eval_t = torch.tensor(X_eval, dtype=torch.float32)

        best_pr = -1.0
        best_state: dict[str, Any] | None = None
        patience_left = int(self.patience)
        best_epoch = 0
        for epoch in range(int(self.max_epochs)):
            model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = model(xb.to(device)).squeeze(1)
                loss = criterion(logits, yb.to(device))
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                eval_logits = model(X_eval_t.to(device)).squeeze(1)
                eval_proba = torch.sigmoid(eval_logits).cpu().numpy()
            pr_auc = float(average_precision_score(y_eval, eval_proba))
            if pr_auc > best_pr:
                best_pr = pr_auc
                best_epoch = epoch
                patience_left = int(self.patience)
                best_state = copy.deepcopy(model.state_dict())
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self.model_ = model
        self.best_val_pr_auc_ = best_pr
        self.best_epoch_ = best_epoch
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not hasattr(self, "model_"):
            raise NotFittedError("This TorchMLPClassifier instance is not fitted yet")
        X_np = self._validate_X(X)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.tensor(X_np, dtype=torch.float32)).squeeze(1)
            proba = torch.sigmoid(logits).cpu().numpy().astype(float)
        return np.column_stack([1.0 - proba, proba])

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
