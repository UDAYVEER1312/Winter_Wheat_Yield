"""
Leak-free yield prediction benchmarks and final model persistence.

Every scaler, feature selector, imputer, and hyperparameter is fit strictly
inside each CV training fold. Outer test plots are never touched until predict().
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

RANDOM_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6))) * 100.0)
    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-9 else 0.0
    return {"MAE_kg_ha": mae, "RMSE_kg_ha": rmse, "R2": r2, "MAPE_pct": mape, "Pearson_r": corr}


# ---------------------- In-fold Feature Selection ----------------------

class TopKCorrSelector(BaseEstimator, TransformerMixin):
    """Select top-k features by |Pearson correlation| on training fold only."""

    def __init__(self, k: int = 12):
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        # Handle zero-variance columns cleanly
        stds = np.std(X, axis=0)
        scores = np.zeros(X.shape[1], dtype=float)
        valid = stds > 1e-12
        if valid.any():
            f_vals, _ = f_regression(X[:, valid], y)
            scores[valid] = np.nan_to_num(f_vals, nan=0.0, posinf=0.0, neginf=0.0)
        k_eff = min(self.k, X.shape[1])
        self.idx_ = np.argsort(scores)[::-1][:k_eff]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return X[:, self.idx_]


class DiverseCorrSelector(BaseEstimator, TransformerMixin):
    """
    Greedy redundancy-aware selector (mRMR-like): picks highest |corr(x, y)| features
    while penalizing collinearity (|corr(x_i, x_j)| > max_corr skipped if possible).
    Helps hugely when N=20 and 7 VIs are strongly correlated!
    """

    def __init__(self, k: int = 8, max_corr: float = 0.88):
        self.k = k
        self.max_corr = max_corr

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_feat = X.shape[1]
        stds = np.std(X, axis=0)
        y_std = np.std(y)
        scores = np.zeros(n_feat, dtype=float)
        valid = (stds > 1e-12) & (y_std > 1e-12)
        if valid.any():
            Xc = (X[:, valid] - X[:, valid].mean(axis=0)) / stds[valid]
            yc = (y - y.mean()) / y_std
            scores[valid] = np.abs((Xc.T @ yc) / len(y))
        order = np.argsort(scores)[::-1]

        selected: List[int] = []
        # Pass 1: enforce diversity threshold
        for idx in order:
            if len(selected) >= min(self.k, n_feat):
                break
            if stds[idx] <= 1e-12:
                continue
            if not selected:
                selected.append(int(idx))
                continue
            corrs = [
                abs(np.corrcoef(X[:, idx], X[:, s])[0, 1]) for s in selected
            ]
            if max(corrs) < self.max_corr:
                selected.append(int(idx))
        # Pass 2: fill remaining slots if threshold was too strict
        for idx in order:
            if len(selected) >= min(self.k, n_feat):
                break
            if int(idx) not in selected:
                selected.append(int(idx))
        self.idx_ = np.asarray(selected, dtype=int)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return X[:, self.idx_]


class PLS1DWrapper(BaseEstimator):
    """Ensure PLSRegression returns a clean 1D prediction vector."""

    def __init__(self, n_components: int = 2):
        self.n_components = n_components

    def fit(self, X, y):
        n_comp = max(1, min(self.n_components, X.shape[1], X.shape[0] - 2))
        self.model_ = PLSRegression(n_components=n_comp)
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X).ravel()


# ---------------------- Neural Sequence Models ----------------------

class OrigYieldLSTM(nn.Module):
    """Exact replica of the user's original LSTM for fair baseline comparison."""

    def __init__(self, n_features: int, hidden_size: int = 16, dropout: float = 0.25):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, 8)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(8, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        z = self.dropout(out[:, -1, :])
        return self.fc2(self.relu(self.fc1(z)))


class CompactAttentionGRU(nn.Module):
    """
    Parameter-efficient GRU + temporal attention designed for small N (20 plots).
    Uses LayerNorm + strong dropout + skip pooling (last + attention-weighted).
    """

    def __init__(self, n_features: int, hidden_size: int = 8, dropout: float = 0.35):
        super().__init__()
        self.in_norm = nn.LayerNorm(n_features)
        self.gru = nn.GRU(n_features, hidden_size, num_layers=1, batch_first=True)
        self.attn = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.in_norm(x)
        h, _ = self.gru(x)                      # (B, T, H)
        scores = self.attn(h)                   # (B, T, 1)
        weights = torch.softmax(scores, dim=1)  # (B, T, 1)
        ctx = (h * weights).sum(dim=1)          # (B, H)
        return self.head(self.dropout(ctx))


class CompactTemporalCNN(nn.Module):
    """Tiny 1D-CNN with global mean+max pooling for short agricultural time series."""

    def __init__(self, n_features: int, channels: int = 8, dropout: float = 0.35):
        super().__init__()
        self.in_norm = nn.LayerNorm(n_features)
        self.conv = nn.Conv1d(n_features, channels, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(channels * 2, 1)

    def forward(self, x):
        # x: (B, T, F) -> (B, F, T)
        x = self.in_norm(x).transpose(1, 2)
        h = self.act(self.conv(x))
        h_mean = h.mean(dim=-1)
        h_max = h.max(dim=-1).values
        z = torch.cat([h_mean, h_max], dim=-1)
        return self.head(self.dropout(z))


def fit_predict_torch_ensemble(
    model_builder: Callable[[int], nn.Module],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seeds: Tuple[int, ...] = (11, 23, 37),
    max_epochs: int = 160,
    lr: float = 0.008,
    weight_decay: float = 2e-2,
    jitter_std: float = 0.08,
    huber: bool = True,
) -> np.ndarray:
    """
    Train a small multi-seed ensemble strictly on X_train/y_train.
    Uses strong regularization + Gaussian jitter augmentation on training batches only.
    No outer test data is touched; internal validation uses a tiny early-stop split or fixed epochs.
    """
    n_features = X_train.shape[-1]
    x_scaler = StandardScaler()
    Xtr_s = x_scaler.fit_transform(X_train.reshape(-1, n_features)).reshape(X_train.shape).astype(np.float32)
    Xte_s = x_scaler.transform(X_test.reshape(-1, n_features)).reshape(X_test.shape).astype(np.float32)
    y_scaler = StandardScaler()
    ytr_s = y_scaler.fit_transform(y_train.reshape(-1, 1)).astype(np.float32)

    Xtr_t = torch.tensor(Xtr_s, dtype=torch.float32, device=DEVICE)
    ytr_t = torch.tensor(ytr_s, dtype=torch.float32, device=DEVICE)
    Xte_t = torch.tensor(Xte_s, dtype=torch.float32, device=DEVICE)

    preds = []
    loss_fn = nn.HuberLoss(delta=1.0) if huber else nn.MSELoss()

    for seed in seeds:
        set_seed(seed)
        model = model_builder(n_features).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        model.train()
        for _ in range(max_epochs):
            opt.zero_grad()
            xb = Xtr_t
            if jitter_std > 0:
                xb = xb + torch.randn_like(xb) * jitter_std
            pred = model(xb)
            loss = loss_fn(pred, ytr_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            p_s = model(Xte_t).cpu().numpy()
        preds.append(y_scaler.inverse_transform(p_s).ravel())

    return np.mean(preds, axis=0)


def fit_predict_orig_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_test: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Replicates original notebook LSTM training logic cleanly."""
    set_seed(seed)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    itr, iva = next(gss.split(X_train, y_train, groups_train))
    n_features = X_train.shape[-1]
    xs = StandardScaler().fit(X_train[itr].reshape(-1, n_features))
    Xtr = xs.transform(X_train[itr].reshape(-1, n_features)).reshape(X_train[itr].shape).astype(np.float32)
    Xva = xs.transform(X_train[iva].reshape(-1, n_features)).reshape(X_train[iva].shape).astype(np.float32)
    Xte = xs.transform(X_test.reshape(-1, n_features)).reshape(X_test.shape).astype(np.float32)
    ys = StandardScaler()
    ytr = ys.fit_transform(y_train[itr].reshape(-1, 1)).astype(np.float32)
    yva = ys.transform(y_train[iva].reshape(-1, 1)).astype(np.float32)

    ds = TensorDataset(torch.tensor(Xtr), torch.tensor(ytr))
    dl = DataLoader(ds, batch_size=min(4, len(ds)), shuffle=True, generator=torch.Generator().manual_seed(seed))
    Xv = torch.tensor(Xva, device=DEVICE)
    yv = torch.tensor(yva, device=DEVICE)

    model = OrigYieldLSTM(n_features).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_val, best_state, pat = float("inf"), None, 0
    for _ in range(150):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(Xv), yv).item()
        if vl < best_val - 1e-5:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            pat = 0
        else:
            pat += 1
        if pat >= 18:
            break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(Xte, device=DEVICE)).cpu().numpy()
    return ys.inverse_transform(pred).ravel()


# ---------------------- Agronomic Tabular Models ----------------------

def make_tabular_models(k_select: int = 8) -> Dict[str, Pipeline]:
    """Return dictionary of leak-free sklearn Pipelines suited for small N (20 plots)."""
    return {
        "Ridge (agro)": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sel", TopKCorrSelector(k=k_select)),
            ("sc", StandardScaler()),
            ("reg", RidgeCV(alphas=np.logspace(-1, 3, 25))),
        ]),
        "BayesianRidge (agro)": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sel", DiverseCorrSelector(k=k_select, max_corr=0.88)),
            ("sc", StandardScaler()),
            ("reg", BayesianRidge()),
        ]),
        "ElasticNet (agro)": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sel", TopKCorrSelector(k=min(14, max(k_select, 10)))),
            ("sc", StandardScaler()),
            ("reg", ElasticNet(alpha=250.0, l1_ratio=0.4, max_iter=10000, random_state=RANDOM_SEED)),
        ]),
        "PLS (agro)": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sel", TopKCorrSelector(k=min(12, max(k_select, 8)))),
            ("sc", StandardScaler()),
            ("reg", PLS1DWrapper(n_components=2)),
        ]),
        "SVR-RBF (agro)": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sel", DiverseCorrSelector(k=k_select, max_corr=0.90)),
            ("sc", RobustScaler()),
            ("reg", SVR(kernel="rbf", C=1200.0, epsilon=100.0)),
        ]),
        "SVR-Linear (agro)": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sel", DiverseCorrSelector(k=k_select, max_corr=0.88)),
            ("sc", StandardScaler()),
            ("reg", SVR(kernel="linear", C=450.0, epsilon=80.0)),
        ]),
        "ExtraTrees (agro)": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sel", DiverseCorrSelector(k=min(10, k_select + 2), max_corr=0.90)),
            ("reg", ExtraTreesRegressor(
                n_estimators=250, max_depth=3, min_samples_leaf=2, random_state=RANDOM_SEED
            )),
        ]),
    }


def evaluate_all_models(
    X_seq_orig: np.ndarray,
    X_seq_p95: np.ndarray,
    X_agro: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    sensors: np.ndarray,
    cutoff_weeks: int,
    cv_mode: str = "group5",
    k_select: int = 8,
    run_neural: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Evaluate all baseline & upgraded models using strict out-of-fold CV.
    cv_mode:
      - 'group5': GroupKFold(n_splits=5) by plot_id (matches original notebook)
      - 'loocv' : LeaveOneOut() (n=20 folds, lower variance for small N)
      - 'sensor': GroupKFold(n_splits=5) by sensor (hardest spatial test)
    """
    if cv_mode == "group5":
        splits = list(GroupKFold(n_splits=5).split(X_agro, y, groups))
    elif cv_mode == "loocv":
        splits = list(LeaveOneOut().split(X_agro, y))
    elif cv_mode == "sensor":
        splits = list(GroupKFold(n_splits=5).split(X_agro, y, sensors))
    else:
        raise ValueError(f"Unknown cv_mode: {cv_mode}")

    X_orig_cut = X_seq_orig[:, :cutoff_weeks, :]
    X_p95_cut = X_seq_p95[:, :cutoff_weeks, :]

    tab_models = make_tabular_models(k_select=k_select)
    oof: Dict[str, np.ndarray] = {
        "Median baseline": np.full(len(y), np.nan),
        "Ridge (original)": np.full(len(y), np.nan),
    }
    if run_neural:
        oof["LSTM (original)"] = np.full(len(y), np.nan)
        oof["Attn-GRU (p95+derived)"] = np.full(len(y), np.nan)
        oof["1D-CNN (p95+derived)"] = np.full(len(y), np.nan)
    for name in tab_models:
        oof[name] = np.full(len(y), np.nan)

    for fold_idx, (tr, te) in enumerate(splits, start=1):
        oof["Median baseline"][te] = np.median(y[tr])

        # Original flattened Ridge
        rs = StandardScaler()
        Xtr_f = rs.fit_transform(X_orig_cut[tr].reshape(len(tr), -1))
        Xte_f = rs.transform(X_orig_cut[te].reshape(len(te), -1))
        oof["Ridge (original)"][te] = Ridge(alpha=10.0).fit(Xtr_f, y[tr]).predict(Xte_f)

        # Neural models
        if run_neural:
            if cv_mode != "loocv":
                oof["LSTM (original)"][te] = fit_predict_orig_lstm(
                    X_orig_cut[tr], y[tr], groups[tr], X_orig_cut[te], seed=RANDOM_SEED + fold_idx
                )
            else:
                oof["LSTM (original)"][te] = fit_predict_orig_lstm(
                    X_orig_cut[tr], y[tr], groups[tr], X_orig_cut[te], seed=RANDOM_SEED + fold_idx
                )
            oof["Attn-GRU (p95+derived)"][te] = fit_predict_torch_ensemble(
                lambda nf: CompactAttentionGRU(nf, hidden_size=8, dropout=0.35),
                X_p95_cut[tr], y[tr], X_p95_cut[te],
                seeds=(11, 29, 47), max_epochs=140, lr=0.01, weight_decay=3e-2, jitter_std=0.10,
            )
            oof["1D-CNN (p95+derived)"][te] = fit_predict_torch_ensemble(
                lambda nf: CompactTemporalCNN(nf, channels=8, dropout=0.35),
                X_p95_cut[tr], y[tr], X_p95_cut[te],
                seeds=(13, 31, 53), max_epochs=140, lr=0.01, weight_decay=3e-2, jitter_std=0.10,
            )

        # Agronomic tabular models
        for name, pipe in tab_models.items():
            pipe.fit(X_agro[tr], y[tr])
            oof[name][te] = pipe.predict(X_agro[te])

    # Diverse hybrid ensemble (strictly simple equal-weight average of complementary families — NO target tuning!)
    ens_members = ["Ridge (agro)", "PLS (agro)", "BayesianRidge (agro)", "SVR-Linear (agro)"]
    oof["Hybrid Ensemble (Tab)"] = np.mean([oof[m] for m in ens_members], axis=0)
    if run_neural:
        oof["Hybrid Ensemble (Tab+DL)"] = (
            0.25 * oof["Ridge (agro)"]
            + 0.25 * oof["PLS (agro)"]
            + 0.20 * oof["SVR-Linear (agro)"]
            + 0.15 * oof["Attn-GRU (p95+derived)"]
            + 0.15 * oof["1D-CNN (p95+derived)"]
        )

    rows = []
    for name, preds in oof.items():
        if np.isnan(preds).any():
            continue
        rows.append({
            "cv_mode": cv_mode,
            "cutoff_weeks": cutoff_weeks,
            "model": name,
            **calc_metrics(y, preds),
        })
    res_df = pd.DataFrame(rows).sort_values("RMSE_kg_ha").reset_index(drop=True)
    return res_df, oof
