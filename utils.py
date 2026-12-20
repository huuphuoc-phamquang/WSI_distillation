"""Tiện ích dùng chung cho train.py và inference.py."""
import random

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score


def load_config(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get_device(name="auto"):
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def entropy_from_logits(logits):
    """Entropy của softmax hai lớp, chuẩn hóa về [0, 1]."""
    p = torch.softmax(torch.as_tensor(logits, dtype=torch.float32), -1).numpy()
    return (-(p * np.log(np.clip(p, 1e-8, 1.0))).sum(-1) / np.log(2.0)).astype(np.float32)


def class_norm_weight(entropy, y):
    """w(H_t) = 1 - H_t, chuẩn hóa trong từng lớp để không làm giảm trọng số của lớp thiểu số."""
    w = 1.0 - entropy
    out = np.zeros_like(w)
    for c in (0, 1):
        m = y == c
        out[m] = w[m] / (w[m].mean() + 1e-8)
    return out.astype(np.float32)


def bootstrap(y, score, ref=None, n_boot=2000, seed=0):
    """AUC điểm và KTC 95% (percentile bootstrap). Nếu có ref: thêm hiệu AUC score - ref trên cùng mẫu bootstrap."""
    rng = np.random.default_rng(seed)
    auc, diff = [], []
    while len(auc) < n_boot:
        b = rng.integers(0, len(y), len(y))
        if y[b].min() == y[b].max():
            continue
        auc.append(roc_auc_score(y[b], score[b]))
        if ref is not None:
            diff.append(auc[-1] - roc_auc_score(y[b], ref[b]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {"auc": float(roc_auc_score(y, score)), "auc_ci": ci(auc)}
    if ref is not None:
        out.update(diff=float(out["auc"] - roc_auc_score(y, ref)), diff_ci=ci(diff))
    return out


if __name__ == "__main__":   # self-check nhỏ: python utils.py
    yy = np.array([0, 0, 0, 1, 1, 1, 1])
    w = class_norm_weight(np.array([0.1, 0.5, 0.3, 0.2, 0.2, 0.6, 0.0], np.float32), yy)
    assert abs(w[yy == 0].mean() - 1) < 1e-5 and abs(w[yy == 1].mean() - 1) < 1e-5
    assert abs(entropy_from_logits([[0.0, 0.0]])[0] - 1) < 1e-6
    assert bootstrap(yy, yy.astype(float), n_boot=50)["auc"] == 1.0
    print("utils: ok")
