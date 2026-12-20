"""Nạp dữ liệu: danh sách ca, túi patch WSI (cho thầy), đặc trưng CT và batch (cho trò)."""
import glob
import os

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset, TensorDataset


def load_cohort(path):
    df = pd.read_csv(path)
    assert {"case_id", "source", "label"} <= set(df.columns), "cohort.csv cần các cột case_id, source, label"
    return df


def make_folds(y, n_folds, seed):
    """Fold phân tầng theo nhãn, cố định theo seed."""
    fold = np.zeros(len(y), dtype=int)
    for k, (_, va) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)):
        fold[va] = k
    return fold


def load_bags(case_ids, wsi_dir, blur_threshold):
    """Gộp các slide của mỗi bệnh nhân thành một túi patch (float16), bỏ patch mờ."""
    bags = {}
    for cid in case_ids:
        files = sorted(glob.glob(os.path.join(wsi_dir, f"{cid}*.h5")))
        assert files, f"Không có file WSI cho {cid} trong {wsi_dir}"
        parts = []
        for f in files:
            with h5py.File(f, "r") as h:
                feats, blur = h["feats"][:], h["blur"][:]
            keep = blur >= blur_threshold
            parts.append(feats[keep] if keep.any() else feats)
        bags[cid] = np.concatenate(parts, axis=0)
    return bags


class BagDataset(Dataset):
    """Mỗi phần tử là túi patch của một bệnh nhân. Khi train: lấy mẫu tối đa max_patches rồi bỏ ngẫu nhiên patch_dropout."""

    def __init__(self, ids, y, bags, train=False, max_patches=4096, patch_dropout=0.2, seed=0):
        self.ids, self.y, self.bags, self.train = ids, y, bags, train
        self.max_patches, self.patch_dropout = max_patches, patch_dropout
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        arr = self.bags[self.ids[i]]
        if self.train:
            if len(arr) > self.max_patches:
                arr = arr[self.rng.choice(len(arr), self.max_patches, replace=False)]
            if self.patch_dropout > 0 and len(arr) > 32:
                keep = max(32, int(len(arr) * (1.0 - self.patch_dropout)))
                arr = arr[self.rng.choice(len(arr), keep, replace=False)]
        return torch.from_numpy(arr).float(), torch.tensor(int(self.y[i]))


def load_ct_features(path, agg="mean"):
    """Trả về {case_id: vector}. Key có dạng 'case' hoặc 'case|side'; các thận của cùng ca được gộp bằng agg."""
    z = np.load(path, allow_pickle=True)
    by = {}
    for k, v in zip(z["keys"], z["feats"]):
        by.setdefault(str(k).split("|")[0], []).append(v.astype(np.float32))
    f = np.max if agg == "max" else np.mean
    return {c: f(vs, axis=0) for c, vs in by.items()}


def read_npy_features(file, d_in):
    """Đọc file .npy do người dùng tải lên: không dùng pickle, chỉ nhận số hữu hạn, dạng (d_in,) hoặc (n, d_in).
    Trả về (mảng float32 (n, d_in), None) hoặc (None, thông báo lỗi)."""
    try:
        arr = np.load(file, allow_pickle=False)
    except Exception as e:
        return None, f"Không đọc được file .npy: {e}"
    if arr.dtype.kind not in "fiu":
        return None, f"Cần mảng số, file có kiểu {arr.dtype}."
    if arr.ndim not in (1, 2):
        return None, f"Cần mảng 1 hoặc 2 chiều, file có {arr.ndim} chiều."
    arr = np.atleast_2d(arr).astype(np.float32)
    if arr.shape[1] != d_in:
        return None, f"Đặc trưng cần {d_in} chiều, file có {arr.shape[1]} chiều."
    if not np.isfinite(arr).all():
        return None, "File có giá trị NaN hoặc vô cùng."
    return arr, None


def match_cases(arr, feats, tol=1e-4):
    """Với mỗi dòng của arr, trả về case_id có đặc trưng trùng trong feats (sai lệch lớn nhất < tol), hoặc None."""
    ids = list(feats)
    F = np.stack([feats[c] for c in ids])
    out = []
    for row in arr:
        d = np.abs(F - row).max(1)
        j = int(d.argmin())
        out.append(ids[j] if d[j] < tol else None)
    return out


class _PermBatches:
    """Mỗi epoch hoán vị ngẫu nhiên các chỉ số rồi cắt batch; bỏ batch nhỏ hơn min_size."""

    def __init__(self, n, batch_size, seed, min_size=4):
        self.n, self.bs, self.min_size, self.rng = n, batch_size, min_size, np.random.default_rng(seed)

    def __iter__(self):
        perm = self.rng.permutation(self.n)
        for i in range(0, self.n, self.bs):
            if len(perm[i:i + self.bs]) >= self.min_size:
                yield perm[i:i + self.bs].tolist()


def student_loader(n, batch_size, seed):
    """DataLoader trả về chỉ số mẫu; tensor dữ liệu được giữ sẵn trên thiết bị tính toán."""
    return DataLoader(TensorDataset(torch.arange(n)), batch_sampler=_PermBatches(n, batch_size, seed))
