"""Dự đoán xác suất độ mô học cao (độ 3-4) chỉ từ đặc trưng CT bằng checkpoint của trò.

  python inference.py --csv sample_predict/sample_predict.csv

CSV đầu vào cần cột case_id (cột label là tùy chọn, dùng để tính AUC). Đặc trưng CT của mỗi ca được tra trong
data.ct_features của config.yaml (hoặc file --features). Đặc trưng là Med3D ResNet-18 trên khối 96^3 quanh u.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from dataloader import load_ct_features
from model import Student
from utils import load_config


def load_checkpoint(path):
    """Trả về (danh sách (mô hình, tham số chuẩn hóa) của từng seed, tên cấu hình). Mỗi file chứa ensemble nhiều seed."""
    ck = torch.load(path, map_location="cpu")
    members = []
    for m in ck["members"]:
        model = Student(m["d_in"], m["d_target"], m["hidden_dim"], m["dropout"], m["in_dropout"])
        model.load_state_dict(m["state_dict"])
        members.append((model.eval(), m))
    return members, ck["variant"]


def predict_members(members, X):
    """Xác suất độ cao của từng seed, mảng (số seed, n). X (n, d_in) là đặc trưng CT chưa chuẩn hóa."""
    out = []
    for model, m in members:
        x = (torch.as_tensor(np.asarray(X), dtype=torch.float32) - m["mu"]) / m["sd"]
        with torch.no_grad():
            out.append(torch.softmax(model(x)[0], -1)[:, 1].numpy())
    return np.stack(out)


def predict_proba(members, X):
    """Xác suất độ cao của ensemble: trung bình các seed trong checkpoint."""
    return predict_members(members, X).mean(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--csv", default="sample_predict/sample_predict.csv")
    ap.add_argument("--variant", default=None, help="cấu hình của trò (A_pair, B_pair, A_all, B_all); mặc định: final_variant trong config")
    ap.add_argument("--checkpoint", default=None, help="đường dẫn checkpoint; mặc định theo --variant")
    ap.add_argument("--features", default=None, help="mặc định: data.ct_features trong config")
    ap.add_argument("--output", default="output/predictions_inference.csv")
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()

    cfg = load_config(a.config)
    members, variant = load_checkpoint(a.checkpoint or cfg["student"]["checkpoint"].format(variant=a.variant or cfg["student"]["final_variant"]))
    feats = load_ct_features(a.features or cfg["data"]["ct_features"], cfg["data"]["ct_agg"])
    df = pd.read_csv(a.csv)
    missing = [c for c in df.case_id if c not in feats]
    assert not missing, f"Không có đặc trưng CT cho: {missing}"
    prob = predict_proba(members, np.stack([feats[c] for c in df.case_id]))

    out = pd.DataFrame({"case_id": df.case_id, "prob_high": prob.round(4), "pred_high": (prob >= a.threshold).astype(int)})
    if "label" in df:
        out["label"] = df.label
        if df.label.nunique() == 2:
            print(f"AUC trên {len(df)} ca có nhãn: {roc_auc_score(df.label, prob):.3f}")
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    out.to_csv(a.output, index=False)
    print(out.to_string(index=False))
    print(f"\nĐã ghi {a.output} (cấu hình {variant}, ensemble {len(members)} seed)")


if __name__ == "__main__":
    main()
