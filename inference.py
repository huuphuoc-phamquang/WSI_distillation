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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--csv", default="sample_predict/sample_predict.csv")
    ap.add_argument("--checkpoint", default=None, help="mặc định: student.checkpoint trong config")
    ap.add_argument("--features", default=None, help="mặc định: data.ct_features trong config")
    ap.add_argument("--output", default="output/predictions_inference.csv")
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()

    cfg = load_config(a.config)
    ck = torch.load(a.checkpoint or cfg["student"]["checkpoint"], map_location="cpu")
    feats = load_ct_features(a.features or cfg["data"]["ct_features"], cfg["data"]["ct_agg"])
    df = pd.read_csv(a.csv)
    missing = [c for c in df.case_id if c not in feats]
    assert not missing, f"Không có đặc trưng CT cho: {missing}"

    model = Student(ck["d_in"], ck["d_target"], ck["hidden_dim"], ck["dropout"], ck["in_dropout"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    X = (torch.from_numpy(np.stack([feats[c] for c in df.case_id])) - ck["mu"]) / ck["sd"]
    with torch.no_grad():
        prob = torch.softmax(model(X.float())[0], -1)[:, 1].numpy()

    out = pd.DataFrame({"case_id": df.case_id, "prob_high": prob.round(4), "pred_high": (prob >= a.threshold).astype(int)})
    if "label" in df:
        out["label"] = df.label
        if df.label.nunique() == 2:
            print(f"AUC trên {len(df)} ca có nhãn: {roc_auc_score(df.label, prob):.3f}")
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    out.to_csv(a.output, index=False)
    print(out.to_string(index=False))
    print(f"\nĐã ghi {a.output} (cấu hình checkpoint: {ck['variant']})")


if __name__ == "__main__":
    main()
