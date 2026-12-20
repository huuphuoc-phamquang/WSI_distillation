"""Huấn luyện hai giai đoạn cho chưng cất WSI -> CT (phân độ mô học ccRCC).

  python train.py --stage teacher   # Gated ABMIL trên WSI, sinh nhãn mềm out-of-fold và lồng nhau (cần GPU, cần đặc trưng WSI)
  python train.py --stage student   # trò chỉ dùng CT: thiết kế 2x2, đánh giá TCGA (OOF) và CPTAC (ngoài), lưu checkpoint
  python train.py --stage all

Nhãn mềm lồng nhau tránh rò rỉ: với mỗi fold ngoài k của trò, thầy được huấn luyện lại chỉ trên các fold huấn luyện của k
(CV 4-fold bên trong). Khi đánh giá CPTAC, trò học trên toàn bộ TCGA với nhãn mềm out-of-fold.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from dataloader import BagDataset, load_bags, load_cohort, load_ct_features, make_folds, student_loader
from model import GatedABMIL, Student, feat_loss, kd_loss
from utils import bootstrap, class_norm_weight, entropy_from_logits, get_device, load_config, seed_everything

l2n = lambda a: a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)


# ---------------------------------------------------------------- giai đoạn 1: thầy WSI
@torch.inference_mode()
def predict_bags(model, ids, bags, device):
    model.eval()
    out_l, out_f = [], []
    for cid in ids:
        x = torch.from_numpy(bags[cid]).to(device, dtype=torch.float32)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits, feat, _ = model(x)
        out_l.append(logits.float().cpu().numpy())
        out_f.append(feat.float().cpu().numpy())
    return np.stack(out_l), np.stack(out_f)


def train_teacher(tr_ids, tr_y, va_ids, va_y, bags, cfg, seed, device):
    """Một mô hình thầy; giữ trọng số có AUC validation cao nhất."""
    t = cfg["teacher"]
    seed_everything(seed)
    model = GatedABMIL(t["in_dim"], t["hidden_dim"], t["attn_dim"]).to(device)
    n_pos = float(tr_y.sum())
    cw = torch.tensor([len(tr_y) / (2.0 * (len(tr_y) - n_pos)), len(tr_y) / (2.0 * n_pos)], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"], eta_min=1e-5)
    loader = DataLoader(BagDataset(tr_ids, tr_y, bags, True, t["max_train_patches"], t["patch_dropout"], seed),
                        batch_size=None, shuffle=True)
    best_auc, best_state = -1.0, None
    for _ in range(t["epochs"]):
        model.train()
        opt.zero_grad(set_to_none=True)
        for step, (x, target) in enumerate(loader, 1):
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits, _, _ = model(x.to(device))
                loss = criterion(logits.unsqueeze(0), target.view(1).to(device)) / t["grad_accum"]
            loss.backward()
            if step % t["grad_accum"] == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()
        auc = roc_auc_score(va_y, torch.softmax(torch.from_numpy(predict_bags(model, va_ids, bags, device)[0]), -1)[:, 1].numpy())
        if auc > best_auc:
            best_auc, best_state = auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def soft_labels(ids, y, splits, bags, cfg, seed_of, device, ext_ids=None):
    """Nhãn mềm out-of-fold (logits, đặc trưng) cho các ca nằm trong tập validation của splits.
    Nếu có ext_ids: thêm dự đoán ensemble trên tập ngoài (trung bình mọi fold và seed)."""
    t = cfg["teacher"]
    n_ext = len(ext_ids) if ext_ids else 0
    logits, feats = np.zeros((len(ids), 2), np.float32), np.zeros((len(ids), t["hidden_dim"]), np.float32)
    ext_l, ext_f = np.zeros((n_ext, 2), np.float32), np.zeros((n_ext, t["hidden_dim"]), np.float32)
    for j, (tr, va) in enumerate(splits):
        acc_l, acc_f = np.zeros((len(va), 2), np.float32), np.zeros((len(va), t["hidden_dim"]), np.float32)
        for s in range(t["n_seeds"]):
            model = train_teacher([ids[i] for i in tr], y[tr], [ids[i] for i in va], y[va], bags, cfg, seed_of(j, s), device)
            vl, vf = predict_bags(model, [ids[i] for i in va], bags, device)
            acc_l += vl / t["n_seeds"]
            acc_f += l2n(vf) / t["n_seeds"]
            if n_ext:
                el, ef = predict_bags(model, ext_ids, bags, device)
                ext_l += el / (len(splits) * t["n_seeds"])
                ext_f += l2n(ef) / (len(splits) * t["n_seeds"])
        logits[va], feats[va] = acc_l, l2n(acc_f)
    return logits, feats, ext_l, l2n(ext_f)


def run_teacher(cfg, device):
    t, d, seed = cfg["teacher"], cfg["data"], cfg["seed"]
    cohort = load_cohort(d["cohort_csv"])
    tr_df = cohort[cohort.source == d["internal_source"]].sort_values("case_id")
    ex_df = cohort[cohort.source == d["external_source"]].sort_values("case_id")
    tid, cid = tr_df.case_id.tolist(), ex_df.case_id.tolist()
    y, ye = tr_df.label.to_numpy(int), ex_df.label.to_numpy(int)
    K = t["n_folds"]
    fold = make_folds(y, K, seed)
    t0 = time.time()
    bags = load_bags(tid + cid, d["wsi_dir"], t["blur_threshold"])
    print(f"Đã nạp {len(bags)} túi patch | {(time.time() - t0) / 60:.1f} phút", flush=True)

    # (1) nhãn mềm out-of-fold chuẩn và ensemble trên CPTAC
    splits = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(K)]
    lg, ft, el, ef = soft_labels(tid, y, splits, bags, cfg, lambda k, s: seed + k * 100 + s, device, cid)
    probs = lambda a: torch.softmax(torch.from_numpy(a), -1)[:, 1].numpy()
    print(f"Thầy: AUC nội bộ {roc_auc_score(y, probs(lg)):.3f} | CPTAC {roc_auc_score(ye, probs(el)):.3f}", flush=True)
    uni = np.stack([bags[c].astype(np.float32).mean(0) for c in tid])   # đích L_feat: UNI2-h trung bình của tiêu bản
    uni = l2n(uni - uni.mean(0)).astype(np.float32)
    os.makedirs(t["out_dir"], exist_ok=True)
    np.savez_compressed(os.path.join(t["out_dir"], "teacher_oof.npz"),
                        tcga_ids=np.array(tid), tcga_y=y, tcga_fold=fold, tcga_logits=lg, tcga_probs=probs(lg),
                        tcga_entropy=entropy_from_logits(lg), tcga_feats=ft, tcga_uni_mean=uni,
                        cptac_ids=np.array(cid), cptac_y=ye, cptac_logits=el, cptac_probs=probs(el),
                        cptac_entropy=entropy_from_logits(el), cptac_feats=ef)

    # (2) thầy lồng nhau: mỗi fold ngoài k có nhãn mềm chỉ cho các ca huấn luyện của k
    nl = np.full((K, len(tid), 2), np.nan, np.float32)
    nf = np.full((K, len(tid), t["hidden_dim"]), np.nan, np.float32)
    for k in range(K):
        outer = np.where(fold != k)[0]
        inner = [(outer[a], outer[b]) for a, b in
                 StratifiedKFold(K - 1, shuffle=True, random_state=seed + k).split(outer, y[outer])]
        l_k, f_k, _, _ = soft_labels(tid, y, inner, bags, cfg, lambda j, s, k=k: seed + 1000 * (k + 1) + 100 * j + s, device)
        nl[k, outer], nf[k, outer] = l_k[outer], f_k[outer]
        print(f"Fold ngoài {k}: AUC thầy OOF bên trong {roc_auc_score(y[outer], probs(nl[k, outer])):.3f} | "
              f"{(time.time() - t0) / 60:.0f} phút", flush=True)
    for k in range(K):   # chỉ ca huấn luyện của fold k có nhãn mềm, không có nhãn cho ca đánh giá
        assert np.isfinite(nl[k, fold != k]).all() and np.isnan(nl[k, fold == k]).all()
    np.savez_compressed(os.path.join(t["out_dir"], "teacher_nested.npz"), logits=nl, feats=nf,
                        entropy=np.stack([entropy_from_logits(np.nan_to_num(nl[k])) for k in range(K)]),
                        fold=fold, ids=np.array(tid))
    print("Đã ghi nhãn mềm vào", t["out_dir"])


# ---------------------------------------------------------------- giai đoạn 2: trò CT
def fit_student(kd, X_pair, y_pair, t_logit, t_ent, t_target, X_extra, y_extra, X_eval, seed, cfg, device):
    """Huấn luyện một trò. X_pair có nhãn mềm của thầy; X_extra (nếu có) chỉ có nhãn cứng.
    Trả về (xác suất độ cao trên từng tập trong X_eval, trạng thái để lưu checkpoint)."""
    s = cfg["student"]
    torch.manual_seed(seed)
    n_pair = len(X_pair)
    Xtr = np.vstack([X_pair, X_extra]) if X_extra is not None else X_pair
    ytr = np.concatenate([y_pair, y_extra]) if X_extra is not None else y_pair
    n_ext = len(ytr) - n_pair
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    to = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
    xt, yt, tl, tg = to((Xtr - mu) / sd), to(ytr, torch.long), to(t_logit), to(t_target)
    w_kd = to(class_norm_weight(t_ent, y_pair) if s["kd_confidence_weight"] else np.ones(n_pair, np.float32))

    sw = np.ones(len(ytr), np.float32)
    if s["source_balance"] and n_ext > 0:   # 50/50 giữa ca ghép cặp và ca chỉ có CT
        sw[:n_pair], sw[n_pair:] = 0.5 / n_pair, 0.5 / n_ext
        sw *= len(ytr)
    w_neg, w_pos = float(sw[ytr == 0].sum()), float(sw[ytr == 1].sum())
    cw = to([(w_neg + w_pos) / (2.0 * w_neg), (w_neg + w_pos) / (2.0 * w_pos)])
    sw_t = to(sw)

    model = Student(xt.shape[1], tg.shape[1], s["hidden_dim"], s["dropout"], s["in_dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], weight_decay=s["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s["epochs"], eta_min=1e-5)
    loader = student_loader(len(ytr), s["batch_size"], seed)
    for _ in range(s["epochs"]):
        model.train()
        for (idx,) in loader:
            idx = idx.to(device)
            logits, mapped = model(xt[idx])
            loss = (F.cross_entropy(logits, yt[idx], weight=cw, reduction="none") * sw_t[idx]).mean()
            p = idx < n_pair                       # ca ghép cặp trong batch (có nhãn mềm)
            if kd and int(p.sum()) >= 4:
                pi = idx[p]
                loss = loss + s["kd_weight"] * (w_kd[pi] * kd_loss(logits[p], tl[pi], s["temperature"])).mean()
                if s["feat_loss"] != "none":
                    loss = loss + s["feat_weight"] * feat_loss(s["feat_loss"], mapped[p], tg[pi], s["infonce_tau"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        probs = [F.softmax(model(to((X - mu) / sd))[0], -1)[:, 1].cpu().numpy() for X in X_eval]
    state = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
             "mu": torch.tensor(mu), "sd": torch.tensor(sd), "d_in": xt.shape[1], "d_target": tg.shape[1],
             "hidden_dim": s["hidden_dim"], "dropout": s["dropout"], "in_dropout": s["in_dropout"]}
    return probs, state


def run_student(cfg, device):
    s, d, ev, seed = cfg["student"], cfg["data"], cfg["evaluation"], cfg["seed"]
    cohort, ct = load_cohort(d["cohort_csv"]), load_ct_features(d["ct_features"], d["ct_agg"])
    oof = np.load(os.path.join(s["teacher_dir"], "teacher_oof.npz"), allow_pickle=True)
    nested = np.load(os.path.join(s["teacher_dir"], "teacher_nested.npz"), allow_pickle=True)
    tid, cid = [str(c) for c in oof["tcga_ids"]], [str(c) for c in oof["cptac_ids"]]
    y, ye, fold = oof["tcga_y"].astype(int), oof["cptac_y"].astype(int), oof["tcga_fold"]
    assert [str(c) for c in nested["ids"]] == tid, "teacher_nested.npz và teacher_oof.npz lệch danh sách ca"
    K = len(np.unique(fold))
    kits = cohort[cohort.source == d["unpaired_source"]].sort_values("case_id")
    assert len(kits), f"cohort.csv không có ca nguồn {d['unpaired_source']}"
    yk = kits.label.to_numpy(int)
    X, Xe, Xk = (np.stack([ct[c] for c in ids]) for ids in (tid, cid, kits.case_id.tolist()))
    U = oof["tcga_uni_mean"]
    t_int, t_ext = roc_auc_score(y, oof["tcga_probs"]), roc_auc_score(ye, oof["cptac_probs"])
    print(f"Trò: TCGA {len(y)} ca, CPTAC {len(ye)} ca, {d['unpaired_source']} {len(yk)} ca | "
          f"thầy: nội bộ {t_int:.3f}, ngoài {t_ext:.3f}", flush=True)

    S = s["n_seeds"]
    p_oof, p_ext, states = {}, {}, {}   # states[cấu hình] = trạng thái của mô hình cuối ở từng seed
    for name, v in s["variants"].items():
        t0 = time.time()
        X_ex, y_ex = (Xk, yk) if v["unpaired"] else (None, None)
        p_oof[name], p_ext[name] = np.zeros((S, len(y))), np.zeros((S, len(ye)))
        for i in range(S):
            for k in range(K):
                tr, va = fold != k, fold == k
                p_oof[name][i, va] = fit_student(v["kd"], X[tr], y[tr], nested["logits"][k][tr], nested["entropy"][k][tr],
                                                 U[tr], X_ex, y_ex, [X[va]], seed + 100 * k + i, cfg, device)[0][0]
            (p_ext[name][i],), st = fit_student(v["kd"], X, y, oof["tcga_logits"], oof["tcga_entropy"], U,
                                                X_ex, y_ex, [Xe], seed + 9000 + i, cfg, device)
            states.setdefault(name, []).append(st)
        print(f"  {name}: OOF {roc_auc_score(y, p_oof[name].mean(0)):.3f} | "
              f"CPTAC {roc_auc_score(ye, p_ext[name].mean(0)):.3f} | {time.time() - t0:.0f}s", flush=True)

    mi, me = {n: p_oof[n].mean(0) for n in p_oof}, {n: p_ext[n].mean(0) for n in p_ext}
    res = {"teacher_auc": {"internal": t_int, "external": t_ext}, "n": {"tcga": len(y), "cptac": len(ye), "unpaired": len(yk)},
           "n_seeds": S, "variants": {}}
    for name in s["variants"]:
        ref = s["reference"].get(name)
        r = {"internal": bootstrap(y, mi[name], mi[ref] if ref else None, ev["n_boot"], seed),
             "external": bootstrap(ye, me[name], me[ref] if ref else None, ev["n_boot"], seed + 1), "reference": ref}
        if ref:   # Gap = (B - A) / (T - A)
            r["gap_internal"] = r["internal"]["diff"] / (t_int - roc_auc_score(y, mi[ref]))
            r["gap_external"] = r["external"]["diff"] / (t_ext - roc_auc_score(ye, me[ref]))
        res["variants"][name] = r

    out = ev["output_dir"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "student_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    pred = pd.DataFrame({"case_id": tid + cid, "source": [d["internal_source"]] * len(tid) + [d["external_source"]] * len(cid),
                         "label": list(y) + list(ye), **{n: np.concatenate([mi[n], me[n]]) for n in mi}})
    pred.to_csv(os.path.join(out, "predictions.csv"), index=False, float_format="%.5f")

    ci = lambda r: f"{r['auc']:.3f} [{r['auc_ci'][0]:.3f}; {r['auc_ci'][1]:.3f}]"
    print(f"\n{'Cấu hình':<10} {'AUC TCGA (OOF)':<24} {'AUC CPTAC (ngoài)':<24} {'Δ TCGA':>8} {'Δ CPTAC':>8} {'Gap TCGA':>9}")
    for name, r in res["variants"].items():
        dlt = lambda e: f"{r[e]['diff']:+.3f}" if "diff" in r[e] else "--"
        gap = f"{r['gap_internal']:.2f}" if "gap_internal" in r else "--"
        print(f"{name:<10} {ci(r['internal']):<24} {ci(r['external']):<24} {dlt('internal'):>8} {dlt('external'):>8} {gap:>9}")

    os.makedirs(os.path.dirname(s["checkpoint"]) or ".", exist_ok=True)
    for name, st in states.items():   # mỗi cấu hình một checkpoint chứa n_seeds mô hình, học trên toàn bộ TCGA (và KiTS23 nếu có)
        torch.save({"variant": name, "members": st}, s["checkpoint"].format(variant=name))   # ensemble của mọi seed
    print(f"\nĐã lưu {len(states)} checkpoint: " + ", ".join(s["checkpoint"].format(variant=n) for n in states))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--stage", choices=["teacher", "student", "all"], default="student")
    a = ap.parse_args()
    cfg = load_config(a.config)
    device = get_device(cfg["device"])
    print(f"Thiết bị: {device}")
    if a.stage in ("teacher", "all"):
        run_teacher(cfg, device)
    if a.stage in ("student", "all"):
        run_student(cfg, device)


if __name__ == "__main__":
    main()
