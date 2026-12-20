"""Demo Streamlit: phân độ mô học ccRCC từ CT bằng mô hình trò chưng cất từ WSI.

  streamlit run app.py

Demo chỉ dùng ca CPTAC (kiểm định ngoài, không tham gia huấn luyện). Dữ liệu xem trước (ảnh, kích thước u, dự đoán) nằm sẵn trong images/. Dự đoán trực tiếp chạy checkpoint thật
(checkpoints/student.pt) trên đặc trưng CT đã trích (Med3D, 512 chiều); demo chưa nhận ảnh DICOM thô.
"""
import json
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)   # các đường dẫn trong config.yaml tính từ thư mục gốc của repo

from dataloader import load_ct_features, match_cases, read_npy_features
from inference import load_checkpoint, predict_members, predict_proba
from utils import load_config

CFG = load_config("config.yaml")
D = CFG["data"]
HELD_OUT = D["external_source"]
SMALL_MM = 40.0
PRESETS = {   # ca CPTAC tiêu biểu cho từng tình huống (dự đoán B_all: trung bình 5 seed)
    "Đúng: u lớn, độ cao": "C3N-01651",
    "Đúng: u nhỏ, độ thấp": "C3L-00766",
    "CT sai, WSI đúng: u lớn, độ cao": "C3L-00792",
    "CT sai, WSI đúng: u lớn, độ thấp": "C3N-01536",
    "Sai cả CT lẫn WSI: u lớn, độ thấp": "C3N-00310",
    "Renal-Net không tìm thấy u": "C3N-00733",
}


VARIANTS = list(CFG["student"]["variants"])
CKPT = {v: CFG["student"]["checkpoint"].format(variant=v) for v in VARIANTS}
FINAL = CFG["student"]["final_variant"]
DATA_FILES = (*CKPT.values(), D["ct_features"], "images/data/case_info.csv")


@st.cache_resource
def load_resources(stamp):   # stamp = thời điểm sửa các file dữ liệu: đổi file thì bộ nhớ đệm tự làm mới
    models = {v: load_checkpoint(path)[0] for v, path in CKPT.items()}   # mỗi cấu hình: ensemble các seed
    feats = load_ct_features(D["ct_features"], D["ct_agg"])
    info = pd.read_csv("images/data/case_info.csv").set_index("case_id")
    info = info[info.index.isin(feats)]   # chỉ giữ ca có đủ đặc trưng CT
    return models, feats, info


def grade_text(p, threshold):
    return "Độ cao (3-4)" if p >= threshold else "Độ thấp (1-2)"


NAMES = {"A_pair": "A_pair (chỉ CT, dữ liệu TCGA)", "B_pair": "B_pair (thêm chưng cất)",
         "A_all": "A_all (thêm KiTS23)", "B_all": "B_all (chưng cất và KiTS23)"}


def prob_table(steps, label, threshold, show_truth):
    """Bảng xác suất độ cao của các cấu hình; thêm cột Đúng/Sai nếu biết nhãn thật."""
    t = pd.DataFrame({"Cấu hình": list(steps), "Xác suất độ cao": [float(v) for v in steps.values()],
                      "Dự đoán": [grade_text(v, threshold) for v in steps.values()]})
    if show_truth and label is not None:
        t["Kết quả"] = ["Đúng" if (v >= threshold) == bool(label) else "Sai" for v in steps.values()]
    return t


PROGRESS = {"Xác suất độ cao": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f")}


st.set_page_config(page_title="Phân độ ccRCC từ CT", layout="wide")
st.title("Phân độ mô học ccRCC từ CT bằng chưng cất tri thức WSI")
st.caption("Mô hình trò chỉ dùng CT khi suy luận; WSI chỉ dùng ở giai đoạn huấn luyện. "
           "Xác suất chưa được hiệu chỉnh (calibration) nên chỉ dùng để xếp hạng, không dùng để chẩn đoán.")
missing_ckpt = [p for p in CKPT.values() if not os.path.exists(p)]
if missing_ckpt:
    st.error(f"Chưa có checkpoint: {', '.join(missing_ckpt)}. Chạy `python train.py --stage student` trước.")
    st.stop()
models, feats, info_all = load_resources(tuple(os.path.getmtime(f) for f in DATA_FILES if os.path.exists(f)))
D_IN = models[FINAL][0][1]["d_in"]
info = info_all[info_all.source == HELD_OUT]   # tab 1 chỉ dùng ca CPTAC
PRESETS = {k: v for k, v in PRESETS.items() if v in info.index}

st.sidebar.header(f"Chọn ca {HELD_OUT}")
preset = st.sidebar.selectbox("Ca minh họa", ["Tự chọn"] + list(PRESETS))
case = st.sidebar.selectbox("Mã ca", info.index.tolist()) if preset == "Tự chọn" else PRESETS[preset]
threshold = st.sidebar.slider("Ngưỡng quyết định", 0.05, 0.95, 0.5, 0.05)
show_truth = st.sidebar.toggle("Hiện đáp án (nhãn thật sau mổ)", value=True)

tab_case, tab_own = st.tabs(["Chẩn đoán một ca", "Dữ liệu riêng"])

# ------------------------------------------------------------------ tab 1
with tab_case:
    r = info.loc[case]
    wsi_img = os.path.join("images", "cases", f"{case}_wsi.jpg")
    left, right = st.columns([1, 1.2])
    with left:   # cột trái: hai bên thận cạnh nhau, rồi WSI và thông tin ca; cột phải: dự đoán
        st.markdown("**Ảnh CT đầu vào: hai bên thận**")
        for col, side, name in zip(st.columns(2), ("right", "left"), ("Thận phải", "Thận trái")):
            img = os.path.join("images", "cases", f"{case}_ct_{side}.jpg")
            if os.path.exists(img):
                col.image(img, caption=name + (" (bên có u)" if r.get("tumor_side") == side else ""))
            else:
                col.info(f"Không có ảnh {name.lower()} (ca không có đủ dữ liệu bên này).")
        st.caption("Mỗi ảnh là lát có diện tích u lớn nhất ở bên có u, hoặc lát có diện tích thận lớn nhất ở bên còn lại. "
                   "Viền đỏ: u do Renal-Net phân đoạn (chỉ vẽ ở bên có u theo pipeline), viền xanh: thận.")
        if os.path.exists(wsi_img):
            st.image(wsi_img, caption="WSI H&E cùng bệnh nhân (chỉ dùng khi huấn luyện thầy, không dùng khi suy luận)")
        st.dataframe(pd.DataFrame({"Chỉ số": ["Mã ca", "Nguồn", "Thể tích u (ml)", "Đường kính lớn nhất (mm)", "Pha tiêm"],
                                   "Giá trị": [case, r.source] + [str(v) if r.tumor_found else "Không tìm thấy u" for v in (r.tumor_ml, r.diam_mm)]
                                              + [r.phase]}), hide_index=True)
    with right:
        if not r.tumor_found:
            st.error("Renal-Net không tìm thấy u ở ca này; các mô hình dùng mặt nạ u phải lùi về đặc trưng của toàn ROI thận.")
        elif r.diam_mm <= SMALL_MM:
            st.warning(f"Khối u nhỏ (≤ {SMALL_MM:.0f} mm). Trên KiTS23 (102 ca u nhỏ), Med3D chỉ đạt AUC khoảng 0.57 đến 0.60 "
                       "và chưng cất không cải thiện. Không nên dựa vào mô hình CT đơn lẻ.")
        correct = lambda p: (p >= threshold) == bool(r.label)
        live = {v: float(predict_proba(models[v], feats[case][None])[0]) for v in VARIANTS}   # chạy trực tiếp ensemble của từng cấu hình
        cards = [(f"Med3D {FINAL} (chạy trực tiếp, ensemble {len(models[FINAL])} seed)", live[FINAL]),
                 ("Thầy WSI (chỉ đối chiếu, tính sẵn)", r.teacher_prob)]
        for col, (name, p) in zip(st.columns(2), cards):
            col.metric(name, f"{p:.1%}")
            col.progress(float(p))
            col.caption(grade_text(p, threshold))
            if show_truth:
                (col.success if correct(p) else col.error)("Đúng" if correct(p) else "Sai")
        if show_truth:
            st.metric("Nhãn thật sau mổ", "Độ cao (3-4)" if r.label else "Độ thấp (1-2)")
        st.markdown("**Từ baseline đến chưng cất trên ca này**")
        steps = {NAMES[v]: live[v] for v in VARIANTS} | {"Thầy WSI (chỉ đối chiếu, tính sẵn)": r.teacher_prob}
        st.dataframe(prob_table(steps, r.label, threshold, show_truth), hide_index=True, column_config=PROGRESS)
        st.caption("Bốn cấu hình CT được chạy trực tiếp từ checkpoint (trung bình xác suất của 5 seed). "
                   "Thầy WSI không có checkpoint nên chỉ có kết quả tính sẵn.")
        st.download_button("Tải kết quả ca này (JSON)", json.dumps(
            {"case_id": case, **{v: live[v] for v in VARIANTS}, "thầy_WSI": r.teacher_prob, "ngưỡng": threshold}, ensure_ascii=False, indent=1), f"{case}.json", "application/json")

# ------------------------------------------------------------------ tab 2
with tab_own:
    up = st.file_uploader(f"File .npy chứa một vector hoặc ma trận (n, {D_IN}) đặc trưng CT Med3D", type="npy")
    if up is not None:
        arr, err = read_npy_features(up, D_IN)
        if err:
            st.error(err)
        else:
            ids = match_cases(arr, feats) if len(arr) <= 2000 else [None] * len(arr)   # nhận ca đã biết qua đặc trưng trùng
            row = 0 if len(arr) == 1 else st.selectbox("Chọn dòng", range(len(arr)), format_func=lambda i: f"Dòng {i}: {ids[i] or 'ca mới'}")
            pick = ids[row]
            lab = info_all.label.get(pick) if pick else None
            st.markdown(f"**{pick or 'Ca mới (không có trong dữ liệu)'}**" +
                        (f" | nhãn thật: {'độ cao (3-4)' if lab else 'độ thấp (1-2)'}" if show_truth and lab is not None else ""))

            # xác suất của từng seed trong ensemble, để thấy độ dao động
            seed_p = {v: predict_members(models[v], arr[row:row + 1])[:, 0] for v in VARIANTS}
            long = pd.DataFrame([{"model": v, "seed": i, "prob": float(p)} for v in VARIANTS for i, p in enumerate(seed_p[v])])
            sm = long.groupby("model").prob.agg(mean="mean", sd="std", lo="min", hi="max").reindex(VARIANTS).reset_index()
            n_m, S = len(VARIANTS), len(seed_p[VARIANTS[0]])
            sm["xi"] = range(n_m)   # vị trí cột trên trục số; sm đã theo thứ tự VARIANTS
            long["xi"] = long.model.map({v: i for i, v in enumerate(VARIANTS)}) + (long.seed - (S - 1) / 2) * 0.03   # trải nhẹ các seed quanh tâm cột
            label_expr = "''"
            for i, v in reversed(list(enumerate(VARIANTS))):
                label_expr = f"datum.value == {i} ? '{v}' : {label_expr}"
            x = alt.X("xi:Q", scale=alt.Scale(domain=[-0.5, n_m - 0.5]), title=None,
                      axis=alt.Axis(values=list(range(n_m)), labelExpr=label_expr, labelFontSize=14, grid=False, ticks=False))
            yax = dict(scale=alt.Scale(domain=[0, 1]), title="Xác suất độ cao",
                       axis=alt.Axis(values=[i / 10 for i in range(11)], format=".1f", gridOpacity=0.35))
            chart = (alt.Chart(sm).mark_rule(size=2, color="#8a8a8a").encode(x=x, y=alt.Y("lo:Q", **yax), y2="hi:Q")                 # nhỏ nhất đến lớn nhất
                     + alt.Chart(sm).mark_tick(orient="horizontal", thickness=3, size=64, color="#c0392b").encode(x=x, y=alt.Y("mean:Q", **yax))          # gạch đỏ: trung bình
                     + alt.Chart(long).mark_point(filled=True, size=70, opacity=0.9, color="#3a6ea5").encode(                          # từng seed
                         x=x, y=alt.Y("prob:Q", **yax), tooltip=["model", "seed", alt.Tooltip("prob:Q", format=".3f")])
                     + alt.Chart(sm).mark_text(align="left", dx=48, fontSize=14, fontWeight="bold", color="#c0392b").encode(
                         x=x, y=alt.Y("mean:Q", **yax), text=alt.Text("mean:Q", format=".3f"))                                          # số trung bình
                     + alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(strokeDash=[5, 4], color="gray").encode(y=alt.Y("t:Q", **yax))
                     ).properties(height=380)
            st.altair_chart(chart, width="stretch")
            st.caption("Chấm xanh: xác suất của từng seed. Gạch đỏ và số: trung bình của ensemble. Đường xám dọc: từ nhỏ nhất đến lớn nhất. "
                       "Đường đứt nét ngang: ngưỡng quyết định.")
            steps = {NAMES[v]: float(sm["mean"][i]) for i, v in enumerate(VARIANTS)}
            if pick in info_all.index:
                steps["Thầy WSI (chỉ đối chiếu, tính sẵn)"] = float(info_all.teacher_prob[pick])
            st.dataframe(prob_table(steps, lab, threshold, show_truth), hide_index=True, column_config=PROGRESS)

            if pick in info_all.index:
                if info_all.source[pick] != HELD_OUT:
                    st.caption(f"Ca {pick} không thuộc {HELD_OUT} nên đã nằm trong tập huấn luyện của các checkpoint; xác suất không dùng để đánh giá.")
                shown = [(os.path.join("images", "cases", f"{pick}_{k}.jpg"), n) for k, n in
                         (("ct_right", "Thận phải"), ("ct_left", "Thận trái"), ("wsi", "WSI (chỉ dùng khi huấn luyện)"))]
                shown = [(f, n) for f, n in shown if os.path.exists(f)]
                st.image([f for f, _ in shown], caption=[n for _, n in shown], width=400)   # xếp liền nhau, to hơn
            else:
                st.info("Ca mới: chưa có ảnh minh họa và chưa có kết quả thầy WSI.")
