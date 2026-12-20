# WSI_distillation

Chưng cất tri thức từ ảnh tiêu bản giải phẫu bệnh toàn phần (WSI) sang ảnh cắt lớp vi tính (CT) để phân độ mô học ung thư biểu mô tế bào thận dạng tế bào sáng (ccRCC) trước mổ. Đây là mã nguồn đi kèm đồ án CS406 và SE374.

## 1. Bài toán

- **Đầu vào:** ảnh CT trước mổ. Khi huấn luyện còn có WSI của cùng bệnh nhân (học có thông tin đặc quyền).
- **Đầu ra:** xác suất khối u thuộc nhóm độ mô học cao (độ 3-4) so với nhóm thấp (độ 1-2).
- **Đánh giá:** AUC kèm khoảng tin cậy 95% bằng bootstrap, hiệu AUC ghép cặp và tỉ lệ lấp khoảng cách Gap = (B - A) / (T - A).

Phương pháp gồm hai giai đoạn:

1. **Thầy WSI:** Gated ABMIL trên đặc trưng patch UNI2-h, sinh nhãn mềm. Nhãn mềm được tạo theo kiểu lồng nhau để tránh rò rỉ nhãn của ca kiểm tra.
2. **Trò CT:** MLP trên đặc trưng CT 3D (Med3D ResNet-18, khối 96^3 quanh u), học nhãn cứng và nhãn mềm của thầy. Khi suy luận chỉ cần CT.

Hàm mất mát: `L = L_task + lambda_1 * w(H_t) * L_KD + lambda_2 * L_feat`, trong đó `L_KD = T^2 * KL(p_t || p_s)` và `w(H_t) = 1 - H(p_t)` được chuẩn hóa trong từng lớp. Cấu hình mặc định tắt `L_feat`, đúng với các thí nghiệm trong báo cáo.

## 2. Cấu trúc thư mục

```
WSI_distillation/
├── config.yaml               siêu tham số và đường dẫn
├── model.py                  Gated ABMIL (thầy), Student (trò), hàm mất mát KD và L_feat
├── dataloader.py             danh sách ca, túi patch WSI, đặc trưng CT, batch của trò
├── utils.py                  seed, entropy, trọng số w(H_t), bootstrap AUC
├── train.py                  huấn luyện thầy và trò (--stage teacher | student | all)
├── inference.py              dự đoán từ CSV danh sách ca và checkpoint
├── app.py                    demo Streamlit chạy mô hình thật
├── sample_predict/
│   ├── sample_predict.csv    ví dụ CSV đầu vào cho inference.py (12 ca CPTAC có nhãn)
│   └── npy/                  10 file .npy mẫu (mỗi ca CPTAC một file, tên file là mã ca; 4 tốt, 4 trung bình, 2 phân vân) cho tab Dữ liệu riêng của demo
├── images/
│   ├── auc_2x2.png           kết quả thiết kế 2x2
│   ├── cases/                ảnh minh họa đầu vào của 219 ca TCGA và CPTAC (<case_id>_ct_left.jpg, <case_id>_ct_right.jpg, <case_id>_wsi.jpg)
│   └── data/
│       ├── cohort.csv        case_id, source, label của TCGA, CPTAC, KiTS23
│       ├── ct_features.npz   đặc trưng CT Med3D (512 chiều) của 527 ca
│       ├── teacher/          nhãn mềm của thầy (teacher_oof.npz, teacher_nested.npz)
│       └── wsi_features/     đặc trưng patch UNI2-h (*.h5), không kèm theo repo
├── checkpoints/              student_<cấu hình>.pt (A_pair, B_pair, A_all, B_all), mỗi file là ensemble 5 seed
├── output/                   kết quả chạy (metrics, dự đoán)
└── requirements.txt
```

## 3. Cài đặt

```bash
git clone https://github.com/huuphuoc-phamquang/WSI_distillation.git
cd WSI_distillation
pip install -r requirements.txt
```

Mã nguồn được chạy thử với Python 3.14 và PyTorch 2.x. Giai đoạn trò chạy được trên CPU hoặc GPU. Giai đoạn thầy nên chạy trên GPU.

## 4. Dữ liệu

Ba bộ dữ liệu công khai được dùng:

| Nguồn | Vai trò | Số ca | Ghi chú |
|---|---|---:|---|
| TCGA-KIRC | huấn luyện, CV 5-fold, có CT và WSI | 169 | 103 ca độ cao |
| KiTS23 | huấn luyện, chỉ có CT | 308 | 123 ca độ cao; nhãn ISUP quy về nhị phân |
| CPTAC-CCRCC | kiểm định ngoài, có CT và WSI | 50 | 16 ca độ cao |

Repo kèm sẵn các file nhỏ để giai đoạn trò và suy luận chạy ngay:

- `images/data/cohort.csv`: mã ca, nguồn và nhãn (1 là độ cao).
- `images/data/ct_features.npz`: đặc trưng Med3D ResNet-18 trên khối 96^3 quanh u (khóa `keys`, `feats`).
- `images/data/teacher/`: nhãn mềm của thầy từ các thí nghiệm gốc, gồm nhãn out-of-fold (`teacher_oof.npz`, dùng cho CPTAC và checkpoint) và nhãn lồng nhau theo từng fold (`teacher_nested.npz`, dùng cho đánh giá TCGA).

Các phần chưa có trong repo:

- **Đặc trưng WSI (khoảng 6 GB):** cần cho `--stage teacher`. Mỗi bệnh nhân có một hoặc nhiều file `images/data/wsi_features/<case_id>*.h5`, mỗi file chứa `feats` (số patch x 1536, UNI2-h) và `blur` (phương sai Laplacian của từng patch).
- **Mã trích đặc trưng:** chọn pha CT, phân đoạn thận (TotalSegmentator), phân đoạn u (Renal-Net), trích Med3D và UNI2-h nằm trong thư mục nghiên cứu `than_ccrcc/` của đồ án, chưa đưa vào repo này. Vì vậy `inference.py` nhận đặc trưng CT đã trích, chưa nhận ảnh DICOM hay NIfTI thô.

## 5. Huấn luyện

Giai đoạn trò (mặc định):

```bash
python train.py --stage student
```

Lệnh này huấn luyện bốn cấu hình của thiết kế 2x2, mỗi cấu hình 5 seed:

- `A_pair`: chỉ nhãn cứng, chỉ dữ liệu ghép cặp TCGA.
- `B_pair`: thêm chưng cất KD có trọng số w(H_t).
- `A_all`: chỉ nhãn cứng, thêm KiTS23.
- `B_all`: chưng cất và thêm KiTS23.

Kết quả ghi vào `output/student_metrics.json` và `output/predictions.csv`. Mỗi cấu hình có một checkpoint `checkpoints/student_<cấu hình>.pt` (khoảng 5 MB) chứa 5 mô hình, mỗi seed một mô hình, huấn luyện trên toàn bộ TCGA (cộng KiTS23 với `A_all` và `B_all`). Khi suy luận, xác suất là trung bình của 5 mô hình. Lần chạy thử mất khoảng 14 phút trên GPU.

Giai đoạn thầy (cần đặc trưng WSI):

```bash
python train.py --stage teacher
```

Nhãn mềm mới được ghi vào `output/teacher/`. Muốn trò dùng chúng, đặt `student.teacher_dir: output/teacher` trong `config.yaml`. Thầy lồng nhau tốn nhiều giờ GPU vì phải huấn luyện lại cho mỗi fold ngoài.

Mọi siêu tham số (epoch, learning rate, nhiệt độ T, lambda, `feat_loss`, các cấu hình 2x2) nằm trong `config.yaml`.

## 6. Suy luận

```bash
python inference.py --csv sample_predict/sample_predict.csv              # cấu hình mặc định B_all
python inference.py --csv sample_predict/sample_predict.csv --variant A_pair   # chọn cấu hình khác
```

CSV đầu vào cần cột `case_id`; cột `label` là tùy chọn và dùng để in AUC. Kết quả ghi vào `output/predictions_inference.csv` gồm `case_id`, `prob_high`, `pred_high` (ngưỡng 0.5, đổi bằng `--threshold`). Ví dụ chạy trên 12 ca CPTAC trong `sample_predict.csv` cho AUC 0.694. Mẫu chỉ có 12 ca nên con số này chỉ để minh họa luồng chạy.

## 7. Demo

```bash
streamlit run app.py
```

Demo chạy trực tiếp bốn checkpoint thật (`checkpoints/student_*.pt`, ensemble 5 seed mỗi cấu hình) và có hai tab:

- **Chẩn đoán một ca:** chỉ dùng 50 ca CPTAC (kiểm định ngoài, không tham gia huấn luyện). Chọn mã ca, hoặc chọn nhanh một trong sáu ca minh họa: ca đúng u lớn độ cao, ca đúng u nhỏ độ thấp, hai ca CT sai nhưng WSI đúng, ca cả CT lẫn WSI đều sai, và ca Renal-Net không tìm thấy u. Giao diện hiển thị ảnh đầu vào (lát CT của cả hai bên thận kèm viền u và thận, cùng ảnh thu nhỏ WSI của bệnh nhân), xác suất độ cao của bốn cấu hình CT `A_pair`, `B_pair`, `A_all`, `B_all` (chạy trực tiếp từ checkpoint, không đọc kết quả tính sẵn) và của thầy WSI (chỉ có kết quả tính sẵn), nhãn thật (bật hoặc tắt), huy hiệu Đúng hoặc Sai theo ngưỡng, và cho tải kết quả về dạng JSON. Ca u nhỏ (không quá 40 mm) hoặc ca Renal-Net không tìm thấy u có cảnh báo riêng.
- **Dữ liệu riêng:** tải vector hoặc ma trận đặc trưng CT (`.npy`, 512 chiều); bảng hiện xác suất của cả bốn mô hình (`A_pair`, `B_pair`, `A_all`, `B_all`) chạy trực tiếp. Nếu đặc trưng trùng một ca trong dữ liệu, demo tự nhận mã ca, hiện nhãn thật, ảnh CT, WSI và kết quả thầy WSI tính sẵn; ca mới chỉ có xác suất của bốn mô hình. Có sẵn 10 file mẫu trong `sample_predict/npy/` (mỗi ca CPTAC một file, tên file là mã ca, ví dụ `C3N-00380.npy`), không trùng với 12 ca của `sample_predict.csv`: 4 ca tốt, 4 ca trung bình và 2 ca phân vân (bảng bên dưới). Thanh bên có thanh trượt đổi ngưỡng quyết định.

Phân nhóm các file mẫu (xác suất ở ngưỡng 0.5, trung bình 5 seed; Đúng hoặc Sai tính theo nhãn thật):

| Nhóm | Tiêu chí | Ca |
|---|---|---|
| Tốt | cả bốn mô hình đều đúng | `C3N-00380`, `C3L-01465`, `C3L-00766`, `C3N-00305` |
| Trung bình | bốn mô hình bất đồng (đúng một hoặc hai trên bốn) | `C3L-01464`, `C3L-01352`, `C3N-00494`, `C3L-00812` |
| Phân vân | xác suất các mô hình nằm sát ngưỡng 0.5 (khoảng 0.24 đến 0.69) | `C3L-00610`, `C3L-02841` |

Các ca được chọn ưu tiên ảnh tiêu bản WSI lớn (nhiều mô, ảnh cao); `C3N-00305` và `C3N-00494` có tiêu bản gồm nhiều mảnh nhỏ xếp thành dải nên ảnh dẹt hơn.

Thư mục `images/cases/` còn chứa ảnh của ca TCGA nhưng demo không dùng. Demo nhận đặc trưng CT đã trích, chưa nhận ảnh DICOM hay NIfTI thô.

## 8. Kết quả

Kết quả của `python train.py --stage student` (`output/student_metrics.json`). TCGA là AUC ngoài fold (CV 5-fold, trung bình 5 seed), CPTAC là kiểm định ngoài. Trong ngoặc vuông là khoảng tin cậy 95% bằng bootstrap 2.000 lần.

| Cấu hình | AUC TCGA | AUC CPTAC | Δ TCGA | Δ CPTAC | Gap TCGA |
|---|---|---|---:|---:|---:|
| Thầy WSI | 0.845 | 0.812 | | | |
| `A_pair` | 0.619 [0.530; 0.708] | 0.616 [0.448; 0.798] | | | |
| `B_pair` | 0.646 [0.560; 0.734] | 0.676 [0.508; 0.834] | +0.027 | +0.061 | 0.12 |
| `A_all` | 0.654 [0.571; 0.737] | 0.619 [0.446; 0.788] | | | |
| `B_all` | 0.693 [0.608; 0.774] | 0.691 [0.526; 0.846] | +0.039 | +0.072 | 0.20 |

Δ của `B_pair` tính so với `A_pair`, Δ của `B_all` tính so với `A_all`. Khoảng tin cậy của mọi Δ đều chứa 0.

![Thiết kế 2x2](images/auc_2x2.png)

## 9. Hạn chế

- Chưng cất cải thiện nhẹ nhưng không có ý nghĩa thống kê, và `B_all` vẫn chưa vượt mốc hai biến kích thước khối u của báo cáo (0.698 nội bộ, 0.770 CPTAC; mốc này không được tính trong repo).
- Siêu tham số (T = 2, lambda_1 = 1, lambda_2 = 0.5) được cố định như trong các thí nghiệm gốc, repo này không tự chọn lại bằng CV bên trong.
- Thầy WSI không có checkpoint (chỉ lưu nhãn mềm), nên trong demo chỉ có kết quả tính sẵn cho các ca đã có trong dữ liệu.
- Demo chưa nhận ảnh CT thô (DICOM, NIfTI); đầu vào là đặc trưng CT đã trích.
- Khoảng tin cậy trên CPTAC rộng vì chỉ có 16 ca độ cao.
