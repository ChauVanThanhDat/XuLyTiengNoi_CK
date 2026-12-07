# Bài 3 – Nhận dạng nguyên âm không phụ thuộc người nói dùng MFCC + HMM

Mỗi nguyên âm /a/, /e/, /i/, /o/, /u/ được biểu diễn bằng **một HMM trái→phải** (Bakis). Mỗi trạng
thái là một **GMM với ma trận hiệp phương sai đường chéo**. Mô hình được huấn luyện bằng Baum-Welch (EM)
với thư viện `hmmlearn`. Khi nhận dạng, chương trình chọn nguyên âm có `log P(O | λ_v)` lớn nhất.

## Dữ liệu

Chép hai thư mục dữ liệu vào `data/`, hoặc truyền đường dẫn qua `--train` / `--test`:

```
data/
  NguyenAmHuanLuyen-16k/<mã người nói>/{a,e,i,o,u}.wav   # 28 người nói (20 nam, 8 nữ), 140 file
  NguyenAmKiemThu-16k/<mã người nói>/{a,e,i,o,u}.wav     # 14 người nói (13 nam, 1 nữ), 70 file
```

Kiểm tra so với đề (xem `figures/B0_1_tong_quan_du_lieu.png`):

- Khớp đề: tên thư mục; định dạng 16 kHz, mono, PCM 16-bit; mỗi người nói có đủ 5 file a/e/i/o/u;
  không có người nói nào xuất hiện ở cả train và test; nhãn lấy từ tên file.
- **Không khớp đề:** đề ghi 21 người và 105 file cho mỗi tập, nhưng dữ liệu được phát có 28 người / 140 file
  (train) và 14 người / 70 file (test). Chương trình dùng nguyên vẹn dữ liệu được phát.

## Cài đặt và chạy

```bash
pip install -r requirements.txt
python run_all.py                 # chạy tất cả: CV (~7 phút với 2 nhân CPU) → kiểm thử → vẽ 18 hình
python run_all.py --skip-cv       # bỏ qua CV, dùng lại results/cv_results.csv
```

Hoặc chạy từng bước:

```bash
python select_model.py            # Bước 4: 7-fold CV × 27 cấu hình
python final_test.py              # Bước 5: huấn luyện lại mô hình tối ưu trên toàn bộ tập train + kiểm thử
python visualize.py               # vẽ hình cho Bước 0–6 (có thể chọn bước: --steps 0156)
```

Trên Windows, nếu dữ liệu nằm chỗ khác:

```bash
python run_all.py --train "C:\Users\Admin\Downloads\...\NguyenAmHuanLuyen-16k" --test "C:\Users\Admin\Downloads\...\NguyenAmKiemThu-16k"
```

## Các bước và tham số

| Bước | File | Nội dung |
|---|---|---|
| 1. Tách nguyên âm | `features.py` | Lọc thông cao 150 Hz → năng lượng ngắn hạn STE (khung 25 ms, bước 10 ms) → ngưỡng `STE_max − 25 dB` → lấp khoảng hở < 100 ms → giữ đoạn liên tục dài nhất. Lấy **toàn bộ** vùng nguyên âm (khác BT1/BT2 chỉ lấy 1/3 giữa), để HMM tự học các pha đầu–giữa–cuối. |
| 2. Đặc trưng | `features.py` | MFCC 13 hệ số (`librosa`, cửa sổ Hamming 25 ms, bước 10 ms, n_fft 512, 26 bộ lọc Mel) + Δ + ΔΔ (cửa sổ 9 khung). Δ và ΔΔ được tính trên cả file rồi mới cắt vùng nguyên âm. N_MFCC = 13 / 26 / 39 là 13 / 26 / 39 hàng đầu. |
| 3. Mô hình | `hmm_model.py` | `GMMHMM(covariance_type='diag')`, π = [1, 0, …], a_ii = a_i,i+1 = 0.5, a_NN = 1. Khởi tạo bằng **chia đều mỗi chuỗi thành nStates đoạn** (Rabiner 1989), `min_covar = 1e-3`, tối đa 100 vòng EM, `tol = 1e-3`, `random_state = 0`. |
| 4. Chọn mô hình | `select_model.py` | 27 bộ {N_MFCC ∈ 13/26/39} × {nStates ∈ 3/4/5} × {nMixes ∈ 1/2/3}. **7-fold chia theo người nói** (mỗi fold giữ 4 người = 20 file để kiểm định). Chọn bộ có độ chính xác trung bình cao nhất; nếu bằng nhau thì chọn mô hình ít tham số hơn. |
| 5. Kiểm thử | `final_test.py` | Huấn luyện lại bộ tối ưu trên 140 file, kiểm thử trên 70 file. |
| 6. Trực quan | `visualize.py` | 18 hình cho Bước 0–6 (xem bảng bên dưới). `run_all.py` chạy toàn bộ. |

## Kết quả

### Chọn mô hình: 7-fold CV trên tập huấn luyện (độ chính xác %, trung bình ± độ lệch chuẩn)

| N_MFCC | nMixes \ nStates | 3 | 4 | 5 |
|---|---|---|---|---|
| 13 | 1 | 91.43 ± 6.39 | 92.86 ± 5.25 | 92.86 ± 3.64 |
| 13 | 2 | 89.29 ± 6.78 | 92.86 ± 5.89 | 88.57 ± 7.42 |
| 13 | 3 | 91.43 ± 6.39 | 92.14 ± 4.52 | 91.43 ± 7.42 |
| 26 | 1 | 91.43 ± 5.15 | 91.43 ± 4.40 | 94.29 ± 4.95 |
| 26 | 2 | 95.71 ± 3.19 | 94.29 ± 4.95 | 94.29 ± 4.95 |
| 26 | 3 | 94.29 ± 4.16 | 93.57 ± 6.93 | 94.29 ± 4.95 |
| 39 | 1 | 90.71 ± 4.95 | 90.71 ± 4.95 | 95.00 ± 2.67 |
| 39 | 2 | 93.57 ± 3.50 | **96.43 ± 3.50** | 92.86 ± 5.89 |
| 39 | 3 | 92.86 ± 5.25 | 94.29 ± 5.62 | 92.86 ± 5.89 |

**Mô hình tối ưu: N_MFCC = 39, nStates = 4, nMixes = 2.**

### Kiểm thử mô hình tối ưu (huấn luyện lại trên toàn bộ 140 file train)

- Độ chính xác tổng hợp: **97.14 %** (68/70).
- Từng nguyên âm: /a/ 92.9 %, /e/ 100 %, /i/ 92.9 %, /o/ 100 %, /u/ 100 %.
- Hai file nhận dạng sai: `35MMQ/a.wav` → /o/ và `42FQT/i.wav` → /u/. 42FQT là người nói nữ duy nhất trong tập test.

| Đúng \ Dự đoán | /a/ | /e/ | /i/ | /o/ | /u/ |
|---|---|---|---|---|---|
| /a/ | 13 | 0 | 0 | 1 | 0 |
| /e/ | 0 | 14 | 0 | 0 | 0 |
| /i/ | 0 | 0 | 13 | 0 | 1 |
| /o/ | 0 | 0 | 0 | 14 | 0 |
| /u/ | 0 | 0 | 0 | 0 | 14 |

## Kết quả đầu ra

```
results/cv_results.csv        27 cấu hình × 7 fold (độ chính xác từng fold, số tham số mỗi HMM)
results/cv_table.md           bảng CV dạng báo cáo
results/models_best.pkl       5 HMM đã huấn luyện (kèm lịch sử tham số qua các vòng EM)
results/predictions_test.csv  70 file test: nhãn đúng, nhãn dự đoán, Đúng/Sai, log-likelihood của 5 HMM
results/confusion_matrix.csv
results/summary.txt
```

### Hình trực quan cho từng bước (thư mục `figures/`)

| Bước | Hình | Nội dung |
|---|---|---|
| 0. Dữ liệu | `B0_1_tong_quan_du_lieu.png` | Người nói × nguyên âm, độ dài từng file, giới tính, bảng kiểm tra so với đề |
| 1. Tách nguyên âm | `B1_1_cac_buoc_tach_nguyen_am.png` | Từng bước: tín hiệu gốc → lọc thông cao → STE và ngưỡng → mặt nạ → vùng nguyên âm |
| | `B1_2_tach_nguyen_am_5_nguyen_am.png` | Kết quả trên 5 nguyên âm của một người nói |
| | `B1_3_do_dai_vung_nguyen_am.png` | Phân bố độ dài vùng nguyên âm (train / test) |
| 2. MFCC | `B2_1_quy_trinh_MFCC.png` | Phổ STFT → phổ Mel → MFCC → Δ → ΔΔ |
| | `B2_2_vector_MFCC_trung_binh.png` | 5 vector MFCC trung bình của 5 nguyên âm trên cùng 1 đồ thị |
| | `B2_3_khong_gian_MFCC_2D.png` | 5 nguyên âm trên 2 chiều MFCC (từng khung / từng file) |
| 3. Huấn luyện HMM | `B3_1_khoi_tao_va_phan_doan_trang_thai.png` | Khởi tạo chia đều so với phân đoạn Viterbi sau huấn luyện |
| | `B3_2_hoi_tu_loglik.png` | Hội tụ log-likelihood của EM cho 5 HMM |
| | `B3_3_hoi_tu_trang_thai_GMM_2D.png` | Quá trình hội tụ của các trạng thái GMM (đường đi của tâm + khoảng cách tới điểm hội tụ) |
| | `B3_4_ma_tran_chuyen_trang_thai.png` | Ma trận A sau huấn luyện + thời lượng kỳ vọng mỗi trạng thái |
| | `B3_5_tham_so_GMM_2D.png` | Elip Gauss (covariance đường chéo) của các trạng thái |
| 4. Chọn mô hình | `B4_1_cv_heatmap.png` | Bảng 27 cấu hình {N_MFCC, nStates, nMixes} |
| | `B4_2_cv_theo_fold.png` | Từng fold; ảnh hưởng của từng siêu tham số |
| 5. Kiểm thử | `B5_1_ma_tran_nham_lan.png` | Ma trận nhầm lẫn (đánh dấu nguyên âm đúng nhiều nhất / bị nhầm nhiều nhất) |
| | `B5_2_ket_qua_tung_file.png` | Đúng/Sai của từng file test |
| | `B5_3_phan_tich_file_sai.png` | Log-likelihood của 5 HMM trên các file sai |
| 6. Viterbi | `B6_1_viterbi_5_mau.png` | Chuỗi trạng thái tối ưu trên 5 mẫu test ngẫu nhiên (mỗi nguyên âm 1 mẫu) |

Môi trường đã chạy: Python 3.13, hmmlearn 0.3.3, librosa 1.0.1, numpy 2.5. Khi đổi phiên bản thư viện,
các con số có thể lệch nhẹ.

## Tài liệu tham khảo

- L. R. Rabiner, "A tutorial on hidden Markov models and selected applications in speech recognition", Proc. IEEE, 1989.
- Lê Vũ Công Hòa và cộng sự, "Xây dựng mô-đun điều khiển bằng giọng nói trong ứng dụng đọc báo điện tử cho người khiếm thị", CITA 2017.
- Ninh Khánh Duy, slide "Nhận dạng tiếng nói rời rạc với HMM" và Chapter 6 – Speech Signal Processing.
