# BT3: Nhận dạng nguyên âm bằng MFCC và GMM-HMM

## Cài đặt

Mở PowerShell tại thư mục dự án và cài các thư viện:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Chạy

```powershell
.\.venv\Scripts\python.exe train_hmm_vowels.py
```

Mặc định chương trình đọc dữ liệu từ `NguyenAmHuanLuyen` và `NguyenAmKiemThu`, sau đó ghi kết quả vào `results_bt3`. Có thể thay đổi đường dẫn và số vòng EM:

```powershell
.\.venv\Scripts\python.exe train_hmm_vowels.py --train-dir "C:\duong-dan\train" --test-dir "C:\duong-dan\test" --output-dir "C:\duong-dan\results" --max-iter 100
```

Chương trình tự tách validation theo người nói trong tập huấn luyện, khảo sát đủ 27 tổ hợp `{N_MFCC, nStates, nMixes}`, chọn cấu hình theo accuracy validation, huấn luyện lại cấu hình tối ưu trên toàn bộ tập huấn luyện rồi mới đánh giá tập test.

## Kết quả được tạo

- `preprocessing_steps.png`: waveform, vùng tiếng nói sau khi cắt lặng và MFCC của một mẫu mỗi nguyên âm.
- `validation_results.csv`, `validation_accuracy_heatmaps.png`: bảng và hình accuracy validation cho 27 cấu hình.
- `best_model_config.json`, `best_gmm_hmm_models.joblib`: cấu hình được chọn và năm mô hình cuối.
- `test_predictions.csv`, `test_confusion_matrix.csv`, `test_confusion_matrix.png`: dự đoán từng file, confusion matrix và độ chính xác test.
- `em_convergence.png`, `training_log_likelihood.csv`: log-likelihood theo vòng lặp EM của từng mô hình nguyên âm.
- `viterbi_test_examples.png`, `viterbi_test_examples.csv`: chuỗi trạng thái Viterbi của tối đa năm mẫu test chọn ngẫu nhiên có seed cố định.
- `preprocessing_segments.csv`: thời điểm bắt đầu/kết thúc vùng tiếng nói phát hiện được.

Mỗi file đầu vào cần có cấu trúc `speaker/vowel.wav`, với `vowel` thuộc `a`, `e`, `i`, `o`, `u` và tần số lấy mẫu 16 kHz.
