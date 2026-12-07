"""Bước 1–2: tách nguyên âm khỏi khoảng lặng (STE) và trích đặc trưng MFCC (13/26/39 chiều)."""
import os
import glob
import numpy as np
import librosa
import scipy.signal

SR = 16000
FRAME_LEN = 400      # 25 ms
HOP = 160            # 10 ms
N_FFT = 512
N_MELS = 26
VOWELS = ['a', 'e', 'i', 'o', 'u']
_HP_B, _HP_A = scipy.signal.butter(4, 150 / (SR / 2), 'high')


def load_dataset(root):
    """Trả về list dict {path, speaker, label}. Cấu trúc: root/<mã người nói>/<nguyên âm>.wav"""
    items = []
    for spk_dir in sorted(glob.glob(os.path.join(root, '*'))):
        if not os.path.isdir(spk_dir):
            continue
        for v in VOWELS:
            p = os.path.join(spk_dir, f'{v}.wav')
            if os.path.exists(p):
                items.append({'path': p, 'speaker': os.path.basename(spk_dir), 'label': v})
    return items


def short_time_energy(y):
    frames = librosa.util.frame(np.pad(y, (FRAME_LEN // 2, FRAME_LEN // 2)),
                                frame_length=FRAME_LEN, hop_length=HOP)
    return np.sum(frames.astype(np.float64) ** 2, axis=0)


def segment_vowel_steps(y, rel_threshold_db=-25.0, min_gap_frames=10):
    """Phân đoạn nguyên âm / khoảng lặng bằng năng lượng ngắn hạn (STE), trả về kết quả từng bước.

    1. Lọc thông cao 150 Hz để loại tiếng ù / hơi thở tần số thấp (chỉ dùng cho phân đoạn,
       MFCC vẫn tính trên tín hiệu gốc).
    2. STE theo khung 25 ms, bước 10 ms, đổi sang dB.
    3. Khung là "tiếng nói" nếu STE(dB) > STE_max(dB) + rel_threshold_db.
    4. Lấp các khoảng hở ngắn (<= min_gap_frames) bên trong vùng tiếng nói.
    5. Giữ đoạn tiếng nói liên tục dài nhất (mỗi file chỉ chứa 1 nguyên âm).
    """
    y_hp = scipy.signal.filtfilt(_HP_B, _HP_A, y)
    ste_db_raw = 10 * np.log10(short_time_energy(y) + 1e-10)
    ste_db = 10 * np.log10(short_time_energy(y_hp) + 1e-10)
    thr = ste_db.max() + rel_threshold_db
    mask_raw = ste_db > thr

    mask_filled = mask_raw.copy()
    idx = np.where(mask_filled)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= min_gap_frames:
            mask_filled[a:b] = True

    best, cur_start, best_len = (0, len(ste_db)), None, 0
    for t, s in enumerate(np.append(mask_filled, False)):
        if s and cur_start is None:
            cur_start = t
        elif not s and cur_start is not None:
            if t - cur_start > best_len:
                best_len, best = t - cur_start, (cur_start, t)
            cur_start = None
    mask_final = np.zeros_like(mask_filled)
    mask_final[best[0]:best[1]] = True
    return dict(y_hp=y_hp, ste_db_raw=ste_db_raw, ste_db=ste_db, thr=thr, mask_raw=mask_raw,
                mask_filled=mask_filled, mask_final=mask_final, start=best[0], end=best[1])


def segment_vowel(y, rel_threshold_db=-25.0, min_gap_frames=10):
    """Trả về (start_frame, end_frame) — end không bao gồm —, STE (dB) và ngưỡng."""
    r = segment_vowel_steps(y, rel_threshold_db, min_gap_frames)
    return r['start'], r['end'], r['ste_db'], r['thr']


def mfcc_full(y, n_mfcc=13):
    """MFCC 13 hệ số + Δ + ΔΔ cho cả tín hiệu (shape: 39 x T)."""
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=n_mfcc, n_fft=N_FFT, hop_length=HOP,
                             win_length=FRAME_LEN, window='hamming', n_mels=N_MELS, center=True)
    d1 = librosa.feature.delta(m, order=1, width=9, mode='nearest')
    d2 = librosa.feature.delta(m, order=2, width=9, mode='nearest')
    return np.vstack([m, d1, d2])


def extract(path, n_dim=39):
    """Đọc file → tách nguyên âm → trả về ma trận quan sát O (T x n_dim) của vùng nguyên âm.

    Δ, ΔΔ được tính trên cả file rồi mới cắt vùng nguyên âm (tránh sai ở biên).
    n_dim = 13 (tĩnh), 26 (+Δ), 39 (+Δ+ΔΔ).
    """
    y, _ = librosa.load(path, sr=SR)
    s, e, _, _ = segment_vowel(y)
    feats = mfcc_full(y)
    e = min(e, feats.shape[1])
    return feats[:n_dim, s:e].T


def extract_all(items, n_dim=39):
    return [extract(it['path'], n_dim) for it in items]
