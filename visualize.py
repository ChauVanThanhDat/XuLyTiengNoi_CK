"""Trực quan hoá chi tiết cho từng bước triển khai Bài 3 (MFCC + HMM).

Bước 0 – Dữ liệu
  B0_1_tong_quan_du_lieu.png          số người nói, giới tính, độ dài từng file, kiểm tra định dạng
Bước 1 – Tách nguyên âm / khoảng lặng
  B1_1_cac_buoc_tach_nguyen_am.png    từng bước: lọc thông cao → STE → ngưỡng → lấp khe → đoạn dài nhất
  B1_2_tach_nguyen_am_5_nguyen_am.png kết quả trên 5 nguyên âm của một người nói
  B1_3_do_dai_vung_nguyen_am.png      phân bố độ dài vùng nguyên âm (train / test)
Bước 2 – Trích đặc trưng MFCC
  B2_1_quy_trinh_MFCC.png             phổ → phổ Mel → MFCC 13 → Δ → ΔΔ của một file
  B2_2_vector_MFCC_trung_binh.png     5 vector MFCC trung bình của 5 nguyên âm trên cùng 1 đồ thị
  B2_3_khong_gian_MFCC_2D.png         các khung / các file trên mặt phẳng 2 hệ số MFCC
Bước 3 – Huấn luyện HMM (mô hình tối ưu)
  B3_1_khoi_tao_va_phan_doan_trang_thai.png  chia đều (khởi tạo) vs. Viterbi (sau huấn luyện)
  B3_2_hoi_tu_loglik.png              log-likelihood qua các vòng EM của 5 HMM
  B3_3_hoi_tu_trang_thai_GMM_2D.png   đường đi của tâm các trạng thái qua các vòng EM
  B3_4_ma_tran_chuyen_trang_thai.png  ma trận A sau huấn luyện + thời lượng kỳ vọng mỗi trạng thái
  B3_5_tham_so_GMM_2D.png             elip Gauss (covariance đường chéo) của các trạng thái
Bước 4 – Chọn mô hình (cross-validation)
  B4_1_cv_heatmap.png, B4_2_cv_theo_fold.png
Bước 5 – Kiểm thử
  B5_1_ma_tran_nham_lan.png (final_test.py), B5_2_ket_qua_tung_file.png, B5_3_phan_tich_file_sai.png
Bước 6 – Giải mã Viterbi
  B6_1_viterbi_5_mau.png              chuỗi trạng thái tối ưu trên 5 mẫu kiểm thử ngẫu nhiên
"""
import argparse
import joblib
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Patch

from features import (load_dataset, extract, extract_all, segment_vowel, segment_vowel_steps, mfcc_full,
                      SR, HOP, N_FFT, N_MELS, FRAME_LEN, VOWELS)
from hmm_model import predict, uniform_segments
from select_model import N_MFCC_LIST, N_STATES_LIST, N_MIX_LIST, choose_best
from plot_style import (apply_style, VOWEL_COLORS, VOWEL_MARKERS, STATE_COLORS, TEXT, TEXT2, SEQ_BLUE,
                        CRITICAL)

GOOD = '#008a17'
OUT = 'figures'


def save(fig, name, dpi=150):
    fig.savefig(f'{OUT}/{name}', dpi=dpi)
    plt.close(fig)
    print('  ', name)


def frame_t(n):
    return np.arange(n) * HOP / SR


def clean_heat(ax):
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


# ----------------------------------------------------------------------------- Bước 0
def step0_data(tr, te):
    apply_style()
    def info(items):
        rows = []
        for it in items:
            i = sf.info(it['path'])
            rows.append(dict(speaker=it['speaker'], label=it['label'], sr=i.samplerate, ch=i.channels,
                             subtype=i.subtype, dur=i.duration))
        return pd.DataFrame(rows)
    dtr, dte = info(tr), info(te)

    fig = plt.figure(figsize=(14, 9.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.25], height_ratios=[1, 1], wspace=0.35, hspace=0.45)
    vmax = max(dtr.dur.max(), dte.dur.max())
    for col, (d, name) in enumerate([(dtr, 'Tập huấn luyện (NguyenAmHuanLuyen-16k)'),
                                     (dte, 'Tập kiểm thử (NguyenAmKiemThu-16k)')]):
        ax = fig.add_subplot(gs[:, col])
        piv = d.pivot(index='speaker', columns='label', values='dur')[VOWELS]
        ax.imshow(piv.values, cmap=SEQ_BLUE, vmin=0, vmax=vmax, aspect='auto')
        for i in range(piv.shape[0]):
            for j in range(5):
                v = piv.values[i, j]
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7,
                        color='white' if v > 0.6 * vmax else TEXT)
        ax.set_xticks(range(5), [f'/{v}/' for v in VOWELS])
        ax.set_yticks(range(len(piv)), piv.index, fontsize=8)
        ax.set_title(f'{name}\n{d.speaker.nunique()} người nói × 5 nguyên âm = {len(d)} file\n'
                     f'(ô = độ dài file, giây)', fontsize=10)
        clean_heat(ax)

    ax = fig.add_subplot(gs[0, 2])
    g = lambda d: d.drop_duplicates('speaker').speaker.str[2].value_counts()
    gt, ge = g(dtr), g(dte)
    x = np.arange(2)
    for k, (lab, col) in enumerate([('M', '#257de0'), ('F', '#f47230')]):
        vals = [gt.get(lab, 0), ge.get(lab, 0)]
        bars = ax.bar(x + (k - 0.5) * 0.36, vals, width=0.34, color=col, label='Nam' if lab == 'M' else 'Nữ')
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.3, str(v), ha='center', fontsize=9, color=TEXT)
    ax.set_xticks(x, ['Huấn luyện', 'Kiểm thử'])
    ax.set_ylabel('Số người nói')
    ax.set_title('Số người nói theo giới tính (ký tự thứ 3 của mã: M/F)', fontsize=10)
    ax.legend()

    ax = fig.add_subplot(gs[1, 2])
    ax.axis('off')
    fmt = lambda d: (f"{', '.join(map(str, d.sr.unique()))} Hz, {', '.join(map(str, d.ch.unique()))} kênh (mono), "
                     f"{', '.join(d.subtype.unique())}")
    lines = [
        ('Kiểm tra so với đề', None),
        (f'Tên thư mục: NguyenAmHuanLuyen-16k / NguyenAmKiemThu-16k', True),
        (f'Định dạng train: {fmt(dtr)}', True),
        (f'Định dạng test : {fmt(dte)}', True),
        (f'Mỗi người nói đủ 5 file a/e/i/o/u: train {"có" if (dtr.groupby("speaker").size() == 5).all() else "KHÔNG"}, '
         f'test {"có" if (dte.groupby("speaker").size() == 5).all() else "KHÔNG"}', True),
        (f'Không trùng người nói giữa train và test: '
         f'{"đúng" if not set(dtr.speaker) & set(dte.speaker) else "SAI"}', not set(dtr.speaker) & set(dte.speaker)),
        (f'Số lượng: đề ghi 21 người / 105 file mỗi tập;', False),
        (f'thực tế: train {dtr.speaker.nunique()} người / {len(dtr)} file, '
         f'test {dte.speaker.nunique()} người / {len(dte)} file', None),
        (f'Độ dài file: {dtr.dur.min():.2f}–{dtr.dur.max():.2f} s (train), '
         f'{dte.dur.min():.2f}–{dte.dur.max():.2f} s (test)', None),
    ]
    y = 0.98
    for txt, ok in lines:
        if ok is None and txt.startswith('Kiểm tra'):
            ax.text(0, y, txt, fontsize=11, fontweight='bold', color=TEXT, va='top', transform=ax.transAxes)
        else:
            mark = '' if ok is None else ('✓ ' if ok else '✗ ')
            col = TEXT if ok is None else (GOOD if ok else CRITICAL)
            ax.text(0, y, mark, fontsize=10, color=col, va='top', transform=ax.transAxes, fontweight='bold')
            ax.text(0.05, y, txt, fontsize=9.5, color=TEXT, va='top', transform=ax.transAxes)
        y -= 0.105
    fig.suptitle('Bước 0 – Tổng quan và kiểm tra dữ liệu', fontsize=13)
    save(fig, 'B0_1_tong_quan_du_lieu.png')
    return dtr, dte


# ----------------------------------------------------------------------------- Bước 1
def step1_segmentation(tr, te):
    apply_style()
    # B1_1: các bước trên một file có nhiễu tần số thấp
    it = next(i for i in tr if i['speaker'] == '10MSD' and i['label'] == 'u')
    y, _ = librosa.load(it['path'], sr=SR)
    r = segment_vowel_steps(y)
    t = np.arange(len(y)) / SR
    tf = frame_t(len(r['ste_db']))
    fig, axes = plt.subplots(5, 1, figsize=(12, 11), sharex=True,
                             gridspec_kw={'height_ratios': [1, 1, 1.3, 0.7, 1]})
    axes[0].plot(t, y, color='#9c9c9c', lw=0.6)
    axes[0].set_title('(1) Tín hiệu gốc — có tiếng ù / hơi thở tần số thấp ở hai đầu', loc='left', fontsize=10)
    axes[1].plot(t, r['y_hp'], color='#257de0', lw=0.6)
    axes[1].set_title('(2) Sau lọc thông cao Butterworth bậc 4, fc = 150 Hz (chỉ dùng để phân đoạn)',
                      loc='left', fontsize=10)
    ax = axes[2]
    ax.plot(tf, r['ste_db_raw'], color='#9c9c9c', lw=1.5, ls='--', label='STE tín hiệu gốc')
    ax.plot(tf, r['ste_db'], color='#257de0', lw=2, label='STE sau lọc')
    ax.axhline(r['thr'], color=CRITICAL, lw=1.5, ls=':', label=f'Ngưỡng = max − 25 dB = {r["thr"]:.1f} dB')
    ax.set_ylabel('STE (dB)')
    ax.legend(loc='upper right', fontsize=8, ncol=3)
    ax.set_title('(3) Năng lượng ngắn hạn STE (khung 25 ms, bước 10 ms) và ngưỡng', loc='left', fontsize=10)
    ax = axes[3]
    masks = np.vstack([r['mask_raw'], r['mask_filled'], r['mask_final']]).astype(float)
    ax.imshow(masks, aspect='auto', cmap=matplotlib.colors.ListedColormap(['#f2f2f2', '#f2a600']),
              extent=(tf[0], tf[-1] + HOP / SR, 2.5, -0.5), interpolation='nearest')
    ax.set_yticks([0, 1, 2], ['STE > ngưỡng', 'lấp khe ≤ 100 ms', 'đoạn dài nhất'], fontsize=8)
    ax.grid(False)
    ax.set_title('(4) Mặt nạ tiếng nói qua từng bước (vàng = tiếng nói)', loc='left', fontsize=10)
    ax = axes[4]
    ax.plot(t, y, color='#9c9c9c', lw=0.6)
    s, e = r['start'], r['end']
    ax.axvspan(s * HOP / SR, e * HOP / SR, color='#f2a600', alpha=0.3, lw=0)
    ax.set_title(f'(5) Kết quả: vùng nguyên âm {s * HOP / SR:.2f}–{e * HOP / SR:.2f} s ({e - s} khung) '
                 f'→ đưa toàn bộ vùng này vào HMM', loc='left', fontsize=10)
    ax.set_xlabel('Thời gian (s)')
    fig.suptitle(f'Bước 1 – Tách nguyên âm khỏi khoảng lặng: {it["speaker"]}/{it["label"]}.wav', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, 'B1_1_cac_buoc_tach_nguyen_am.png')

    # B1_2: 5 nguyên âm của một người nói
    spk = '01MDA'
    fig, axes = plt.subplots(2, 5, figsize=(16, 5.5), gridspec_kw={'height_ratios': [1.3, 1]})
    for j, v in enumerate(VOWELS):
        it = next(i for i in tr if i['speaker'] == spk and i['label'] == v)
        y, _ = librosa.load(it['path'], sr=SR)
        r = segment_vowel_steps(y)
        t = np.arange(len(y)) / SR
        tf = frame_t(len(r['ste_db']))
        a0, a1 = axes[0, j], axes[1, j]
        a0.plot(t, y, color='#9c9c9c', lw=0.5)
        a0.axvspan(r['start'] * HOP / SR, r['end'] * HOP / SR, color=VOWEL_COLORS[v], alpha=0.3, lw=0)
        a0.set_title(f'/{v}/ — {(r["end"] - r["start"]) * 10} ms', fontsize=11)
        a1.plot(tf, r['ste_db'], color=VOWEL_COLORS[v], lw=1.8)
        a1.axhline(r['thr'], color=CRITICAL, lw=1.2, ls=':')
        a1.set_xlabel('Thời gian (s)')
        if j == 0:
            a0.set_ylabel('Biên độ'); a1.set_ylabel('STE (dB)')
    fig.suptitle(f'Bước 1 – Kết quả tách nguyên âm cho 5 file của người nói {spk} '
                 '(trên: dạng sóng + vùng nguyên âm; dưới: STE và ngưỡng)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, 'B1_2_tach_nguyen_am_5_nguyen_am.png')

    # B1_3: phân bố độ dài
    rows = []
    for name, items in [('Huấn luyện', tr), ('Kiểm thử', te)]:
        for it in items:
            y, _ = librosa.load(it['path'], sr=SR)
            s, e, _, _ = segment_vowel(y)
            rows.append(dict(set=name, label=it['label'], ms=(e - s) * 10))
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    rng = np.random.default_rng(0)
    for j, v in enumerate(VOWELS):
        for k, (name, mk) in enumerate([('Huấn luyện', 'o'), ('Kiểm thử', 's')]):
            vals = d[(d.label == v) & (d.set == name)].ms.values
            x = j + (k - 0.5) * 0.36
            ax.boxplot(vals, positions=[x], widths=0.28, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor='white', edgecolor='#9c9c9c'),
                       medianprops=dict(color=TEXT), whiskerprops=dict(color='#9c9c9c'),
                       capprops=dict(color='#9c9c9c'))
            ax.scatter(x + rng.uniform(-0.08, 0.08, len(vals)), vals, s=14, color=VOWEL_COLORS[v],
                       marker=mk, alpha=0.8, lw=0, zorder=3)
    ax.set_xticks(range(5), [f'/{v}/' for v in VOWELS])
    ax.set_ylabel('Độ dài vùng nguyên âm (ms)')
    ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', color='#666666', label='Huấn luyện (trái)'),
                       plt.Line2D([], [], marker='s', ls='', color='#666666', label='Kiểm thử (phải)')],
              loc='upper right')
    ax.set_title(f'Bước 1 – Độ dài vùng nguyên âm tách được: {d.ms.min()}–{d.ms.max()} ms, trung vị '
                 f'{int(d.ms.median())} ms (≥ nStates khung ở mọi file)', fontsize=11)
    fig.tight_layout()
    save(fig, 'B1_3_do_dai_vung_nguyen_am.png')


# ----------------------------------------------------------------------------- Bước 2
def step2_features(tr, Xtr39):
    apply_style()
    it = next(i for i in tr if i['speaker'] == '01MDA' and i['label'] == 'a')
    y, _ = librosa.load(it['path'], sr=SR)
    s, e, _, _ = segment_vowel(y)
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP, win_length=FRAME_LEN,
                                                     window='hamming')), ref=np.max)
    Mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP,
                                                             win_length=FRAME_LEN, window='hamming',
                                                             n_mels=N_MELS), ref=np.max)
    F = mfcc_full(y)
    T = F.shape[1]
    ext = (0, T * HOP / SR)
    fig, axes = plt.subplots(6, 1, figsize=(12, 14), sharex=True,
                             gridspec_kw={'height_ratios': [0.7, 1.3, 1, 1, 1, 1]})
    axes[0].plot(np.arange(len(y)) / SR, y, color='#9c9c9c', lw=0.5)
    axes[0].set_title('(1) Tín hiệu; vùng nguyên âm (Bước 1) giới hạn bởi hai vạch đỏ', loc='left', fontsize=10)
    panels = [
        (S, '(2) Phổ biên độ STFT (dB) — cửa sổ Hamming 25 ms, bước 10 ms, N_FFT = 512', (0, SR / 2), 'Tần số (Hz)', 'magma'),
        (Mel, f'(3) Phổ Mel (dB) — {N_MELS} bộ lọc tam giác thang Mel', (0, N_MELS), 'Bộ lọc Mel', 'magma'),
        (F[1:13], '(4) MFCC tĩnh = DCT của log phổ Mel: vẽ c1…c12 (c0 ≈ log năng lượng, thang lớn hơn nhiều nên không vẽ '
                  'chung) → cùng c0 là 13 chiều', (0.5, 12.5), 'Hệ số', 'coolwarm'),
        (F[13:26], '(5) Δ MFCC (đạo hàm bậc 1, cửa sổ 9 khung) → 26 chiều', (0, 13), 'Hệ số Δ', 'coolwarm'),
        (F[26:39], '(6) ΔΔ MFCC (đạo hàm bậc 2) → 39 chiều', (0, 13), 'Hệ số ΔΔ', 'coolwarm'),
    ]
    for ax, (M, title, yr, ylab, cmap) in zip(axes[1:], panels):
        if cmap == 'coolwarm':
            lim = np.percentile(np.abs(M), 98)
            ax.imshow(M, aspect='auto', origin='lower', cmap=cmap, vmin=-lim, vmax=lim,
                      extent=(ext[0], ext[1], yr[0], yr[1]))
        else:
            ax.imshow(M, aspect='auto', origin='lower', cmap=cmap, extent=(ext[0], ext[1], yr[0], yr[1]))
        ax.set_ylabel(ylab)
        ax.set_title(title, loc='left', fontsize=10)
        ax.grid(False)
    for ax in axes:
        for x in (s * HOP / SR, e * HOP / SR):
            ax.axvline(x, color=CRITICAL, lw=1.5)
    axes[-1].set_xlabel('Thời gian (s)')
    fig.suptitle(f'Bước 2 – Quy trình trích đặc trưng MFCC: {it["speaker"]}/{it["label"]}.wav '
                 f'(chỉ các khung giữa hai vạch đỏ được đưa vào HMM: {e - s} khung × 39 chiều)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, 'B2_1_quy_trinh_MFCC.png')

    # B2_2: 5 vector MFCC trung bình
    X_by_v = {v: np.vstack([x for x, i in zip(Xtr39, tr) if i['label'] == v]) for v in VOWELS}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={'width_ratios': [1, 3]})
    ax = axes[0]
    for j, v in enumerate(VOWELS):
        m0 = X_by_v[v][:, 0]
        ax.bar(j, m0.mean(), color=VOWEL_COLORS[v], width=0.6)
        ax.text(j, m0.mean() - 8, f'{m0.mean():.0f}', ha='center', fontsize=9, color=TEXT)
    ax.set_xticks(range(5), [f'/{v}/' for v in VOWELS])
    ax.set_title('c0 (≈ log năng lượng)', fontsize=10)
    ax = axes[1]
    k = np.arange(1, 13)
    for v in VOWELS:
        mu = X_by_v[v][:, 1:13].mean(0)
        ax.plot(k, mu, color=VOWEL_COLORS[v], marker=VOWEL_MARKERS[v], markersize=7, label=f'/{v}/')
    ax.axhline(0, color='#bbbbbb', lw=1)
    ax.set_xticks(k, [f'c{i}' for i in k])
    ax.set_xlabel('Hệ số MFCC'); ax.set_ylabel('Giá trị trung bình')
    ax.set_title('c1…c12 — trung bình trên mọi khung vùng nguyên âm của 28 người nói', fontsize=10)
    ax.legend(ncol=5, loc='lower right')
    fig.suptitle('Bước 2 – 05 vector đặc trưng MFCC (13 chiều) biểu diễn 05 nguyên âm', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, 'B2_2_vector_MFCC_trung_binh.png')

    # B2_3: không gian 2D
    i, j = best_pair(X_by_v)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharex=True, sharey=True)
    ax = axes[0]
    for v in VOWELS:
        X = X_by_v[v]
        ax.scatter(X[:, i], X[:, j], s=6, alpha=0.25, color=VOWEL_COLORS[v], marker=VOWEL_MARKERS[v], lw=0)
    ax.set_title(f'Từng khung (10 ms) — {sum(len(x) for x in Xtr39)} khung', loc='left', fontsize=10)
    ax.set_xlabel(f'MFCC c{i}'); ax.set_ylabel(f'MFCC c{j}')
    ax = axes[1]
    for v in VOWELS:
        U = np.array([x.mean(0) for x, it2 in zip(Xtr39, tr) if it2['label'] == v])
        ax.scatter(U[:, i], U[:, j], s=55, color=VOWEL_COLORS[v], marker=VOWEL_MARKERS[v], edgecolor='white',
                   lw=1, label=f'/{v}/', alpha=0.9)
        ax.annotate(f'/{v}/', (U[:, i].mean(), U[:, j].mean()), fontsize=13, fontweight='bold', color=TEXT,
                    ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=VOWEL_COLORS[v], alpha=0.85))
    ax.set_title('Trung bình mỗi file (1 điểm = 1 người nói × 1 nguyên âm)', loc='left', fontsize=10)
    ax.set_xlabel(f'MFCC c{i}')
    ax.legend(loc='upper left')
    fig.suptitle(f'Bước 2 – 5 nguyên âm trên không gian 2 chiều (c{i}, c{j}) — 2 hệ số MFCC phân biệt nhất '
                 '(tỉ số Fisher)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, 'B2_3_khong_gian_MFCC_2D.png')
    return X_by_v, (i, j)


def best_pair(X_by_v):
    """2 hệ số MFCC tĩnh (bỏ c0) có tỉ số Fisher (phương sai giữa lớp / trong lớp) lớn nhất."""
    means = np.array([X[:, 1:13].mean(0) for X in X_by_v.values()])
    within = np.mean([X[:, 1:13].var(0) for X in X_by_v.values()], axis=0)
    a, b = np.argsort(means.var(0) / within)[::-1][:2] + 1
    return tuple(sorted((int(a), int(b))))


# ----------------------------------------------------------------------------- Bước 3
def step3_training(models, cfg, tr, Xtr, X_by_v, pair):
    apply_style()
    d, n_states, n_mix = cfg
    i, j = pair

    # B3_1: khởi tạo chia đều vs Viterbi sau huấn luyện
    fig, axes = plt.subplots(5, 1, figsize=(12, 12))
    rng = np.random.default_rng(7)
    for ax, v in zip(axes, VOWELS):
        idx = [k for k, it in enumerate(tr) if it['label'] == v]
        k = idx[rng.integers(len(idx))]
        X = Xtr[k]
        T = len(X)
        init = uniform_segments(T, n_states)
        _, vit = models[v].decode(X, algorithm='viterbi')
        lim = np.percentile(np.abs(X[:, 1:13]), 98)
        ax.imshow(X[:, 1:13].T, aspect='auto', origin='lower', cmap='coolwarm', vmin=-lim, vmax=lim,
                  extent=(-0.5, T - 0.5, 0.5, 12.5))
        cm = matplotlib.colors.ListedColormap(STATE_COLORS[:n_states])
        ax.imshow(init[None], aspect='auto', cmap=cm, vmin=-0.5, vmax=n_states - 0.5,
                  extent=(-0.5, T - 0.5, 15.5, 13.5))
        ax.imshow(vit[None], aspect='auto', cmap=cm, vmin=-0.5, vmax=n_states - 0.5,
                  extent=(-0.5, T - 0.5, 18.5, 16.5))
        ax.set_ylim(0.5, 18.5)
        ax.set_yticks([3, 6, 9, 12, 14.5, 17.5], ['c3', 'c6', 'c9', 'c12', 'Khởi tạo: chia đều', 'Sau EM: Viterbi'],
                      fontsize=8)
        ax.grid(False)
        ax.set_title(f'/{v}/ — {tr[k]["speaker"]}/{v}.wav ({T} khung)', loc='left', fontsize=10)
    axes[-1].set_xlabel('Chỉ số khung (10 ms/khung)')
    axes[0].legend(handles=[Patch(color=STATE_COLORS[s], label=f'S{s + 1}') for s in range(n_states)],
                   ncol=n_states, loc='upper right', bbox_to_anchor=(1, 1.32), fontsize=8)
    fig.suptitle('Bước 3 – Gán khung cho trạng thái: khởi tạo chia đều (dùng để khởi tạo mean/variance) '
                 'và kết quả Viterbi sau huấn luyện\n(nền: MFCC c1…c12 của vùng nguyên âm)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, 'B3_1_khoi_tao_va_phan_doan_trang_thai.png')

    # B3_2: log-likelihood
    n_frames = {v: sum(len(x) for x, it in zip(Xtr, tr) if it['label'] == v) for v in VOWELS}
    fig, ax = plt.subplots(figsize=(9, 5))
    for v in VOWELS:
        h = np.array(models[v].trace_['loglik']) / n_frames[v]
        it_ = np.arange(1, len(h) + 1)
        ax.plot(it_, h, color=VOWEL_COLORS[v], marker=VOWEL_MARKERS[v], markersize=5,
                markevery=max(1, len(h) // 8), label=f'/{v}/: {len(h)} vòng, {h[0]:.2f} → {h[-1]:.2f}')
        ax.annotate(f'/{v}/', (it_[-1], h[-1]), xytext=(6, 0), textcoords='offset points', va='center',
                    fontsize=9, color=TEXT)
    ax.set_xlabel('Vòng lặp EM (Baum-Welch)')
    ax.set_ylabel('log-likelihood trung bình / khung')
    ax.set_title(f'Bước 3 – Hội tụ log-likelihood của thuật toán EM cho 5 HMM\n'
                 f'(N_MFCC={d}, nStates={n_states}, nMixes={n_mix}; dừng khi tăng < 1e-3)', fontsize=11)
    ax.legend(loc='lower right')
    fig.tight_layout()
    save(fig, 'B3_2_hoi_tu_loglik.png')

    # B3_3: đường đi tâm trạng thái qua các vòng EM (hàng trên: 2D phóng to; hàng dưới: khoảng cách 39-D)
    fig, axes = plt.subplots(2, 5, figsize=(19, 8.2), gridspec_kw={'height_ratios': [1.25, 1]})
    for col, v in enumerate(VOWELS):
        ax = axes[0, col]
        X = X_by_v[v]
        means = np.array(models[v].trace_['means'])  # (iter+1, N, D)
        P = means[:, :, [i, j]]
        lo, hi = P.reshape(-1, 2).min(0), P.reshape(-1, 2).max(0)
        pad = np.maximum((hi - lo) * 0.25, 2.0)
        ax.scatter(X[:, i], X[:, j], s=5, color='#d9d9d9', lw=0)
        for s_ in range(n_states):
            path = P[:, s_]
            ax.plot(path[:, 0], path[:, 1], color=STATE_COLORS[s_], lw=1.6, marker='.', markersize=5, zorder=3)
            ax.scatter(*path[0], s=70, facecolor='white', edgecolor=STATE_COLORS[s_], lw=2, zorder=4)
            ax.scatter(*path[-1], s=90, color=STATE_COLORS[s_], edgecolor='white', lw=1.5, zorder=5)
            ax.annotate(f'S{s_ + 1}', path[-1], xytext=(6, 6), textcoords='offset points', fontsize=10,
                        fontweight='bold', color=TEXT)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_title(f'/{v}/ — {len(means) - 1} vòng EM', fontsize=11)
        ax.set_xlabel(f'MFCC c{i}')
        if col == 0:
            ax.set_ylabel(f'MFCC c{j}')
            ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', mfc='white', mec='#666666', label='khởi tạo'),
                               plt.Line2D([], [], marker='o', ls='', color='#666666', label='hội tụ')],
                      loc='lower left', fontsize=8)
        ax = axes[1, col]
        dist = np.linalg.norm(means - means[-1][None], axis=2)  # (iter+1, N)
        for s_ in range(n_states):
            ax.plot(np.arange(len(dist)), dist[:, s_], color=STATE_COLORS[s_], lw=2, label=f'S{s_ + 1}')
        ax.set_yscale('symlog', linthresh=0.1)
        ax.set_xlabel('Vòng lặp EM')
        if col == 0:
            ax.set_ylabel('‖μ(vòng t) − μ(hội tụ)‖ (39 chiều)')
            ax.legend(fontsize=8, ncol=2)
    fig.suptitle('Bước 3 – Quá trình hội tụ của các trạng thái GMM. Trên: đường đi của tâm mỗi trạng thái '
                 f'trên mặt phẳng (c{i}, c{j}) (phóng to; nền xám = khung huấn luyện). '
                 'Dưới: khoảng cách tới tâm hội tụ', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, 'B3_3_hoi_tu_trang_thai_GMM_2D.png')

    # B3_4: ma trận chuyển trạng thái
    fig, axes = plt.subplots(1, 5, figsize=(18, 5.0))
    for ax, v in zip(axes, VOWELS):
        A = models[v].transmat_
        ax.imshow(A, cmap=SEQ_BLUE, vmin=0, vmax=1)
        for a in range(n_states):
            for b in range(n_states):
                if a == b or b == a + 1:
                    ax.text(b, a, f'{A[a, b]:.2f}', ha='center', va='center', fontsize=10,
                            color='white' if A[a, b] > 0.55 else TEXT)
        dur = [10 / (1 - A[s, s]) if A[s, s] < 1 else np.inf for s in range(n_states)]
        ax.set_xticks(range(n_states), [f'S{s + 1}' for s in range(n_states)])
        ax.set_yticks(range(n_states), [f'S{s + 1}' for s in range(n_states)])
        ax.set_title(f'/{v}/', fontsize=12)
        ax.text(0.5, -0.13, 'Thời lượng kỳ vọng:\n' + '  '.join(f'S{q + 1} {x:.0f} ms' for q, x in enumerate(dur[:-1])),
                transform=ax.transAxes, ha='center', va='top', fontsize=9, color=TEXT2)
        clean_heat(ax)
    fig.suptitle('Bước 3 – Ma trận chuyển trạng thái A sau huấn luyện (trái→phải: chỉ a_ii và a_i,i+1 khác 0). '
                 'Thời lượng kỳ vọng = 10 ms / (1 − a_ii)', fontsize=12)
    fig.tight_layout(rect=(0, 0.12, 1, 0.92))
    save(fig, 'B3_4_ma_tran_chuyen_trang_thai.png')

    # B3_5: elip GMM
    fig, ax = plt.subplots(figsize=(9, 7))
    for v in VOWELS:
        X = X_by_v[v]
        ax.scatter(X[:, i], X[:, j], s=3, alpha=0.12, color=VOWEL_COLORS[v], lw=0)
        m = models[v]
        centers = []
        for s in range(n_states):
            for k in range(n_mix):
                mu, var = m.means_[s, k], m.covars_[s, k]
                ax.add_patch(Ellipse((mu[i], mu[j]), 2 * np.sqrt(var[i]), 2 * np.sqrt(var[j]),
                                     fill=False, ec=VOWEL_COLORS[v], lw=1.1, alpha=0.75))
            centers.append((m.weights_[s][:, None] * m.means_[s]).sum(0)[[i, j]])
        centers = np.array(centers)
        ax.plot(centers[:, 0], centers[:, 1], color=VOWEL_COLORS[v], lw=2, zorder=3)
        ax.scatter(centers[:, 0], centers[:, 1], s=[40 + 25 * q for q in range(n_states)],
                   color=VOWEL_COLORS[v], marker=VOWEL_MARKERS[v], edgecolor='white', lw=1.5, zorder=4,
                   label=f'/{v}/')
    ax.set_xlabel(f'MFCC c{i}'); ax.set_ylabel(f'MFCC c{j}')
    ax.legend(loc='upper left')
    ax.set_title(f'Bước 3 – Tham số GMM sau huấn luyện: elip 1σ của {n_mix} Gauss/trạng thái, '
                 f'đường nối tâm S1→S{n_states}\n(điểm nhỏ → lớn = S1 → S{n_states}; elip có trục song song '
                 'trục toạ độ vì covariance đường chéo)', fontsize=10.5)
    fig.tight_layout()
    save(fig, 'B3_5_tham_so_GMM_2D.png')


# ----------------------------------------------------------------------------- Bước 4
def step4_cv(df):
    apply_style()
    best = choose_best(df)
    vmin, vmax = np.nanmin(df.mean_acc), np.nanmax(df.mean_acc)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, d in zip(axes, N_MFCC_LIST):
        M = np.full((3, 3), np.nan); S = np.full_like(M, np.nan)
        for a, m in enumerate(N_MIX_LIST):
            for b, s in enumerate(N_STATES_LIST):
                r = df[(df.N_MFCC == d) & (df.nStates == s) & (df.nMixes == m)].iloc[0]
                M[a, b], S[a, b] = r.mean_acc, r.std_acc
        ax.imshow(M, cmap=SEQ_BLUE, vmin=vmin - 2, vmax=vmax)
        for a in range(3):
            for b in range(3):
                is_best = (d, N_STATES_LIST[b], N_MIX_LIST[a]) == (best.N_MFCC, best.nStates, best.nMixes)
                ax.text(b, a, '–' if np.isnan(M[a, b]) else f'{M[a, b]:.2f}\n±{S[a, b]:.2f}', ha='center',
                        va='center', fontsize=10, fontweight='bold' if is_best else 'normal',
                        color='white' if M[a, b] > vmax - 0.4 * (vmax - vmin) else TEXT)
                if is_best:
                    ax.add_patch(plt.Rectangle((b - .5, a - .5), 1, 1, fill=False, ec=GOOD, lw=3))
        ax.set_xticks(range(3), N_STATES_LIST); ax.set_yticks(range(3), N_MIX_LIST)
        ax.set_xlabel('nStates'); ax.set_ylabel('nMixes'); ax.set_title(f'N_MFCC = {d}')
        clean_heat(ax)
    fig.suptitle('Bước 4 – Độ chính xác (%) trung bình ± độ lệch chuẩn, 7-fold cross-validation chia theo '
                 'người nói (27 cấu hình)', fontsize=12)
    fig.text(0.01, 0.01, f'Khung xanh: mô hình được chọn N_MFCC={best.N_MFCC}, nStates={best.nStates}, '
             f'nMixes={best.nMixes} (cao nhất; nếu bằng nhau chọn mô hình ít tham số hơn).',
             fontsize=9, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    save(fig, 'B4_1_cv_heatmap.png')

    # B4_2: theo fold + theo từng siêu tham số
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw={'width_ratios': [1.6, 1, 1, 1]})
    ax = axes[0]
    rng = np.random.default_rng(0)
    for k, d in enumerate(N_MFCC_LIST):
        sub = df[df.N_MFCC == d].sort_values('mean_acc', ascending=False).iloc[0]
        folds = np.array([float(x) for x in sub.fold_accs.split()])
        ax.bar(k, sub.mean_acc, color='#cce3fd', width=0.6)
        ax.scatter(k + rng.uniform(-0.15, 0.15, len(folds)), folds, color='#257de0', s=28, zorder=3)
        ax.text(k, 76, f'TB {sub.mean_acc:.2f}%', ha='center', fontsize=10, color=TEXT, fontweight='bold')
        ax.text(k, 72, f'nStates={int(sub.nStates)}, nMixes={int(sub.nMixes)}', ha='center', fontsize=8, color=TEXT2)
    ax.set_xticks(range(3), [f'N_MFCC={d}' for d in N_MFCC_LIST])
    ax.set_ylim(70, 102); ax.set_ylabel('Độ chính xác (%)')
    ax.set_title('Cấu hình tốt nhất của mỗi N_MFCC\n(cột = trung bình, chấm = 7 fold)', fontsize=10)
    for ax, col, lst, name in zip(axes[1:], ['N_MFCC', 'nStates', 'nMixes'],
                                  [N_MFCC_LIST, N_STATES_LIST, N_MIX_LIST], ['N_MFCC', 'nStates', 'nMixes']):
        means = [df[df[col] == x].mean_acc.mean() for x in lst]
        ax.plot(range(len(lst)), means, color='#257de0', marker='o', markersize=8)
        for q, mval in enumerate(means):
            ax.text(q, mval + 0.25, f'{mval:.2f}', ha='center', fontsize=9, color=TEXT)
        ax.set_xticks(range(len(lst)), lst); ax.set_xlabel(name)
        ax.set_ylim(min(means) - 1.5, max(means) + 1.5)
        ax.set_title(f'Trung bình theo {name}\n(gộp các tham số còn lại)', fontsize=10)
    axes[1].set_ylabel('Độ chính xác CV (%)')
    fig.suptitle('Bước 4 – Phân tích kết quả cross-validation', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, 'B4_2_cv_theo_fold.png')


# ----------------------------------------------------------------------------- Bước 5
def step5_test(pred_df, models, cfg, te):
    apply_style()
    spk = sorted(pred_df.speaker.unique())
    fig, ax = plt.subplots(figsize=(8, 8.5))
    for a, s in enumerate(spk):
        for b, v in enumerate(VOWELS):
            r = pred_df[(pred_df.speaker == s) & (pred_df.true == v)].iloc[0]
            ok = r.pred == r.true
            ax.add_patch(plt.Rectangle((b - .45, a - .42), .9, .84, fc='#eef7ef' if ok else '#fdecec',
                                       ec=GOOD if ok else CRITICAL, lw=1.2 if ok else 2.5))
            ax.text(b - 0.12, a, f'/{r.pred}/', ha='center', va='center', fontsize=11, color=TEXT,
                    fontweight='normal' if ok else 'bold')
            ax.text(b + 0.25, a, '✓' if ok else '✗', ha='center', va='center', fontsize=12,
                    color=GOOD if ok else CRITICAL)
    ax.set_xlim(-0.6, 4.6); ax.set_ylim(len(spk) - 0.5, -0.5)
    ax.set_xticks(range(5), [f'/{v}/' for v in VOWELS]); ax.set_yticks(range(len(spk)), spk)
    ax.set_xlabel('Nhãn đúng (tên file)'); ax.set_ylabel('Người nói (tập kiểm thử)')
    clean_heat(ax)
    acc = 100 * (pred_df.true == pred_df.pred).mean()
    ax.set_title(f'Bước 5 – Kết quả nhận dạng từng file kiểm thử (ô = nhãn dự đoán)\n'
                 f'Đúng {int((pred_df.true == pred_df.pred).sum())}/{len(pred_df)} = {acc:.2f}%', fontsize=11)
    fig.tight_layout()
    save(fig, 'B5_2_ket_qua_tung_file.png')

    # B5_3: phân tích file sai (và 1 file đúng để so sánh)
    wrong = pred_df[pred_df.true != pred_df.pred]
    right = pred_df[pred_df.true == pred_df.pred].iloc[[0]]
    show = pd.concat([wrong, right])
    fig, axes = plt.subplots(1, len(show), figsize=(5.2 * len(show), 4.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, show.itertuples()):
        sc = np.array([getattr(r, f'logL_{v}') / r.n_frames for v in VOWELS])
        cols = ['#cfcfcf'] * 5
        cols[VOWELS.index(r.pred)] = CRITICAL if r.pred != r.true else GOOD
        cols[VOWELS.index(r.true)] = '#257de0' if r.pred != r.true else GOOD
        ax.bar(range(5), sc, color=cols, width=0.6)
        for q, val in enumerate(sc):
            ax.text(q, val - 1.5, f'{val:.1f}', ha='center', va='top', fontsize=9, color=TEXT)
        srt = np.sort(sc)[::-1]
        ok = r.pred == r.true
        ax.set_title(f'{r.file}: đúng /{r.true}/, dự đoán /{r.pred}/ {"✓" if ok else "✗"}\n'
                     f'chênh lệch top-1 − top-2 = {srt[0] - srt[1]:.2f} / khung', fontsize=10,
                     color=TEXT)
        ax.set_xticks(range(5), [f'λ /{v}/' for v in VOWELS])
        ax.set_ylim(min(sc.min(), -60) - 14, 0)
    axes[0].set_ylabel('log P(O|λ) / khung')
    handles = [Patch(color=CRITICAL, label='mô hình chọn sai'), Patch(color='#257de0', label='mô hình đúng'),
               Patch(color=GOOD, label='chọn đúng'), Patch(color='#cfcfcf', label='mô hình khác')]
    fig.legend(handles=handles, ncol=4, loc='lower center', fontsize=9)
    fig.suptitle('Bước 5 – Phân tích file nhận dạng sai: log-likelihood (chuẩn hoá theo số khung) của 5 HMM',
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.9))
    save(fig, 'B5_3_phan_tich_file_sai.png')


# ----------------------------------------------------------------------------- Bước 6
def step6_viterbi(models, cfg, te, seed=2026):
    """Mỗi nguyên âm chọn ngẫu nhiên 1 file kiểm thử → 5 mẫu."""
    apply_style()
    d, n_states, _ = cfg
    rng = np.random.default_rng(seed)
    picks = [rng.choice([k for k, it in enumerate(te) if it['label'] == v]) for v in VOWELS]
    fig, axes = plt.subplots(5, 3, figsize=(17, 13), gridspec_kw={'width_ratios': [1.1, 1.1, 1]})
    for row, k in enumerate(picks):
        it = te[k]
        y, _ = librosa.load(it['path'], sr=SR)
        s, e, _, _ = segment_vowel(y)
        X = extract(it['path'], d)
        pred, _ = predict(models, X)
        logp, states = models[pred].decode(X, algorithm='viterbi')
        t0 = s * HOP / SR
        ok = 'Đúng' if pred == it['label'] else 'Sai'

        ax = axes[row, 0]
        seg = y[int(t0 * SR): int(e * HOP / SR * SR)]
        ax.plot(t0 + np.arange(len(seg)) / SR, seg, color='#9c9c9c', lw=0.5)
        for st in range(n_states):
            idx = np.where(states == st)[0]
            if len(idx):
                ax.axvspan(t0 + idx[0] * HOP / SR, t0 + (idx[-1] + 1) * HOP / SR, color=STATE_COLORS[st],
                           alpha=0.35, lw=0)
        ax.set_xlim(t0, e * HOP / SR)
        ax.set_title(f"{it['speaker']}/{it['label']}.wav → /{pred}/ ({ok})", loc='left', fontsize=10)
        ax.set_ylabel('Biên độ'); ax.grid(False)

        ax = axes[row, 1]
        S = librosa.amplitude_to_db(np.abs(librosa.stft(seg, n_fft=N_FFT, hop_length=HOP, win_length=FRAME_LEN,
                                                         window='hamming', center=True)), ref=np.max)
        ax.imshow(S[:200], aspect='auto', origin='lower', cmap='magma',
                  extent=(t0, t0 + S.shape[1] * HOP / SR, 0, 200 * SR / N_FFT))
        for st in range(1, len(states)):
            if states[st] != states[st - 1]:
                ax.axvline(t0 + st * HOP / SR, color='white', lw=1.5, ls='--')
        for st in range(n_states):
            idx = np.where(states == st)[0]
            if len(idx):
                ax.text(t0 + (idx[0] + idx[-1] + 1) / 2 * HOP / SR, 5800, f'S{st + 1}', ha='center',
                        color='white', fontsize=9, fontweight='bold')
        ax.set_ylabel('Tần số (Hz)'); ax.grid(False)
        ax.set_title('Phổ STFT với ranh giới trạng thái', loc='left', fontsize=10)

        ax = axes[row, 2]
        ax.step(np.arange(len(states)), states + 1, where='mid', color='#9c9c9c', lw=1.5)
        ax.scatter(np.arange(len(states)), states + 1, c=[STATE_COLORS[q] for q in states], s=16, zorder=3)
        ax.set_yticks(range(1, n_states + 1), [f'S{q}' for q in range(1, n_states + 1)])
        ax.set_ylim(0.5, n_states + 0.5)
        ax.set_title(f'Q* trong HMM /{pred}/, log P(O,Q*|λ) = {logp:.1f}', loc='left', fontsize=10)
    axes[-1, 0].set_xlabel('Thời gian (s)'); axes[-1, 1].set_xlabel('Thời gian (s)')
    axes[-1, 2].set_xlabel('Chỉ số khung (10 ms/khung)')
    axes[0, 0].legend(handles=[Patch(color=STATE_COLORS[q], alpha=0.5, label=f'S{q + 1}') for q in range(n_states)],
                      ncol=n_states, fontsize=8, loc='upper right')
    fig.suptitle('Bước 6 – Chuỗi trạng thái tối ưu Q* (thuật toán Viterbi) trên 5 mẫu kiểm thử ngẫu nhiên '
                 '(mỗi nguyên âm 1 mẫu)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, 'B6_1_viterbi_5_mau.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='data/NguyenAmHuanLuyen-16k')
    ap.add_argument('--test', default='data/NguyenAmKiemThu-16k')
    ap.add_argument('--steps', default='0123456', help='các bước cần vẽ, ví dụ 0156')
    args = ap.parse_args()
    import os
    os.makedirs(OUT, exist_ok=True)

    tr, te = load_dataset(args.train), load_dataset(args.test)
    pack = joblib.load('results/models_best.pkl')
    cfg, models = pack['config'], pack['models']
    Xtr39 = extract_all(tr, 39)
    Xtr = [x[:, :cfg[0]] for x in Xtr39]
    X_by_v = {v: np.vstack([x for x, it in zip(Xtr, tr) if it['label'] == v]) for v in VOWELS}
    pair = best_pair(X_by_v)

    if '0' in args.steps:
        print('Bước 0'); step0_data(tr, te)
    if '1' in args.steps:
        print('Bước 1'); step1_segmentation(tr, te)
    if '2' in args.steps:
        print('Bước 2'); step2_features(tr, Xtr39)
    if '3' in args.steps:
        print('Bước 3'); step3_training(models, cfg, tr, Xtr, X_by_v, pair)
    if '4' in args.steps:
        print('Bước 4'); step4_cv(pd.read_csv('results/cv_results.csv'))
    if '5' in args.steps:
        print('Bước 5'); step5_test(pd.read_csv('results/predictions_test.csv'), models, cfg, te)
    if '6' in args.steps:
        print('Bước 6'); step6_viterbi(models, cfg, te)


if __name__ == '__main__':
    main()
