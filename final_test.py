"""Bước 5: huấn luyện lại mô hình tối ưu trên TOÀN BỘ tập huấn luyện, kiểm thử trên tập kiểm thử.

Kết quả:
  results/models_best.pkl        5 HMM đã huấn luyện (+ cấu hình)
  results/predictions_test.csv   nhãn dự đoán từng file, Đúng/Sai, log-likelihood 5 mô hình
  results/confusion_matrix.csv / figures/confusion_matrix.png
  results/summary.txt
"""
import os
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from features import load_dataset, extract_all, VOWELS
from hmm_model import train_all, predict
from select_model import choose_best
from plot_style import apply_style, TEXT, TEXT2, SEQ_BLUE, CRITICAL


def plot_confusion(cm, acc, cfg, path):
    """Vẽ ma trận nhầm lẫn; đánh dấu (kể cả khi bằng nhau) nguyên âm đúng nhiều nhất và ô nhầm nhiều nhất."""
    apply_style()
    n = len(VOWELS)
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    ax.imshow(cm, cmap=SEQ_BLUE, vmin=0, vmax=cm.max())
    ax.grid(False)
    diag = np.diag(cm)
    best = [i for i in range(n) if diag[i] == diag.max()]
    off = cm.copy(); np.fill_diagonal(off, 0)
    worst = [tuple(p) for p in np.argwhere(off == off.max())] if off.max() > 0 else []
    for i in range(n):
        for j in range(n):
            v = cm[i, j]
            ax.text(j, i, str(v), ha='center', va='center', fontsize=13,
                    color='white' if v > cm.max() * 0.55 else TEXT,
                    fontweight='bold' if (i == j and i in best) or (i, j) in worst else 'normal')
    for i in best:
        ax.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, fill=False, ec='#008a17', lw=3))
    for (i, j) in worst:
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=CRITICAL, lw=3, ls='--'))
    ax.set_xticks(range(n), [f'/{v}/' for v in VOWELS])
    ax.set_yticks(range(n), [f'/{v}/' for v in VOWELS])
    ax.set_xlabel('Nhãn dự đoán'); ax.set_ylabel('Nhãn đúng')
    ax.set_title(f'Ma trận nhầm lẫn trên tập kiểm thử — độ chính xác {acc:.2f}%\n'
                 f'N_MFCC={cfg[0]}, nStates={cfg[1]}, nMixes={cfg[2]}', fontsize=11)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    note = ('Khung xanh liền: nhận dạng đúng nhiều nhất — '
            + ', '.join(f'/{VOWELS[i]}/' for i in best) + f' ({diag.max()}/{cm[best[0]].sum()})')
    if worst:
        note += ('\nKhung đỏ nét đứt: nhầm nhiều nhất — '
                 + ', '.join(f'/{VOWELS[i]}/→/{VOWELS[j]}/' for i, j in worst) + f' ({off.max()} lần)')
    fig.text(0.02, 0.01, note, fontsize=9, color=TEXT2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='data/NguyenAmHuanLuyen-16k')
    ap.add_argument('--test', default='data/NguyenAmKiemThu-16k')
    ap.add_argument('--cv', default='results/cv_results.csv')
    ap.add_argument('--n_mfcc', type=int); ap.add_argument('--n_states', type=int); ap.add_argument('--n_mix', type=int)
    args = ap.parse_args()
    os.makedirs('results', exist_ok=True); os.makedirs('figures', exist_ok=True)

    if args.n_mfcc:
        cfg = (args.n_mfcc, args.n_states, args.n_mix)
    else:
        b = choose_best(pd.read_csv(args.cv))
        cfg = (int(b.N_MFCC), int(b.nStates), int(b.nMixes))
    d, s, m = cfg
    print(f'Cấu hình: N_MFCC={d}, nStates={s}, nMixes={m}')

    tr, te = load_dataset(args.train), load_dataset(args.test)
    Xtr, Xte = extract_all(tr, d), extract_all(te, d)
    models = train_all(Xtr, [it['label'] for it in tr], s, m, track=True)
    joblib.dump({'config': cfg, 'models': models}, 'results/models_best.pkl')

    rows = []
    for it, X in zip(te, Xte):
        pred, sc = predict(models, X)
        rows.append({'file': f"{it['speaker']}/{it['label']}.wav", 'speaker': it['speaker'],
                     'true': it['label'], 'pred': pred, 'ket_qua': 'Đúng' if pred == it['label'] else 'Sai',
                     'n_frames': len(X), **{f'logL_{v}': round(sc[v], 2) for v in VOWELS}})
    df = pd.DataFrame(rows)
    df.to_csv('results/predictions_test.csv', index=False, encoding='utf-8-sig')

    acc = 100 * (df.true == df.pred).mean()
    cm = pd.crosstab(pd.Categorical(df.true, VOWELS), pd.Categorical(df.pred, VOWELS), dropna=False).values
    pd.DataFrame(cm, index=[f'/{v}/' for v in VOWELS], columns=[f'/{v}/' for v in VOWELS]) \
        .to_csv('results/confusion_matrix.csv', encoding='utf-8-sig')
    plot_confusion(cm, acc, cfg, 'figures/B5_1_ma_tran_nham_lan.png')

    per = {v: 100 * cm[i, i] / cm[i].sum() for i, v in enumerate(VOWELS)}
    summary = [f'Cấu hình tối ưu: N_MFCC={d}, nStates={s}, nMixes={m}',
               f'Huấn luyện: {len(tr)} file / {len(set(i["speaker"] for i in tr))} người nói',
               f'Kiểm thử : {len(te)} file / {len(set(i["speaker"] for i in te))} người nói',
               f'Độ chính xác tổng hợp trên tập kiểm thử: {acc:.2f}% ({int((df.true == df.pred).sum())}/{len(df)})',
               'Độ chính xác từng nguyên âm: ' + ', '.join(f'/{v}/ {p:.1f}%' for v, p in per.items()),
               'Các file nhận dạng sai: ' + (', '.join(f"{r.file}→/{r.pred}/" for r in df[df.true != df.pred].itertuples()) or 'không có')]
    open('results/summary.txt', 'w', encoding='utf-8').write('\n'.join(summary) + '\n')
    print('\n'.join(summary))
    print(pd.DataFrame(cm, index=VOWELS, columns=VOWELS))


if __name__ == '__main__':
    main()
