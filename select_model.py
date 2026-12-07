"""Bước 4: chọn mô hình bằng k-fold cross-validation chia theo NGƯỜI NÓI.

Lưới siêu tham số: N_MFCC ∈ {13, 26, 39} × nStates ∈ {3, 4, 5} × nMixes ∈ {1, 2, 3} = 27 bộ.
Kết quả: results/cv_results.csv và results/cv_table.md
"""
import os
import argparse
import itertools
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from features import load_dataset, extract_all
from hmm_model import train_all, predict, n_params

N_MFCC_LIST = [13, 26, 39]
N_STATES_LIST = [3, 4, 5]
N_MIX_LIST = [1, 2, 3]


def speaker_folds(speakers, k, seed=0):
    """Chia danh sách người nói thành k nhóm (cố định seed để tái lập)."""
    spk = sorted(set(speakers))
    rng = np.random.default_rng(seed)
    rng.shuffle(spk)
    return [list(f) for f in np.array_split(spk, k)]


def run_one(feats, labels, speakers, folds, n_dim, n_states, n_mix):
    accs = []
    for val_spk in folds:
        tr = [i for i, s in enumerate(speakers) if s not in val_spk]
        va = [i for i, s in enumerate(speakers) if s in val_spk]
        try:
            models = train_all([feats[n_dim][i] for i in tr], [labels[i] for i in tr], n_states, n_mix)
            correct = sum(predict(models, feats[n_dim][i])[0] == labels[i] for i in va)
            accs.append(correct / len(va))
        except Exception as e:  # mô hình quá phức tạp so với dữ liệu → không huấn luyện được
            return dict(N_MFCC=n_dim, nStates=n_states, nMixes=n_mix, mean_acc=np.nan, std_acc=np.nan,
                        fold_accs='', error=str(e)[:80])
    return dict(N_MFCC=n_dim, nStates=n_states, nMixes=n_mix,
                mean_acc=100 * np.mean(accs), std_acc=100 * np.std(accs),
                fold_accs=' '.join(f'{100*a:.1f}' for a in accs), error='')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='data/NguyenAmHuanLuyen-16k')
    ap.add_argument('--k', type=int, default=7)
    ap.add_argument('--out', default='results')
    ap.add_argument('--jobs', type=int, default=-1)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    items = load_dataset(args.train)
    labels = [it['label'] for it in items]
    speakers = [it['speaker'] for it in items]
    feats = {d: extract_all(items, d) for d in N_MFCC_LIST}
    folds = speaker_folds(speakers, args.k)
    print(f'{len(items)} file, {len(set(speakers))} người nói, {args.k}-fold:')
    for i, f in enumerate(folds):
        print(f'  fold {i+1}: {[str(x) for x in f]}')

    grid = list(itertools.product(N_MFCC_LIST, N_STATES_LIST, N_MIX_LIST))
    rows = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_one)(feats, labels, speakers, folds, d, s, m) for d, s, m in grid)
    df = pd.DataFrame(rows)
    df['n_params_per_hmm'] = [n_params(s, m, d) for d, s, m in zip(df.N_MFCC, df.nStates, df.nMixes)]
    df.to_csv(os.path.join(args.out, 'cv_results.csv'), index=False)

    # Bảng dạng báo cáo: mỗi N_MFCC một bảng, hàng = nMixes, cột = nStates
    lines = []
    for d in N_MFCC_LIST:
        lines.append(f'\n### N_MFCC = {d}\n')
        lines.append('| nMixes \\ nStates | ' + ' | '.join(map(str, N_STATES_LIST)) + ' |')
        lines.append('|---' * (len(N_STATES_LIST) + 1) + '|')
        for m in N_MIX_LIST:
            cells = []
            for s in N_STATES_LIST:
                r = df[(df.N_MFCC == d) & (df.nStates == s) & (df.nMixes == m)].iloc[0]
                cells.append('–' if np.isnan(r.mean_acc) else f'{r.mean_acc:.2f} ± {r.std_acc:.2f}')
            lines.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    with open(os.path.join(args.out, 'cv_table.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))

    best = choose_best(df)
    print(f'\nMô hình tối ưu: N_MFCC={best.N_MFCC}, nStates={best.nStates}, nMixes={best.nMixes} '
          f'(CV acc = {best.mean_acc:.2f}%)')


def choose_best(df):
    """Độ chính xác CV cao nhất; nếu bằng nhau thì chọn mô hình ít tham số hơn."""
    ok = df.dropna(subset=['mean_acc'])
    top = ok[ok.mean_acc >= ok.mean_acc.max() - 1e-9]
    return top.sort_values('n_params_per_hmm').iloc[0]


if __name__ == '__main__':
    main()
