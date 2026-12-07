"""Bước 3: mô hình GMM-HMM trái→phải (covariance đường chéo) cho mỗi nguyên âm."""
import warnings
import numpy as np
from hmmlearn import hmm

warnings.filterwarnings('ignore')
VOWELS = ['a', 'e', 'i', 'o', 'u']


def init_left_right(n_states):
    """π = [1,0,..]; a_ii = a_i,i+1 = 0.5; trạng thái cuối a_NN = 1 (mô hình Bakis không nhảy cóc)."""
    startprob = np.zeros(n_states)
    startprob[0] = 1.0
    transmat = np.zeros((n_states, n_states))
    for i in range(n_states - 1):
        transmat[i, i] = transmat[i, i + 1] = 0.5
    transmat[-1, -1] = 1.0
    return startprob, transmat


def train_hmm(Xs, n_states, n_mix, n_iter=100, tol=1e-3, seed=0, track=False):
    """Huấn luyện 1 HMM từ nhiều chuỗi quan sát Xs (list các mảng T_i x D) bằng Baum-Welch.

    Khởi tạo tham số B bằng cách chia đều mỗi chuỗi thành n_states đoạn (uniform segmentation,
    Rabiner 1989): đoạn thứ s cho mean/variance ban đầu của trạng thái s. Cách này giữ đúng thứ tự
    trạng thái trái→phải (khởi tạo k-means mặc định của hmmlearn làm xáo trộn thứ tự).
    Các phần tử 0 trong ma trận chuyển giữ nguyên bằng 0 suốt quá trình EM.
    Lịch sử log-likelihood qua các vòng lặp nằm trong model.monitor_.history.

    track=True: chạy EM từng vòng một (kết quả giống hệt chạy liền) và lưu vào model.trace_
    các tham số sau mỗi vòng: 'loglik', 'means' (tâm trạng thái theo trọng số mixture), 'transmat'.
    Dùng để vẽ quá trình hội tụ.
    """
    rng = np.random.default_rng(seed)
    D = Xs[0].shape[1]
    m = hmm.GMMHMM(n_components=n_states, n_mix=n_mix, covariance_type='diag',
                   n_iter=n_iter, tol=tol, min_covar=1e-3,
                   init_params='', params='tmcw', random_state=seed)
    m.startprob_, m.transmat_ = init_left_right(n_states)

    seg = [np.vstack([np.array_split(x, n_states)[s] for x in Xs]) for s in range(n_states)]
    m.means_ = np.stack([seg[s].mean(0) + 0.1 * seg[s].std(0) * rng.standard_normal((n_mix, D))
                         for s in range(n_states)])
    m.covars_ = np.stack([np.tile(seg[s].var(0) + 1e-3, (n_mix, 1)) for s in range(n_states)])
    m.weights_ = np.full((n_states, n_mix), 1.0 / n_mix)

    X, lengths = np.vstack(Xs), [len(x) for x in Xs]
    if not track:
        m.fit(X, lengths=lengths)
        return m

    state_means = lambda: (m.weights_[:, :, None] * m.means_).sum(1).copy()
    trace = {'loglik': [], 'means': [state_means()], 'transmat': [m.transmat_.copy()]}
    m.n_iter = 1
    for _ in range(n_iter):
        m.fit(X, lengths=lengths)
        trace['loglik'].append(m.monitor_.history[-1])
        trace['means'].append(state_means())
        trace['transmat'].append(m.transmat_.copy())
        if len(trace['loglik']) > 1 and trace['loglik'][-1] - trace['loglik'][-2] < tol:
            break
    m.n_iter = n_iter
    m.monitor_.history.clear()
    m.monitor_.history.extend(trace['loglik'])
    m.trace_ = trace
    return m


def uniform_segments(n_frames, n_states):
    """Ranh giới khởi tạo chia đều (giống np.array_split) — để minh hoạ bước khởi tạo."""
    return np.concatenate([np.full(len(c), s) for s, c in enumerate(np.array_split(np.arange(n_frames), n_states))])


def train_all(X_list, labels, n_states, n_mix, **kw):
    """Huấn luyện 5 HMM, mỗi HMM dùng các chuỗi của một nguyên âm."""
    models = {}
    for v in VOWELS:
        Xs = [x for x, l in zip(X_list, labels) if l == v]
        models[v] = train_hmm(Xs, n_states, n_mix, **kw)
    return models


def predict(models, X):
    """Bài toán đánh giá: nhãn = argmax_v log P(O | λ_v). Trả về (nhãn, dict điểm)."""
    scores = {v: models[v].score(X) for v in VOWELS}
    return max(scores, key=scores.get), scores


def n_params(n_states, n_mix, dim):
    """Số tham số tự do của 1 HMM trái→phải (để so độ phức tạp)."""
    return n_states * n_mix * (2 * dim) + n_states * (n_mix - 1) + (n_states - 1)
