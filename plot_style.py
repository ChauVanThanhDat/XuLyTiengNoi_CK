"""Màu sắc & kiểu đồ thị dùng chung (bảng màu đã kiểm tra an toàn cho người mù màu)."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Màu cố định cho 5 nguyên âm — /a/ /e/ /i/ /o/ /u/
VOWEL_COLORS = {'a': '#257de0', 'e': '#f47230', 'i': '#00b894', 'o': '#f2a600', 'u': '#ee7fac'}
VOWEL_MARKERS = {'a': 'o', 'e': 's', 'i': '^', 'o': 'D', 'u': 'v'}
# Màu cho các trạng thái HMM (tối đa 5 trạng thái)
STATE_COLORS = ['#257de0', '#f47230', '#00b894', '#6a4ce2', '#ec4647']
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
CRITICAL = '#dc3c3d'
SEQ_BLUE = LinearSegmentedColormap.from_list(
    'seq_blue', ['#f4f9ff', '#cce3fd', '#84b9f3', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])


def apply_style():
    plt.rcParams.update({
        'font.size': 10, 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': TEXT,
        'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.titlecolor': TEXT,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
        'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'lines.linewidth': 2,
    })
