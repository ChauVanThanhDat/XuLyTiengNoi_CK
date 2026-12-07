"""Chạy toàn bộ Bài 3: chọn mô hình (CV) → kiểm thử → trực quan hoá.

python run_all.py
python run_all.py --train "C:\\...\\NguyenAmHuanLuyen-16k" --test "C:\\...\\NguyenAmKiemThu-16k"
python run_all.py --skip-cv      # dùng lại results/cv_results.csv đã có
"""
import argparse
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument('--train', default='data/NguyenAmHuanLuyen-16k')
ap.add_argument('--test', default='data/NguyenAmKiemThu-16k')
ap.add_argument('--skip-cv', action='store_true')
a = ap.parse_args()

steps = []
if not a.skip_cv:
    steps.append(['select_model.py', '--train', a.train])
steps += [['final_test.py', '--train', a.train, '--test', a.test],
          ['visualize.py', '--train', a.train, '--test', a.test]]
for st in steps:
    print('\n=====', ' '.join(st), '=====', flush=True)
    subprocess.run([sys.executable] + st, check=True)
