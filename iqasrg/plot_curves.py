"""Plot the training curves required by the revision.

For every run directory that contains ``metrics.csv`` this script writes

* ``<run>/curves_<run>.png``   -- 1x4 panel: G loss, D loss, PSNR, SSIM vs epoch
* ``runs/compare_psnr_ssim.png`` -- overlay of all runs (PSNR and SSIM)

Rows whose validation block was skipped (``val_every > 1``) are ignored for the
metric panels; the loss panels use every epoch.
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    out = {k: [] for k in ('epoch', 'G_loss', 'D_loss', 'train_psnr', 'train_ssim',
                           'val_psnr', 'val_ssim')}
    for r in rows:
        out['epoch'].append(int(float(r['epoch'])))
        for k in ('G_loss', 'D_loss', 'train_psnr', 'train_ssim', 'val_psnr', 'val_ssim'):
            try:
                v = float(r[k])
            except (KeyError, ValueError):
                v = float('nan')
            out[k].append(v)
    return out


def smooth(y, w=15):
    if w <= 1:
        return y
    out = []
    for i in range(len(y)):
        seg = [v for v in y[max(0, i - w):i + w + 1] if v == v]
        out.append(sum(seg) / len(seg) if seg else float('nan'))
    return out


def valid(x, y):
    xs = [a for a, b in zip(x, y) if b == b]
    ys = [b for b in y if b == b]
    return xs, ys


def plot_run(run_dir, name):
    data = load(os.path.join(run_dir, 'metrics.csv'))
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.6))
    panels = [('G_loss', 'Generator loss', True), ('D_loss', 'Discriminator / IQA-net loss', True),
              ('val_psnr', 'Validation PSNR (dB)', False), ('val_ssim', 'Validation SSIM', False)]
    for ax, (key, title, do_smooth) in zip(axes, panels):
        x, y = valid(data['epoch'], data[key])
        if not y:
            ax.set_visible(False)
            continue
        ax.plot(x, y, lw=0.7, alpha=0.35, label='raw')
        if do_smooth:
            ax.plot(x, smooth(y), lw=1.6, label='smoothed')
        ax.set_title(f'{name}: {title}', fontsize=10)
        ax.set_xlabel('epoch')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(run_dir, f'curves_{name}.png')
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print('wrote', out)
    return data


def plot_compare(all_data, out_path):
    if not all_data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ('val_psnr', 'val_ssim'), ('Validation PSNR', 'Validation SSIM')):
        for name, data in all_data.items():
            x, y = valid(data['epoch'], data[key])
            if y:
                ax.plot(x, y, lw=1.4, label=name)
        ax.set_title(title)
        ax.set_xlabel('epoch')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print('wrote', out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs_dir', default='runs')
    ap.add_argument('--only', nargs='*', default=None, help='subset of run names')
    args = ap.parse_args()

    names = args.only or sorted(d for d in os.listdir(args.runs_dir)
                                if os.path.isfile(os.path.join(args.runs_dir, d, 'metrics.csv')))
    all_data = {}
    for name in names:
        run_dir = os.path.join(args.runs_dir, name)
        if not os.path.isfile(os.path.join(run_dir, 'metrics.csv')):
            print('[skip] no metrics.csv in', run_dir)
            continue
        all_data[name] = plot_run(run_dir, name)
    plot_compare(all_data, os.path.join(args.runs_dir, 'compare_psnr_ssim.png'))


if __name__ == '__main__':
    main()
