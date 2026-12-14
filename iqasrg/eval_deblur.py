"""Evaluate a deblurring checkpoint on a full split (no crop, no augmentation).

By default the whole image is used: the image is padded to a multiple of 32,
fed through the generator and cropped back before PSNR/SSIM are computed.  This
is the protocol used in the paper tables; ``--crop center`` reproduces the
crop-based numbers reported by the training loop instead.

``--save_dir`` also writes the deblurred PNGs, which are the input of the IQA
score evaluation (PLCC / SRCC) handed to the IQA part of the revision.
"""

import argparse
import csv
import json
import os
import sys

# The shared model/dataset code lives in the training package; put it on the
# path so this script can be run from anywhere.
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, 'joint_training'))

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity as sk_ssim
from tqdm import tqdm

from models.networks import get_generator
from util.metrics import PSNR


def read_pair(cfg, split):
    from glob import glob
    a = sorted(glob(cfg[split]['files_a']))
    b = sorted(glob(cfg[split]['files_b']))
    if len(a) != len(b):
        raise SystemExit(f'{split}: {len(a)} blurred vs {len(b)} sharp images')
    return a, b


def to_tensor(img, crop_size=None, crop='center'):
    if crop_size:
        h, w = img.shape[:2]
        if crop == 'center':
            top = max(0, (h - crop_size) // 2)
            left = max(0, (w - crop_size) // 2)
            img = img[top:top + crop_size, left:left + crop_size]
    x = img.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return torch.from_numpy(np.transpose(x, (2, 0, 1)))[None]


def to_image(tensor):
    x = tensor[0].detach().cpu().float().numpy()
    x = np.transpose(x, (1, 2, 0))
    x = (x + 1.0) / 2.0 * 255.0
    return np.clip(x, 0, 255).astype(np.uint8)


def pad_to_multiple(img, m=32):
    h, w = img.shape[:2]
    ph = (m - h % m) % m
    pw = (m - w % m) % m
    if ph == 0 and pw == 0:
        return img, (h, w)
    pad = ((0, ph), (0, pw), (0, 0))
    return np.pad(img, pad, mode='reflect'), (h, w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config',
                    default=os.path.join(_REPO, 'joint_training', 'config',
                                         'rmof_ssim.yaml'))
    ap.add_argument('--weights', required=True)
    ap.add_argument('--split', default='test', choices=('train', 'val', 'test'))
    ap.add_argument('--crop', default='none', choices=('none', 'center'))
    ap.add_argument('--crop_size', type=int, default=256)
    ap.add_argument('--save_dir', default=None)
    ap.add_argument('--out_csv', default=None)
    ap.add_argument('--device', default=None)
    args = ap.parse_args()

    import yaml
    with open(args.config) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    device = torch.device(args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    net = get_generator(cfg['model'], cuda=False).to(device).eval()

    ckpt = torch.load(args.weights, map_location=device)
    state = ckpt.get('model', ckpt)
    state = {k.replace('module.', '', 1): v for k, v in state.items()}
    net.load_state_dict(state)
    print(f'[eval] loaded {args.weights} (epoch={ckpt.get("epoch", "?")}) on {device}')

    files_a, files_b = read_pair(cfg, args.split)
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    rows, psnrs, ssims = [], [], []
    for fa, fb in tqdm(list(zip(files_a, files_b)), desc=args.split):
        blur = cv2.imread(fa)
        sharp = cv2.imread(fb)
        if blur is None or sharp is None:
            print(f'[skip] cannot read {fa} / {fb}')
            continue
        assert blur.shape == sharp.shape, (fa, fb)

        if args.crop == 'center':
            crop_size = args.crop_size
            h, w = blur.shape[:2]
            top, left = max(0, (h - crop_size) // 2), max(0, (w - crop_size) // 2)
            blur_in = blur[top:top + crop_size, left:left + crop_size]
            sharp_eval = sharp[top:top + crop_size, left:left + crop_size]
        else:
            blur_in, sharp_eval = blur, sharp

        padded, (h, w) = pad_to_multiple(blur_in, 32)
        with torch.no_grad():
            out = net(to_tensor(padded).to(device))
        pred = to_image(out)[:h, :w]

        psnr = PSNR(pred, sharp_eval)
        m = min(sharp_eval.shape[0], sharp_eval.shape[1])
        win = min(11, m if m % 2 == 1 else m - 1)
        ssim = sk_ssim(sharp_eval, pred, channel_axis=2, data_range=255, win_size=win)
        psnrs.append(psnr)
        ssims.append(ssim)
        name = os.path.basename(fa)
        rows.append({'file': name, 'psnr': f'{psnr:.4f}', 'ssim': f'{ssim:.5f}'})
        if args.save_dir:
            cv2.imwrite(os.path.join(args.save_dir, name), pred)

    summary = {'split': args.split, 'crop': args.crop, 'n': len(psnrs),
               'psnr': round(float(np.mean(psnrs)), 4),
               'ssim': round(float(np.mean(ssims)), 5), 'weights': args.weights}
    print(json.dumps(summary, indent=2))

    out_csv = args.out_csv or os.path.join(os.path.dirname(args.weights) or '.', 'eval.csv')
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['file', 'psnr', 'ssim'])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.splitext(out_csv)[0] + '_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'[eval] per-image metrics -> {out_csv}')


if __name__ == '__main__':
    main()
