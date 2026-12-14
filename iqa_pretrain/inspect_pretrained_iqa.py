"""Inspect the NR-IQA pretrain checkpoint (stage 1) and score a few images.

The pretrained network is shipped as ``latest.tar`` rather than retrained here:
this script only verifies that the checkpoint matches the architecture used by the
joint training stage and, optionally, prints the MOS it predicts for a folder of
images.

    python iqa_pretrain/inspect_pretrained_iqa.py --weights latest.tar
    python iqa_pretrain/inspect_pretrained_iqa.py --weights latest.tar \
        --images images/test/blur --limit 10
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, 'joint_training'))

from models.networks import IQADiscriminator  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default=os.path.join(_REPO, 'latest.tar'))
    ap.add_argument('--head', default='mlp', choices=('mlp', 'linear'),
                    help='latest.tar stores a two-layer MLP head')
    ap.add_argument('--feat_out_dim', type=int, default=128)
    ap.add_argument('--images', default=None, help='folder to score (optional)')
    ap.add_argument('--limit', type=int, default=5)
    ap.add_argument('--device', default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    if not os.path.isfile(args.weights):
        raise SystemExit(f'checkpoint not found: {args.weights}')

    net = IQADiscriminator(args.feat_out_dim, weights_path=args.weights,
                           freeze_encoder=True, head=args.head).to(device).eval()
    n_params = sum(p.numel() for p in net.parameters())
    print(f'checkpoint : {args.weights}')
    print(f'head       : {args.head}')
    print(f'parameters : {n_params / 1e6:.3f} M')
    print(f'device     : {device}')

    if not args.images:
        return
    files = sorted(glob.glob(os.path.join(args.images, '*.png')))[:args.limit]
    if not files:
        raise SystemExit(f'no PNG files under {args.images}')
    scores = []
    for f in files:
        img = cv2.imread(f)[:, :, ::-1].astype(np.float32) / 255.0
        x = torch.from_numpy((img - 0.5) / 0.5).permute(2, 0, 1)[None].to(device)
        with torch.no_grad():
            scores.append(float(net.get_mos(x).mean()))
    scores = np.array(scores)
    print(f'scored     : {len(scores)} images from {args.images}')
    print(f'MOS        : mean {scores.mean():.2f}  std {scores.std():.2f}  '
          f'min {scores.min():.2f}  max {scores.max():.2f}')


if __name__ == '__main__':
    main()
