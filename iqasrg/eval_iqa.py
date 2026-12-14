"""PLCC / SRCC of the IQA branch on a labelled no-reference IQA set.

Two weight sources are supported:

* a training checkpoint produced by ``train.py`` (key ``iqa_discriminator``),
  i.e. the jointly tuned IQA network;
* the KadidIQA pretrain checkpoint (``latest.tar``), i.e. the locked network
  used before joint training.

The label file is a CSV with an image-name column and a MOS column.  KADID-10K
ships ``dmos`` in [0, 5] and the paper rescales it by 20 (sharp = 100), which is
what ``--mos_scale 20`` does; KonIQ-10K labels are already in [0, 100]
(``--mos_scale 1``).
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
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

from models import networks


def load_predictor(weights, feat_out_dim, device):
    net = networks.IQADiscriminator(feat_out_dim=feat_out_dim, weights_path=None,
                                    freeze_encoder=True).to(device)
    ckpt = torch.load(weights, map_location=device)
    if isinstance(ckpt, dict) and 'iqa_discriminator' in ckpt:
        state = ckpt['iqa_discriminator']
        src = 'joint-training checkpoint'
    elif isinstance(ckpt, dict) and 'model' in ckpt and isinstance(ckpt['model'], dict):
        state = ckpt['model'].get('state_dict', ckpt['model'])
        src = 'pretrain checkpoint (latest.tar)'
    else:
        state = ckpt
        src = 'raw state_dict'
    missing, unexpected = net.load_state_dict(state, strict=False)
    print(f'[iqa] loaded {src}: missing={len(missing)} unexpected={len(unexpected)}')
    net.eval()
    return net, src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--images', required=True, help='folder with the distorted images')
    ap.add_argument('--labels', required=True, help='csv: <name column>,<mos column>')
    ap.add_argument('--name_col', default=None)
    ap.add_argument('--mos_col', default=None)
    ap.add_argument('--mos_scale', type=float, default=1.0)
    ap.add_argument('--feat_out_dim', type=int, default=128)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='iqa_correlation.json')
    args = ap.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    net, src = load_predictor(args.weights, args.feat_out_dim, device)

    with open(args.labels, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = list(reader)
    name_col = args.name_col or fields[0]
    mos_col = args.mos_col or fields[-1]
    print(f'[iqa] labels: {len(rows)} rows, name={name_col}, mos={mos_col}')

    preds, gts, skipped = [], [], 0
    for row in tqdm(rows[:args.limit] if args.limit else rows, desc='iqa'):
        path = os.path.join(args.images, row[name_col])
        img = cv2.imread(path)
        if img is None:
            skipped += 1
            continue
        x = img.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        x = torch.from_numpy(np.transpose(x, (2, 0, 1)))[None].to(device)
        with torch.no_grad():
            mos = net.get_mos(x).mean().item()
        preds.append(mos)
        gts.append(float(row[mos_col]) * args.mos_scale)

    plcc = float(pearsonr(preds, gts)[0])
    srcc = float(spearmanr(preds, gts)[0])
    result = {'weights': args.weights, 'weights_source': src, 'labels': args.labels,
              'n': len(preds), 'skipped': skipped,
              'PLCC': round(plcc, 4), 'SRCC': round(srcc, 4),
              'pred_mean': round(float(np.mean(preds)), 3),
              'gt_mean': round(float(np.mean(gts)), 3)}
    print(json.dumps(result, indent=2))
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
