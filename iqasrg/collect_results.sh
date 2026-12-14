#!/usr/bin/env bash
# Turn finished runs into the numbers and figures needed by the paper.
# Usage: bash iqasrg/collect_results.sh [run1 run2 ...]
set -e
cd "$(dirname "$0")/.."

RUNS=${@:-rmof_ssim ablation_ours ablation_gan ablation_wgan}

echo "== deblurring metrics on the test split (full image)"
for r in $RUNS; do
  [ -f "runs/$r/best.pth" ] || { echo "[skip] runs/$r/best.pth missing"; continue; }
  python iqasrg/eval_deblur.py --config "joint_training/config/$r.yaml" --weights "runs/$r/best.pth" \
    --split test --crop none --save_dir "runs/$r/deblurred" --out_csv "runs/$r/eval_test.csv"
done

echo "== curves"
python iqasrg/plot_curves.py --runs_dir runs

echo "== summary table"
python - <<'PY'
import csv, json, os
rows = []
for r in sorted(os.listdir('runs')):
    s = os.path.join('runs', r, 'eval_test_summary.json')
    if os.path.isfile(s):
        d = json.load(open(s))
        rows.append({'run': r, 'PSNR': d['psnr'], 'SSIM': d['ssim'], 'n': d['n']})
if rows:
    w = max(len(x['run']) for x in rows) + 2
    print(f"{'run':<{w}}{'PSNR':>8}{'SSIM':>9}{'n':>6}")
    for x in rows:
        print(f"{x['run']:<{w}}{x['PSNR']:>8.3f}{x['SSIM']:>9.4f}{x['n']:>6}")
    with open('runs/deblur_summary.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['run', 'PSNR', 'SSIM', 'n'])
        wr.writeheader(); wr.writerows(rows)
else:
    print('no eval summaries yet')
PY
