# Stage 3 - IQA score and report generation

This package holds the evaluation half of the paper: deblurring metrics, IQA
correlation and the training curves that feed the tables and figures. The
report-generation network itself is part of the main repository and is not
included here.

```bash
# full-resolution PSNR/SSIM on a split, optionally dumping the deblurred images
python iqasrg/eval_deblur.py --config joint_training/config/rmof_ssim.yaml \
    --weights runs/rmof_ssim/best.pth --split test --crop none \
    --save_dir runs/rmof_ssim/deblurred --out_csv runs/rmof_ssim/eval_test.csv

# PLCC / SRCC against human MOS
python iqasrg/eval_iqa.py --weights runs/rmof_ssim/best.pth \
    --images /path/to/koniq/images --labels /path/to/KONIQ.csv \
    --name_col im_loc --mos_col mos --mos_scale 1 --out koniq.json

# training curves (one four-panel figure per run plus a comparison figure)
python iqasrg/plot_curves.py --runs_dir runs

# all of the above for every finished run
bash iqasrg/collect_results.sh
```

`--crop none` is the protocol used in the paper tables (whole image, padded to a
multiple of 32 internally); `--crop center --crop_size 256` reproduces the
crop-based numbers logged during training. KADID-10K labels are `dmos` in
[0, 5], so use `--mos_scale 20`; KonIQ-10K labels are already in [0, 100].

The scoring scripts add `joint_training/` to `sys.path`, so they can be run from
the repository root without installing the training package.
