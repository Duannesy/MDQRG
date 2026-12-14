# MDQRG - joint deblurring and image-quality assessment

Reference implementation for *MDQRG: A Multi-Task Learning Approach for Image
Deblurring and Quality Assessment with MOS-driven IQA Report Generation*.

The deblurring generator and the no-reference IQA network are trained together
through **RMOF** (Regression-based Multi-loss Optimization Function): a content
term, an IQA feature-space term, a MOS-consistency term and a high-quality
constraint on the sharp reference are optimised jointly, and the checkpoint is
selected on the validation split.

The code is organised as three modules that follow the three stages of the paper.

| Folder | Stage | Content |
|---|---|---|
| `iqa_pretrain/` | 1 - NR-IQA pretraining | the pretrained checkpoint (`latest.tar`) and a script that inspects it |
| `joint_training/` | 2 - joint deblurring + IQA training | trainer, generator, IQA discriminator, losses, configs, run scripts |
| `iqasrg/` | 3 - IQA score and report generation | full-resolution PSNR/SSIM, PLCC/SRCC, training curves |

## 1. Install

```bash
conda create -n mdqrg python=3.10 -y
conda activate mdqrg
pip install -r joint_training/requirements.txt
```

Tested with `torch 2.8.0+cu128`, `torchvision 0.23.0`, `albumentations 2.0.8`,
`scikit-image 0.26`, on a single NVIDIA GPU (V100 or newer, 8 GB is enough).

## 2. Data and checkpoints

Blurred/sharp pairs with identical file names, placed in the repository root:

```
images/
|-- train/{blur,deblur}/   # 639 pairs
|-- val/{blur,deblur}/     # 274 pairs
`-- test/{blur,deblur}/    #  93 pairs
```

These 1006 pairs are the blur subset of KADID-10K (81 reference images x 25
distortion types x 5 levels, blur only, then filtered and split 6:3:1).

`latest.tar` (the stage-1 checkpoint) also goes in the repository root. Every
config uses the relative paths `./images` and `./latest.tar`, so all commands
below are run from the repository root.

## 3. Quick start

```bash
# stage 1 - check the pretrained IQA network
python iqa_pretrain/inspect_pretrained_iqa.py --weights latest.tar \
    --images images/test/blur --limit 10

# stage 2 - sanity check, then joint training (best checkpoint on validation SSIM)
python joint_training/scripts/preflight.py --config joint_training/config/rmof_ssim.yaml
bash joint_training/scripts/run_one.sh rmof_ssim

# stage 3 - deblurring metrics, curves, IQA correlation
python iqasrg/eval_deblur.py --config joint_training/config/rmof_ssim.yaml \
    --weights runs/rmof_ssim/best.pth --split test --crop none \
    --save_dir runs/rmof_ssim/deblurred --out_csv runs/rmof_ssim/eval_test.csv
python iqasrg/plot_curves.py --runs_dir runs
python iqasrg/eval_iqa.py --weights runs/rmof_ssim/best.pth \
    --images /path/to/koniq/images --labels /path/to/KONIQ.csv \
    --name_col im_loc --mos_col mos --mos_scale 1 --out koniq.json
```

`bash joint_training/scripts/start_queue.sh expA expB` runs several experiments
back to back in the background (`setsid`), surviving an SSH disconnect;
`joint_training/scripts/watchdog.sh` polls a run every five minutes and restarts
it from `last.pth` if the process dies. `bash iqasrg/collect_results.sh` chains
the three stage-3 steps for every finished run.

## 4. Experiments

| config | objective | discriminator | notes |
|---|---|---|---|
| `joint_training/config/rmof_ssim.yaml` | RMOF (content + IQA + MOS) | IQA discriminator | main model, selected on val SSIM |
| `joint_training/config/rmof_psnr.yaml` | same | same | selected on val PSNR (reference run) |
| `joint_training/config/ablation_ours.yaml` | MCGAN / RMOF | IQA discriminator | ablation: ours |
| `joint_training/config/ablation_gan.yaml` | relativistic LS-GAN | patch GAN | ablation: traditional GAN |
| `joint_training/config/ablation_wgan.yaml` | WGAN-GP | patch GAN | ablation: Wasserstein |

Hyper-parameters are identical across configs, so the only varying factor is the
objective:

| item | value |
|---|---|
| generator | FPN + GhostNet + HIN, 9 blocks, 1.52 M parameters |
| crop / batch | 256x256 random crop / 1 |
| epochs | 2000 (one pass over the training split = one epoch) |
| optimizer | Adam, lr 1e-4, linear decay from epoch 50 to 1e-7 |
| warm-up | encoder frozen for 3 epochs, then unfrozen |
| content loss | perceptual (VGG-19 relu3_3) |
| RMOF weights | pixel 1.0, IQA-feature 0.2, MOS-consistency 0.3, MOS-clear 0.3 |
| validation | every 5 epochs on the full val split, no augmentation |

## 5. Reference results

KADID-10K deblurring split, fp32, full-resolution test evaluation. The checkpoint
of each run is the epoch with the best validation SSIM.

| config | selection | test PSNR | test SSIM |
|---|---|---|---|
| `rmof_ssim` | val SSIM, epoch 144 | 31.4639 | 0.79012 |
| `ablation_ours` | val SSIM, epoch 299 | 30.7869 | 0.78712 |
| `ablation_gan` | val SSIM | 31.0846 | 0.78390 |
| `ablation_wgan` | val SSIM | 30.9236 | 0.77529 |

Validation SSIM peaks around epoch 400-500 and then declines (639 training pairs
over 2000 epochs), so only the peak checkpoint is reported; the late-epoch decline
in the curves is overfitting, not a training failure.

The GAN/WGAN baselines have no jointly tuned IQA branch, so their IQA numbers are
obtained by scoring the deblurred test images with the locked pretrained IQA
network (`iqasrg/eval_iqa.py`).

## 6. Outputs

Each run writes to `runs/<exp_name>/`:

| File | Content |
|---|---|
| `metrics.csv` | one row per epoch: lr, seconds, loss terms, train/val PSNR and SSIM, best flag |
| `best.pth` | checkpoint with the best validation metric (generator + IQA network) |
| `last.pth` | latest checkpoint, used to resume |
| `summary.json` | best metric, epoch budget, wall-clock hours |
| `curves_<exp>.png` | G loss, D loss, PSNR, SSIM against epoch |
| `eval_test.csv`, `eval_test_summary.json` | per-image and mean PSNR/SSIM on the test split |

`iqasrg/plot_curves.py` also writes `runs/compare_psnr_ssim.png` with all runs
overlaid.

## 7. Layout

```
iqa_pretrain/
  inspect_pretrained_iqa.py    loads latest.tar, prints parameters and sample MOS
joint_training/
  train.py                     unified trainer (rmof | gan | wgan)
  models/                      generator, IQA discriminator, losses
  dataset.py, aug.py           paired dataset, corruption policies
  schedulers.py                learning-rate schedules
  adversarial_trainer.py       GAN trainer objects
  config/                      one YAML per experiment
  scripts/                     preflight, run_one, queue, start_queue, watchdog
iqasrg/
  eval_deblur.py               PSNR/SSIM on a split, optional deblurred images
  eval_iqa.py                  PLCC/SRCC against MOS
  plot_curves.py               training curves
  collect_results.sh           the three steps above for every run
images/                        blur/sharp pairs (not bundled)
latest.tar                     stage-1 checkpoint (not bundled)
```

## 8. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `FileNotFoundError: images/...` | data is not in the repository root; see section 2 |
| `ModuleNotFoundError: models` | run the scripts through the paths above; the stage-3 scripts add `joint_training/` to `sys.path` themselves |
| `CUDA out of memory` | 2 GB is not enough for the perceptual loss; use a GPU with >= 8 GB |
| validation stays `nan` | `--val_every` is larger than the number of epochs run so far |
| training restarts from epoch 0 | `--resume` was not given; pass `--resume runs/<exp>/last.pth` |
| `KeyError: 'g_name'` | a config was edited without the `model:` block |

## 9. Provenance

`joint_training/models/fpn_ghostnet.py` and the adversarial machinery in
`joint_training/adversarial_trainer.py` derive from Ghost-DeblurGAN. The
regression-based generator loss in `joint_training/models/losses.py` follows
MCGAN. Both are used under their original licences. `RMOFLoss`, the IQA
discriminator and the training/evaluation pipeline are this work.
