# Stage 2 - joint training (RMOF)

The deblurring generator and the IQA network are optimised together. Four terms
are combined: content (perceptual), IQA feature-space distance, MOS consistency
between the deblurred and the sharp image, and a high-quality constraint on the
sharp image. The checkpoint is selected on the validation split.

```bash
# from the repository root
python joint_training/scripts/preflight.py --config joint_training/config/rmof_ssim.yaml
bash joint_training/scripts/run_one.sh rmof_ssim
```

`train.py` selects the objective from the config (`train_mode: rmof | gan | wgan`)
and accepts `--mode` / `--select_metric` overrides. Useful flags: `--epochs`,
`--resume runs/<exp>/last.pth`, `--stop_epoch`, `--max_train_steps` (smoke tests).

| config | objective |
|---|---|
| `config/rmof_ssim.yaml` | RMOF, best checkpoint on validation SSIM (main model) |
| `config/rmof_psnr.yaml` | RMOF, best checkpoint on validation PSNR (reference) |
| `config/ablation_ours.yaml` | MCGAN / RMOF ablation |
| `config/ablation_gan.yaml` | relativistic LS-GAN ablation |
| `config/ablation_wgan.yaml` | WGAN-GP ablation |

Scripts (all take the experiment name, not a path):

| script | what it does |
|---|---|
| `scripts/preflight.py` | checks data, dependencies, device and memory before a run |
| `scripts/run_one.sh` | runs one experiment, resuming from `last.pth` when partial |
| `scripts/queue.sh` | runs several experiments back to back, logging each |
| `scripts/start_queue.sh` | starts `queue.sh` under `setsid` so it survives SSH |
| `scripts/watchdog.sh` | every 5 minutes, restarts a dead run from `last.pth` |

Outputs go to `runs/<exp>/` at the repository root.
