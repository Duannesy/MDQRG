"""Pre-flight check: everything that must hold before a long run starts.

Run this right after the GPU instance boots:

    python joint_training/scripts/preflight.py --config joint_training/config/rmof_ssim.yaml

Exit code 0 means the training command can be launched immediately.
"""

import argparse
import glob
import os
import sys

import yaml

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # joint_training
REPO = os.path.dirname(PKG)                                          # repository root
if PKG not in sys.path:
    sys.path.insert(0, PKG)

OK, BAD, WARN = 'PASS', 'FAIL', 'WARN'
results = []


def check(name, fn):
    try:
        status, detail = fn()
    except Exception as e:  # noqa: BLE001
        status, detail = BAD, f'{type(e).__name__}: {e}'
    results.append((status, name, detail))
    print(f'[{status}] {name}: {detail}', flush=True)
    return status == OK


def check_gpu():
    import torch
    if not torch.cuda.is_available():
        return BAD, 'torch.cuda.is_available() == False (instance is CPU-only / no card)'
    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    return OK, f'{name}, {total:.1f} GiB'


def check_ram():
    total = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30
    with open('/sys/fs/cgroup/memory.max') as f:
        limit = f.read().strip()
    limit_gb = float(limit) / 2**30 if limit.isdigit() else None
    if limit_gb is not None and limit_gb < 6:
        return BAD, f'cgroup limit {limit_gb:.1f} GiB is too small for perceptual loss + preload'
    return OK, f'host {total:.0f} GiB, cgroup {limit_gb if limit_gb is None else round(limit_gb,1)} GiB'


def check_imports():
    import importlib
    missing = []
    for m in ('torch', 'torchvision', 'timm', 'cv2', 'albumentations', 'skimage',
              'scipy', 'tqdm', 'yaml', 'matplotlib'):
        try:
            importlib.import_module(m)
        except Exception:  # noqa: BLE001
            missing.append(m)
    return (OK, 'all present') if not missing else (BAD, 'missing: ' + ', '.join(missing))


def check_data(cfg):
    out = []
    for split in ('train', 'val', 'test'):
        a = glob.glob(cfg[split]['files_a'])
        b = glob.glob(cfg[split]['files_b'])
        out.append(f'{split} {len(a)}/{len(b)}')
        if not a or len(a) != len(b):
            return BAD, '; '.join(out) + '  (pairs mismatch or empty)'
    return OK, '; '.join(out)


def check_vgg():
    pats = os.path.expanduser('~/.cache/torch/hub/checkpoints/vgg19-*.pth')
    files = [f for f in glob.glob(pats) if not f.endswith('.partial')]
    if not files:
        return WARN, 'vgg19 not cached, will download on first use'
    return OK, f'{os.path.basename(files[0])} {os.path.getsize(files[0])/2**20:.0f} MiB'


def check_iqa_weights(cfg):
    path = (cfg.get('iqa') or {}).get('weights_path')
    if cfg.get('train_mode') != 'rmof':
        return OK, 'not needed for adversarial baselines'
    if not path or not os.path.isfile(path):
        return BAD, f'{path} missing'
    import torch
    ck = torch.load(path, map_location='cpu')
    sd = ck['model']['state_dict'] if isinstance(ck, dict) and 'model' in ck else ck
    head_mlp = any(k.startswith('head.0') for k in sd)
    planned = (cfg.get('iqa') or {}).get('head', 'linear')
    detail = (f'{path} ({os.path.getsize(path)/2**20:.0f} MiB, {len(sd)} tensors, '
              f"head={'mlp' if head_mlp else 'linear'}, config head={planned})")
    if head_mlp and planned == 'linear':
        return WARN, detail + ' -> pretrained head will be dropped, set iqa.head: mlp to use it'
    return OK, detail


def check_models(cfg):
    import torch
    from models.networks import get_discriminator, get_generator
    g = get_generator(cfg['model'], cuda=False)
    n = sum(p.numel() for p in g.parameters())
    detail = f'generator {n/1e6:.2f} M params'
    if cfg.get('train_mode') != 'rmof':
        d = get_discriminator(cfg['model'])
        detail += f', discriminator {("dict[str]" if isinstance(d, dict) else "single")}'
    return OK, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config',
                    default=os.path.join(PKG, 'config', 'rmof_ssim.yaml'))
    ap.add_argument('--skip_gpu', action='store_true')
    args = ap.parse_args()

    # the configs use paths relative to the repository root (./images, ./latest.tar)
    cfg_path = os.path.abspath(args.config)
    os.chdir(REPO)
    with open(cfg_path) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    print(f'== preflight for {cfg_path} (train_mode={cfg.get("train_mode")}) ==')

    if not args.skip_gpu:
        check('GPU', check_gpu)
    check('RAM', check_ram)
    check('imports', check_imports)
    check('dataset', lambda: check_data(cfg))
    check('vgg19 weights', check_vgg)
    check('IQA pretrain', lambda: check_iqa_weights(cfg))
    check('models', lambda: check_models(cfg))

    bad = [r for r in results if r[0] == BAD]
    warn = [r for r in results if r[0] == WARN]
    print(f'== {len(results)-len(bad)-len(warn)} pass, {len(warn)} warn, {len(bad)} fail ==')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
