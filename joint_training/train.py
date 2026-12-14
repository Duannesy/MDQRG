"""Unified training entry point for the MDQRG revision experiments.

Three generator objectives are supported through ``--mode``:

* ``rmof``  -- the paper's Regression-based Multi-loss Optimization Function.
               The IQA network replaces the GAN discriminator; the generator is
               tuned by content + IQA-feature + MOS terms while the IQA network
               keeps being updated during joint training.
* ``gan``   -- the original Ghost-DeblurGAN / DeblurGAN-v2 objective
               (relativistic LS-GAN, ``ragan-ls``) used before the redesign.
* ``wgan``  -- Wasserstein GAN with gradient penalty (``wgan-gp``).

The best checkpoint is selected on the validation split with
``--select_metric`` (``psnr`` or ``ssim``).  The original code always selected
on PSNR; the SSIM reference experiment only changes this switch, everything
else (data, loss weights, schedule, epochs) is kept identical.

Per-epoch statistics are appended to ``<out>/metrics.csv`` so that the loss /
metric curves can be re-plotted without touching TensorBoard.
"""

import argparse
import csv
import json
import os

# The container is capped at 16 cores while torch sees the 128-core host and
# would spawn 64 intra-op threads.  With batch size 1 and 256x256 inputs that
# oversubscription dominates runtime, so the thread count is pinned here
# (env TORCH_THREADS, 0 = leave the torch defaults untouched).
_THREADS = int(os.environ.get('TORCH_THREADS', '0') or 0)
if _THREADS:
    for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[_v] = str(_THREADS)

import random
import sys
import time
from functools import partial

import numpy as np
import torch
import torch.optim as optim

# Fixed 256x256 inputs: let cuDNN pick the fastest convolution algorithm for
# this shape instead of the heuristic default.  Algorithm choice only, the
# arithmetic is unchanged.
if os.environ.get('CUDNN_BENCHMARK', '1') not in ('0', 'false', 'False'):
    torch.backends.cudnn.benchmark = True

if _THREADS:
    torch.set_num_threads(_THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    print(f'[threads] intra-op={torch.get_num_threads()} interop=1')
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import PairedDataset
from models import networks
from models.losses import RMOFLoss, get_loss, rmof_iqa_loss
from models.models import get_model
from models.networks import get_discriminator, get_generator
from schedulers import LinearDecay, WarmRestart

CV2_THREADS = 0
try:
    import cv2

    cv2.setNumThreads(CV2_THREADS)
except Exception:  # pragma: no cover - opencv is optional for pure metric runs
    cv2 = None

DEVICE = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
CSV_FIELDS = [
    'epoch', 'lr', 'seconds', 'G_loss', 'D_loss', 'G_content', 'G_adv',
    'G_iqa', 'G_mos', 'train_psnr', 'train_ssim', 'val_psnr', 'val_ssim',
    'is_best',
]


def make_adv_trainer(d_name, net_d, criterion_d):
    """Map ``model.d_name`` to its adversarial trainer.

    ``GANFactory.create_model`` in the original code builds the class name with
    ``eval``, which fails for the ``double_gan`` / ``patch_gan`` spellings used
    in the configs; an explicit mapping is safer.
    """
    from adversarial_trainer import DoubleGAN, NoGAN, SingleGAN

    mapping = {'no_gan': NoGAN, 'patch_gan': SingleGAN,
               'multi_scale': DoubleGAN, 'double_gan': DoubleGAN}
    if d_name not in mapping:
        raise SystemExit(f'unknown model.d_name: {d_name}')
    return mapping[d_name](net_d, criterion_d)


def unwrap(net):
    """Return the bare module when ``net`` is wrapped by DataParallel."""
    return net.module if isinstance(net, torch.nn.DataParallel) else net


def set_d_mode(net_d, train):
    """``double_gan`` keeps its discriminators in a dict, single nets do not."""
    if net_d is None:
        return
    mods = net_d.values() if isinstance(net_d, dict) else [net_d]
    for m in mods:
        m.train() if train else m.eval()


def d_state(net_d):
    if isinstance(net_d, dict):
        return {k: v.state_dict() for k, v in net_d.items()}
    return net_d.state_dict()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Trainer:
    def __init__(self, cfg, train_loader, val_loader, args):
        self.cfg = cfg
        self.args = args
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.mode = args.mode or cfg.get('train_mode', 'rmof')
        self.select_metric = args.select_metric or cfg.get('select_metric', 'psnr')
        self.epochs = args.epochs or cfg['num_epochs']
        self.warmup_epochs = cfg.get('warmup_num', 0)
        self.out_dir = os.path.join(args.out_dir, args.exp_name)
        os.makedirs(self.out_dir, exist_ok=True)
        self.csv_path = os.path.join(self.out_dir, 'metrics.csv')
        self.model = get_model(cfg['model'])
        self.best_value = -1.0
        self.start_epoch = 0
        self.history = []
        self._init_log()

    # ------------------------------------------------------------------ utils
    def _init_log(self):
        if self.args.resume:
            if not os.path.exists(self.csv_path):
                raise FileNotFoundError(self.csv_path)
            with open(self.csv_path, newline='') as f:
                self.history = list(csv.DictReader(f))
            print(f'[resume] {len(self.history)} epochs already recorded')
        else:
            with open(self.csv_path, 'w', newline='') as f:
                csv.writer(f).writerow(CSV_FIELDS)

    def _log_epoch(self, row):
        with open(self.csv_path, 'a', newline='') as f:
            csv.writer(f).writerow([row[k] for k in CSV_FIELDS])
            f.flush()

    def _save(self, name, epoch):
        payload = {'epoch': epoch, 'model': self.netG.state_dict(),
                   'args': vars(self.args), 'config': self.cfg}
        if self.mode == 'rmof':
            payload['iqa_discriminator'] = self.iqa_discriminator.state_dict()
        else:
            payload['discriminator'] = d_state(self.netD)
        payload['optimizer_G'] = self.optimizer_G.state_dict()
        payload['scheduler_G'] = self.scheduler_G.state_dict()
        if self.mode == 'rmof':
            payload['scheduler_IQA'] = self.scheduler_IQA.state_dict()
        else:
            payload['scheduler_D'] = self.scheduler_D.state_dict()
        payload['best_value'] = self.best_value
        torch.save(payload, os.path.join(self.out_dir, name))

    # ----------------------------------------------------------------- models
    def _init_models(self):
        cfg_m = self.cfg['model']
        use_cuda = torch.cuda.is_available()
        self.netG = get_generator(cfg_m, cuda=use_cuda).to(DEVICE)
        gen_params = filter(lambda p: p.requires_grad, self.netG.parameters())

        if self.mode == 'rmof':
            iqa_cfg = self.cfg.get('iqa', {}) or {}
            self.iqa_discriminator = networks.IQADiscriminator(
                feat_out_dim=iqa_cfg.get('feat_out_dim', 128),
                weights_path=iqa_cfg.get('weights_path'),
                freeze_encoder=iqa_cfg.get('freeze_encoder', True),
                head=iqa_cfg.get('head', 'linear'),
            ).to(DEVICE)
            self.iqa_discriminator.train()
            self.criterionG, _ = get_loss(cfg_m)
            rmof_cfg = cfg_m.get('rmof', {})
            self.rmof_loss = RMOFLoss(
                iqa_discriminator=self.iqa_discriminator,
                content_loss_fn=self.criterionG,
                pixel_weight=rmof_cfg.get('pixel_weight', 1.0),
                feat_weight=rmof_cfg.get('feat_weight', 0.2),
                mos_consistency_weight=rmof_cfg.get('mos_consistency_weight', 0.3),
                mos_clear_weight=rmof_cfg.get('mos_clear_weight', 0.3),
                blur_improvement_weight=rmof_cfg.get('blur_improvement_weight', 0.0),
            ).to(DEVICE)
            self.optimizer_IQA = self._get_optim(self.iqa_discriminator.get_params())
            self.scheduler_IQA = self._get_scheduler(self.optimizer_IQA)
            self.netD = None
        else:
            # Traditional adversarial objectives reuse the untouched DeblurGAN-v2
            # machinery: a (double) patch discriminator plus content loss.
            self.criterionG, criterion_d = get_loss(cfg_m)
            self.netD = get_discriminator(cfg_m)
            d_name = cfg_m.get('d_name', 'double_gan')
            if cfg_m.get('disc_loss') == 'wgan-gp' and d_name == 'double_gan':
                # gradient penalty is only defined for a single discriminator
                raise SystemExit('wgan-gp needs a single discriminator; '
                                 'set model.d_name: patch_gan in the config')
            self.adv_trainer = make_adv_trainer(d_name, self.netD, criterion_d)
            self.optimizer_D = self._get_optim(self.adv_trainer.get_params())
            self.scheduler_D = self._get_scheduler(self.optimizer_D)

        # ``requires_grad`` is not part of a state_dict: a run resumed after the
        # warm-up would otherwise keep the FPN backbone frozen for the rest of
        # training.  Unfreeze before the optimizer is built so its param groups
        # match the checkpoint that is loaded right afterwards.
        if self.args.resume and self.warmup_epochs:
            ck_head = torch.load(self.args.resume, map_location='cpu')
            if ck_head.get('epoch', -1) + 1 > self.warmup_epochs:
                unwrap(self.netG).unfreeze()
                gen_params = filter(lambda p: p.requires_grad, self.netG.parameters())
                print('[resume] encoder unfrozen (already past warm-up)')

        self.optimizer_G = self._get_optim(gen_params)
        self.scheduler_G = self._get_scheduler(self.optimizer_G)

        print(f'[init] mode={self.mode} select_metric={self.select_metric} '
              f'device={DEVICE} train={len(self.train_loader.dataset)} '
              f'val={len(self.val_loader.dataset)}')
        print(f'[init] trainable generator params: '
              f'{sum(p.numel() for p in self.netG.parameters() if p.requires_grad):,}')

        if self.args.resume:
            self._load_resume(self.args.resume)

    def _load_resume(self, path):
        ckpt = torch.load(path, map_location=DEVICE)
        self.netG.load_state_dict(ckpt['model'])
        if self.mode == 'rmof' and 'iqa_discriminator' in ckpt:
            self.iqa_discriminator.load_state_dict(ckpt['iqa_discriminator'])
        if self.mode != 'rmof' and 'discriminator' in ckpt:
            if isinstance(self.netD, dict):
                for k, v in ckpt['discriminator'].items():
                    self.netD[k].load_state_dict(v)
            else:
                self.netD.load_state_dict(ckpt['discriminator'])
        if 'optimizer_G' in ckpt:
            self.optimizer_G.load_state_dict(ckpt['optimizer_G'])
        self.start_epoch = ckpt.get('epoch', 0) + 1
        if 'best_value' in ckpt:
            self.best_value = ckpt['best_value']
        else:
            # checkpoints written by the older code have no best_value: recover it
            # from the log so that a worse epoch cannot overwrite best.pth
            key = 'val_' + self.select_metric
            vals = []
            for r in self.history:
                try:
                    v = float(r.get(key, 'nan'))
                except (TypeError, ValueError):
                    continue
                if v == v:
                    vals.append(v)
            if vals:
                self.best_value = max(vals)
            print(f'[resume] recovered best {self.select_metric}={self.best_value:.4f} '
                  f'from {len(vals)} logged validations')
        if 'scheduler_G' in ckpt:
            self.scheduler_G.load_state_dict(ckpt['scheduler_G'])
            if self.mode == 'rmof' and 'scheduler_IQA' in ckpt:
                self.scheduler_IQA.load_state_dict(ckpt['scheduler_IQA'])
            if self.mode != 'rmof' and 'scheduler_D' in ckpt:
                self.scheduler_D.load_state_dict(ckpt['scheduler_D'])
        else:
            # old checkpoint: replay the schedule position
            self.scheduler_G.last_epoch = max(0, self.start_epoch - 1)
            for g, lr in zip(self.optimizer_G.param_groups, self.scheduler_G.get_lr()):
                g['lr'] = lr
        print(f'[resume] from {path} at epoch {self.start_epoch}, '
              f'best {self.select_metric}={self.best_value:.4f}')

    def _get_optim(self, params):
        opt = self.cfg['optimizer']
        name = opt['name'].lower()
        if name == 'adam':
            return optim.Adam(params, lr=opt['lr'])
        if name == 'sgd':
            return optim.SGD(params, lr=opt['lr'])
        if name == 'adadelta':
            return optim.Adadelta(params, lr=opt['lr'])
        raise ValueError(f"Optimizer [{name}] not recognized.")

    def _get_scheduler(self, optimizer):
        sch = self.cfg['scheduler']
        if sch['name'] == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', patience=sch['patience'],
                factor=sch['factor'], min_lr=sch['min_lr'])
        if sch['name'] == 'linear':
            return LinearDecay(optimizer, min_lr=sch['min_lr'],
                               num_epochs=self.epochs,
                               start_epoch=sch.get('start_epoch', 0))
        if sch['name'] == 'sgdr':
            return WarmRestart(optimizer)
        raise ValueError(f"Scheduler [{sch['name']}] not recognized.")

    # -------------------------------------------------------------------- run
    def run(self):
        self._init_models()
        t_start = time.time()
        for epoch in range(self.start_epoch, self.epochs):
            if epoch == self.warmup_epochs and self.warmup_epochs:
                unwrap(self.netG).unfreeze()
                self.optimizer_G = self._get_optim(
                    filter(lambda p: p.requires_grad, self.netG.parameters()))
                self.scheduler_G = self._get_scheduler(self.optimizer_G)
                print('[warmup] generator unfrozen, optimizer rebuilt')

            t0 = time.time()
            stats = self._train_epoch(epoch)
            self.scheduler_G.step()
            if self.mode == 'rmof':
                self.scheduler_IQA.step()
            else:
                self.scheduler_D.step()

            val = {'val_psnr': float('nan'), 'val_ssim': float('nan')}
            if (epoch + 1) % self.args.val_every == 0 or epoch == self.epochs - 1:
                val = self._validate(epoch)

            seconds = time.time() - t0
            cur = val['val_' + self.select_metric]
            is_best = np.isfinite(cur) and cur > self.best_value
            if is_best:
                self.best_value = cur
                self._save('best.pth', epoch)

            row = {'epoch': epoch, 'lr': self._current_lr(), 'seconds': f'{seconds:.1f}',
                   'G_loss': f"{stats['G_loss']:.6f}", 'D_loss': f"{stats['D_loss']:.6f}",
                   'G_content': f"{stats['G_content']:.6f}", 'G_adv': f"{stats['G_adv']:.6f}",
                   'G_iqa': f"{stats['G_iqa']:.6f}", 'G_mos': f"{stats['G_mos']:.6f}",
                   'train_psnr': f"{stats['train_psnr']:.4f}",
                   'train_ssim': f"{stats['train_ssim']:.5f}",
                   'val_psnr': f"{val['val_psnr']:.4f}",
                   'val_ssim': f"{val['val_ssim']:.5f}",
                   'is_best': int(bool(is_best))}
            self._log_epoch(row)
            self._save('last.pth', epoch)

            eta = (self.epochs - epoch - 1) * seconds / 3600.0
            print(f"[ep {epoch}] G={stats['G_loss']:.4f} D={stats['D_loss']:.4f} "
                  f"PSNR={stats['train_psnr']:.2f}/{val['val_psnr']:.2f} "
                  f"SSIM={stats['train_ssim']:.4f}/{val['val_ssim']:.4f} "
                  f"best={self.best_value:.4f} {seconds:.0f}s eta={eta:.1f}h", flush=True)
            if self.args.stop_epoch and epoch + 1 >= self.args.stop_epoch:
                print(f'[stop] stop_epoch={self.args.stop_epoch} reached, '
                      f'best {self.select_metric}={self.best_value:.4f}', flush=True)
                break

        total = (time.time() - t_start) / 3600.0
        summary = {'mode': self.mode, 'select_metric': self.select_metric,
                   'best_' + self.select_metric: self.best_value,
                   'epochs': (self.args.stop_epoch or self.epochs),
                   'scheduled_epochs': self.epochs, 'hours': round(total, 2),
                   'out_dir': self.out_dir}
        with open(os.path.join(self.out_dir, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        print('[done]', json.dumps(summary))

    def _current_lr(self):
        return self.optimizer_G.param_groups[0]['lr']

    # ---------------------------------------------------------------- epochs
    def _train_epoch(self, epoch):
        self.netG.train()
        if self.mode == 'rmof':
            self.iqa_discriminator.train()
        else:
            set_d_mode(self.netD, True)

        # Losses are accumulated as GPU tensors: converting every one of them to
        # a Python float every iteration forces 6 device synchronisations per
        # step, which dominated the loop.  The epoch mean is mathematically the
        # same (sum over all iterations divided by the count), only the number of
        # host<->device synchronisations changes.
        keys = ('G_loss', 'D_loss', 'G_content', 'G_adv', 'G_iqa', 'G_mos')
        sums = {k: torch.zeros((), device=DEVICE) for k in keys}
        acc = {k: [] for k in ('train_psnr', 'train_ssim')}
        n_iter = 0
        limit = self.args.max_train_steps or len(self.train_loader)
        tq = tqdm(self.train_loader, total=limit, desc=f'epoch {epoch}')
        for i, data in enumerate(tq):
            if i >= limit:
                break
            inputs, targets = self.model.get_input(data)
            outputs = self.netG(inputs)

            if self.mode == 'rmof':
                self.optimizer_G.zero_grad()
                self.optimizer_IQA.zero_grad()
                total, feat, mos, _ = self.rmof_loss(
                    deblurred=outputs, sharp=targets, blurred=inputs)
                total.backward()
                self.optimizer_G.step()
                # the IQA network is trained inside the same joint step, exactly
                # as in the reference PSNR run shipped with the paper code
                self.optimizer_IQA.step()
                with torch.no_grad():
                    content = self.criterionG(outputs.detach(), targets)
                # diagnostic only: eq.(18) of the paper, the IQA-network loss
                # rmof_iqa_loss returns a Python float (diagnostic only), the
                # accumulator below expects tensors
                d_loss = torch.as_tensor(rmof_iqa_loss(self.iqa_discriminator, outputs, targets),
                                         dtype=torch.float32, device=DEVICE)
                g_loss, g_adv = total, torch.zeros(())
            else:
                # ---- discriminator step
                d_loss = self.adv_trainer.loss_d(outputs.detach(), targets)
                self.optimizer_D.zero_grad()
                d_loss.backward()
                self.optimizer_D.step()
                # ---- generator step
                content = self.criterionG(outputs, targets)
                adv = self.adv_trainer.loss_g(outputs, targets)
                g_adv = self.cfg['model']['adv_lambda'] * adv
                g_loss = content + g_adv
                self.optimizer_G.zero_grad()
                g_loss.backward()
                self.optimizer_G.step()
                feat = mos = torch.zeros(())

            for k, v in zip(keys, (g_loss, d_loss, content, g_adv, feat, mos)):
                sums[k] += v.detach()
            n_iter += 1
            if i % self.args.metric_every == 0:
                psnr, ssim, _ = self.model.get_images_and_metrics(inputs, outputs.detach(), targets)
                acc['train_psnr'].append(psnr)
                acc['train_ssim'].append(ssim)
                if i % self.args.log_every == 0:
                    tq.set_postfix(G=f'{float(g_loss):.4f}', D=f'{float(d_loss):.4f}',
                                   PSNR=f'{psnr:.2f}', SSIM=f'{ssim:.4f}')
        tq.close()
        out = {k: (float(v / n_iter) if n_iter else 0.0) for k, v in sums.items()}
        out['train_psnr'] = float(np.nanmean(acc['train_psnr'])) if acc['train_psnr'] else 0.0
        out['train_ssim'] = float(np.nanmean(acc['train_ssim'])) if acc['train_ssim'] else 0.0
        return out

    @torch.no_grad()
    def _validate(self, epoch):
        self.netG.eval()
        if self.mode == 'rmof':
            self.iqa_discriminator.eval()
        else:
            set_d_mode(self.netD, False)
        psnrs, ssims = [], []
        limit = self.args.max_val_steps or len(self.val_loader)
        for i, data in enumerate(tqdm(self.val_loader, desc='val', leave=False)):
            if i >= limit:
                break
            inputs, targets = self.model.get_input(data)
            outputs = self.netG(inputs)
            psnr, ssim, _ = self.model.get_images_and_metrics(inputs, outputs, targets)
            psnrs.append(psnr)
            ssims.append(ssim)
        self.netG.train()
        return {'val_psnr': float(np.nanmean(psnrs)), 'val_ssim': float(np.nanmean(ssims))}


def build_loaders(cfg, batch_size, num_workers):
    loader = partial(DataLoader, batch_size=batch_size, num_workers=num_workers,
                     shuffle=True, drop_last=True)
    splits = map(cfg.get, ('train', 'val'))
    ds = map(partial(PairedDataset.from_config, g_name=cfg['model']['g_name']), splits)
    return list(map(loader, ds))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config',
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         'config', 'rmof_ssim.yaml'))
    ap.add_argument('--mode', choices=('rmof', 'gan', 'wgan'), default=None,
                    help='override train_mode of the config file')
    ap.add_argument('--select_metric', choices=('psnr', 'ssim'), default=None,
                    help='validation metric used to pick the best checkpoint')
    ap.add_argument('--epochs', type=int, default=None, help='override config num_epochs')
    ap.add_argument('--exp_name', default=None)
    ap.add_argument('--out_dir', default='runs')
    ap.add_argument('--val_every', type=int, default=5)
    ap.add_argument('--log_every', type=int, default=50,
                    help='refresh the progress bar postfix every N iterations')
    ap.add_argument('--metric_every', type=int, default=1,
                    help='compute the per-batch PSNR/SSIM every N iterations '
                         '(logging cadence only; validation is unaffected)')
    ap.add_argument('--max_train_steps', type=int, default=0, help='0 = full epoch')
    ap.add_argument('--max_val_steps', type=int, default=0, help='0 = full split')
    ap.add_argument('--resume', default=None, help='checkpoint to continue from')
    ap.add_argument('--stop_epoch', type=int, default=0,
                    help='stop after N epochs (the lr schedule still follows '
                         '--epochs, so the trajectory matches the full run)')
    ap.add_argument('--seed', type=int, default=2024)
    ap.add_argument('--num_workers', type=int, default=0)
    args = ap.parse_args(argv)

    with open(args.config) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    args.exp_name = args.exp_name or os.path.splitext(os.path.basename(args.config))[0]
    set_seed(args.seed)
    batch_size = cfg.get('batch_size', 1)
    train_loader, val_loader = build_loaders(cfg, batch_size, args.num_workers)
    trainer = Trainer(cfg, train_loader, val_loader, args)
    trainer.run()


if __name__ == '__main__':
    main(sys.argv[1:])
