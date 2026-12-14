import torch
import torch.nn as nn
import functools
import numpy as np

#############################################
from .fpn_ghostnet import FPNGhostNet, HINet
#############################################

# IQA-related imports
from torchvision.models import resnet18, ResNet18_Weights

###############################################################################
# Functions
###############################################################################
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def get_norm_layer(norm_type='instance', affine=False):
    if norm_type == 'batch':
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True)
    elif norm_type == 'instance':
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=affine, track_running_stats=True)
    elif norm_type == 'hin':
        norm_layer = HINet
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
    return norm_layer


##############################################################################
# Classes
##############################################################################


# Defines the generator that consists of Resnet blocks between a few
# downsampling/upsampling operations.
# Code and idea originally from Justin Johnson's architecture.
# https://github.com/jcjohnson/fast-neural-style/
# Define a resnet block
class DiscriminatorTail(nn.Module):
    def __init__(self, nf_mult, n_layers, ndf=64, norm_layer=nn.BatchNorm2d, use_parallel=True):
        super(DiscriminatorTail, self).__init__()
        self.use_parallel = use_parallel
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        kw = 4
        padw = int(np.ceil((kw - 1) / 2))

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence = [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult,
                      kernel_size=kw, stride=1, padding=padw, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True)
        ]

        sequence += [nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]

        self.model = nn.Sequential(*sequence)

    def forward(self, input):
        return self.model(input)


# Defines the PatchGAN discriminator with the specified arguments.
class NLayerDiscriminator(nn.Module):
    def __init__(self, input_nc=3, ndf=64, n_layers=3, norm_layer=nn.BatchNorm2d, use_sigmoid=False, use_parallel=True):
        super(NLayerDiscriminator, self).__init__()
        self.use_parallel = use_parallel
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        kw = 4
        padw = int(np.ceil((kw - 1) / 2))
        sequence = [
            nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw),
            nn.LeakyReLU(0.2, True)
        ]

        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult,
                          kernel_size=kw, stride=2, padding=padw, bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult,
                      kernel_size=kw, stride=1, padding=padw, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True)
        ]

        sequence += [nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]

        if use_sigmoid:
            sequence += [nn.Sigmoid()]

        self.model = nn.Sequential(*sequence)

    def forward(self, input):
        return self.model(input)


def get_fullD(model_config):
    model_d = NLayerDiscriminator(n_layers=5,
                                  norm_layer=get_norm_layer(norm_type=model_config['norm_layer']),
                                  use_sigmoid=False)
    return model_d


# IQA-related classes

class Resnet18FeatureExtractor(nn.Module):
    def __init__(self):
        super(Resnet18FeatureExtractor, self).__init__()
        # pretrained weights
        self.base_model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        modules = list(self.base_model.children())[:-1]  # drop the final fully-connected layer
        self.resnet18 = nn.Sequential(*modules)
        # freeze the feature extractor
        for param in self.resnet18.parameters():
            param.requires_grad = False

    def forward(self, x):
        # resize to 224x224 and normalise
        if x.size(-1) != 224 or x.size(-2) != 224:
            x = nn.functional.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)

        # ImageNet normalisation
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(x.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(x.device)
        x = (x - mean) / std

        return self.resnet18(x).squeeze(-1).squeeze(-1)


class LLModel(nn.Module):
    def __init__(self, encoder='resnet18', head='linear', feat_out_dim=128):
        super(LLModel, self).__init__()
        network = {'resnet18': 512, 'resnet50': 2048, 'swin': 768}
        if encoder == 'resnet18':
            self.encoder = Resnet18FeatureExtractor()
        else:
            # default backbone
            self.encoder = Resnet18FeatureExtractor()

        if head == 'linear':
            self.head = nn.Linear(network[encoder], feat_out_dim)
            # initialise weights
            nn.init.xavier_uniform_(self.head.weight)
            nn.init.constant_(self.head.bias, 0)
        elif head == 'mlp':
            self.head = nn.Sequential(
                nn.Linear(network[encoder], network[encoder]),
                nn.ReLU(inplace=True),
                nn.Linear(network[encoder], feat_out_dim)
            )
        else:
            # linear head by default
            self.head = nn.Linear(network[encoder], feat_out_dim)
            nn.init.xavier_uniform_(self.head.weight)
            nn.init.constant_(self.head.bias, 0)

    def forward(self, x):
        feat = self.encoder(x)
        feat = self.head(feat)
        return feat


# MOS head: maps features to a 0-100 score
class MOSPredictor(nn.Module):
    def __init__(self, input_dim=128):
        super(MOSPredictor, self).__init__()
        # follows compute_statistical_deviation.py and zeroshot_ll_model.py
        # same structure and parameters as NIQE
        self.mu_r = None
        self.sigma_r = None
        self.eye_stability = None
        self.stability_scale = 0.001
        
        # regressor fallback
        self.regressor = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 1)
        )
        
    def forward(self, x):
        # use the NIQE path when reference statistics are available
        if self.mu_r is not None and self.sigma_r is not None and self.eye_stability is not None:
            # mean and covariance of the input features (as in compute_statistical_deviation.py)
            mu_t = torch.mean(x, dim=-2, keepdim=True)
            sigma_t = self.batch_covariance(x, mu_t)
            
            # NIQE distance (as in compute_statistical_deviation.py)
            mean_diff = self.mu_r - mu_t
            cov_sum = ((self.sigma_r + sigma_t) / 2) + self.eye_stability
            cov_sum_inv = torch.linalg.inv(cov_sum)
            fit = torch.matmul(torch.matmul(mean_diff, cov_sum_inv), torch.transpose(mean_diff, -2, -1))
            niqe_score = torch.sqrt(fit).squeeze()
            
            # same scaling as zeroshot_ll_model.py
            scaled_score = 1.0 - (1 / (1 + torch.exp(-niqe_score / 100.0)))
            mos_score = scaled_score * 100.0
        else:
            # direct regression fallback
            raw_score = self.regressor(x)
            # same scaling as zeroshot_ll_model.py
            scaled_score = 1.0 - (1 / (1 + torch.exp(-raw_score / 100.0)))
            # map to 0-100
            mos_score = scaled_score * 100.0
            
        return mos_score
    
    def batch_covariance(self, tensor, mu, bias=False):
        """Covariance computation used in compute_statistical_deviation.py."""
        tensor = tensor - mu
        factor = 1 / (tensor.shape[-2] - int(not bool(bias)))
        return factor * tensor.transpose(-1, -2) @ tensor.conj()
    
    def compute_pristine(self, p):
        """Reference statistics, following the NIQE implementation."""
        # identical to compute_pristine in compute_statistical_deviation.py
        self.mu_r = torch.mean(p, dim=-2, keepdim=True)
        self.sigma_r = self.batch_covariance(p, self.mu_r)
        self.eye_stability = self.stability_scale * torch.eye(p.size(-1), device=p.device).unsqueeze(0)

# IQA discriminator (replaces the traditional GAN discriminator)
class IQADiscriminator(nn.Module):
    """
    IQA discriminator: image quality only (feature extraction + MOS prediction).
    
    The backbone can optionally be loaded from NR-IQA weights (latest.tar).
    """
    def __init__(self, feat_out_dim=128, weights_path: str = None,
                 freeze_encoder: bool = True, head: str = 'linear'):
        super(IQADiscriminator, self).__init__()
        # ``head`` must match the pretrain checkpoint: latest.tar stores a
        # two-layer MLP head (head.0 / head.2), while 'linear' keeps the single
        # projection used by the earlier runs.
        self.iqa_model = LLModel(encoder='resnet18', head=head, feat_out_dim=feat_out_dim)
        self.mos_predictor = MOSPredictor(input_dim=feat_out_dim)

        # optionally load the backbone from latest.tar
        if weights_path is not None:
            try:
                ckpt = torch.load(weights_path, map_location=device)
                # accept both {'model': {'state_dict': ...}} and a bare state_dict
                if isinstance(ckpt, dict) and 'model' in ckpt and isinstance(ckpt['model'], dict) and 'state_dict' in ckpt['model']:
                    state = dict(ckpt['model']['state_dict'])
                else:
                    state = dict(ckpt)
                # drop the optimizer state / buffers held by the BasicSR checkpoint
                del ckpt
                missing, unexpected = self.iqa_model.load_state_dict(state, strict=False)
                print(f"IQA pretrained weights loaded from {weights_path}")
                if missing:
                    print(f"IQA load_state_dict missing keys: {list(missing)[:10]}")
                if unexpected:
                    print(f"IQA load_state_dict unexpected keys: {list(unexpected)[:10]}")
            except Exception as e:
                print(f"failed to load IQA pretrained weights: {e}")

        # freeze the extractor when the config asks for it
        if freeze_encoder:
            for param in self.iqa_model.encoder.parameters():
                param.requires_grad = False

        print("IQA discriminator initialised, feature dim:", feat_out_dim)

    def forward(self, generated, target):
        """
        Features and MOS for the generated and target images.
        
        Args:
            generated: generated image
            target: target image
        
        Returns:
            tuple: (gen_features, target_features, gen_mos, target_mos)
        """
        # IQA features for both images
        gen_features = self.iqa_model(generated)
        target_features = self.iqa_model(target)

        # predict the MOS scores (0-100)
        gen_mos = self.mos_predictor(gen_features)     # MOS of the generated image
        target_mos = self.mos_predictor(target_features)  # MOS of the target image
        
        # clip the MOS values to a sane range
        gen_mos = torch.clamp(gen_mos, 0.0, 100.0)
        target_mos = torch.clamp(target_mos, 0.0, 100.0)
        
        return gen_features, target_features, gen_mos, target_mos

    def get_params(self):
        """
        Parameters to optimise (feature head and MOS head).
        """
        params = list(self.iqa_model.head.parameters()) + list(self.mos_predictor.parameters())
        return params

    def get_mos(self, image):
        """
        MOS score of an image.
        """
        with torch.no_grad():
            features = self.iqa_model(image)
            mos = self.mos_predictor(features)
        return mos

def get_generator(model_config, cuda=True):
    generator_name = model_config['g_name']
    if generator_name == 'fpn_ghostnet_gm_hin':
        model_g = FPNGhostNet(norm_layer=get_norm_layer(norm_type=model_config['norm_layer'], affine=True))
    else:
        raise ValueError("Generator Network [%s] not recognized." % generator_name)

    return nn.DataParallel(model_g, device_ids=[0]) if cuda else model_g


def get_discriminator(model_config):
    discriminator_name = model_config['d_name']
    if discriminator_name == 'no_gan':
        model_d = None
    elif discriminator_name == 'patch_gan':
        model_d = NLayerDiscriminator(n_layers=model_config['d_layers'],
                                      norm_layer=get_norm_layer(norm_type=model_config['norm_layer']),
                                      use_sigmoid=False)
        model_d = nn.DataParallel(model_d, device_ids=[0])
    elif discriminator_name == 'double_gan':
        patch_gan = NLayerDiscriminator(n_layers=model_config['d_layers'],
                                        norm_layer=get_norm_layer(norm_type=model_config['norm_layer']),
                                        use_sigmoid=False)
        patch_gan = nn.DataParallel(patch_gan, device_ids=[0])
        full_gan = get_fullD(model_config)
        full_gan = nn.DataParallel(full_gan, device_ids=[0])
        model_d = {'patch': patch_gan,
                   'full': full_gan}
    else:
        raise ValueError("Discriminator Network [%s] not recognized." % discriminator_name)

    return model_d


