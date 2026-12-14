import torch
import torch.autograd as autograd
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from torch.autograd import Variable
from util.image_pool import ImagePool

# device
if torch.cuda.is_available():
    device = torch.device("cuda:0")
else:
    device = torch.device("cpu")

###############################################################################
# Functions
###############################################################################

class ContentLoss():
    def initialize(self, loss):
        self.criterion = loss

    def get_loss(self, fakeIm, realIm):
        return self.criterion(fakeIm, realIm)

    def __call__(self, fakeIm, realIm):
        return self.get_loss(fakeIm, realIm)


class PerceptualLoss():

    def contentFunc(self):
        conv_3_3_layer = 14
        cnn = models.vgg19(pretrained=True).features.to(device)

        model = nn.Sequential()
        model = model.to(device)
        model = model.eval()
        for i, layer in enumerate(list(cnn)):
            model.add_module(str(i), layer)
            if i == conv_3_3_layer:
                break
        return model

    def initialize(self, loss):
        with torch.no_grad():
            self.criterion = loss
            self.contentFunc = self.contentFunc()
            self.transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def get_loss(self, fakeIm, realIm):
        fakeIm = (fakeIm + 1) / 2.0
        realIm = (realIm + 1) / 2.0
        fakeIm[0, :, :, :] = self.transform(fakeIm[0, :, :, :])
        realIm[0, :, :, :] = self.transform(realIm[0, :, :, :])
        f_fake = self.contentFunc.forward(fakeIm)
        f_real = self.contentFunc.forward(realIm)
        f_real_no_grad = f_real.detach()
        loss = self.criterion(f_fake, f_real_no_grad)
        return 0.006 * torch.mean(loss) + 0.5 * nn.MSELoss()(fakeIm, realIm)

    def __call__(self, fakeIm, realIm):
        return self.get_loss(fakeIm, realIm)


class GANLoss(nn.Module):
    def __init__(self, use_l1=True, target_real_label=1.0, target_fake_label=0.0,
                 tensor=torch.FloatTensor):
        super(GANLoss, self).__init__()
        self.real_label = target_real_label
        self.fake_label = target_fake_label
        self.real_label_var = None
        self.fake_label_var = None
        self.Tensor = tensor
        if use_l1:
            self.loss = nn.L1Loss()
        else:
            self.loss = nn.BCEWithLogitsLoss()

    def get_target_tensor(self, input, target_is_real):
        if target_is_real:
            create_label = ((self.real_label_var is None) or
                            (self.real_label_var.numel() != input.numel()))
            if create_label:
                real_tensor = self.Tensor(input.size()).fill_(self.real_label)
                self.real_label_var = Variable(real_tensor, requires_grad=False)
            target_tensor = self.real_label_var
        else:
            create_label = ((self.fake_label_var is None) or
                            (self.fake_label_var.numel() != input.numel()))
            if create_label:
                fake_tensor = self.Tensor(input.size()).fill_(self.fake_label)
                self.fake_label_var = Variable(fake_tensor, requires_grad=False)
            target_tensor = self.fake_label_var
        return target_tensor.to(input.device)

    def __call__(self, input, target_is_real):
        target_tensor = self.get_target_tensor(input, target_is_real)
        return self.loss(input, target_tensor)


class DiscLoss(nn.Module):
    def name(self):
        return 'DiscLoss'

    def __init__(self):
        super(DiscLoss, self).__init__()

        self.criterionGAN = GANLoss(use_l1=False)
        self.fake_AB_pool = ImagePool(50)

    def get_g_loss(self, net, fakeB, realB):
        # First, G(A) should fake the discriminator
        pred_fake = net.forward(fakeB)
        return self.criterionGAN(pred_fake, 1)

    def get_loss(self, net, fakeB, realB):
        # Fake
        # stop backprop to the generator by detaching fake_B
        # Generated Image Disc Output should be close to zero
        self.pred_fake = net.forward(fakeB.detach())
        self.loss_D_fake = self.criterionGAN(self.pred_fake, 0)

        # Real
        self.pred_real = net.forward(realB)
        self.loss_D_real = self.criterionGAN(self.pred_real, 1)

        # Combined loss
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5
        return self.loss_D

    def __call__(self, net, fakeB, realB):
        return self.get_loss(net, fakeB, realB)


class RelativisticDiscLoss(nn.Module):
    def name(self):
        return 'RelativisticDiscLoss'

    def __init__(self):
        super(RelativisticDiscLoss, self).__init__()

        self.criterionGAN = GANLoss(use_l1=False)
        self.fake_pool = ImagePool(50)  # create image buffer to store previously generated images
        self.real_pool = ImagePool(50)

    def get_g_loss(self, net, fakeB, realB):
        # First, G(A) should fake the discriminator
        self.pred_fake = net.forward(fakeB)

        # Real
        self.pred_real = net.forward(realB)
        errG = (self.criterionGAN(self.pred_real - torch.mean(self.fake_pool.query()), 0) +
                self.criterionGAN(self.pred_fake - torch.mean(self.real_pool.query()), 1)) / 2
        return errG

    def get_loss(self, net, fakeB, realB):
        # Fake
        # stop backprop to the generator by detaching fake_B
        # Generated Image Disc Output should be close to zero
        self.fake_B = fakeB.detach()
        self.real_B = realB
        self.pred_fake = net.forward(fakeB.detach())
        self.fake_pool.add(self.pred_fake)

        # Real
        self.pred_real = net.forward(realB)
        self.real_pool.add(self.pred_real)

        # Combined loss
        self.loss_D = (self.criterionGAN(self.pred_real - torch.mean(self.fake_pool.query()), 1) +
                       self.criterionGAN(self.pred_fake - torch.mean(self.real_pool.query()), 0)) / 2
        return self.loss_D

    def __call__(self, net, fakeB, realB):
        return self.get_loss(net, fakeB, realB)


class RelativisticDiscLossLS(nn.Module):
    def name(self):
        return 'RelativisticDiscLossLS'

    def __init__(self):
        super(RelativisticDiscLossLS, self).__init__()

        self.criterionGAN = GANLoss(use_l1=True)
        self.fake_pool = ImagePool(50)  # create image buffer to store previously generated images
        self.real_pool = ImagePool(50)

    def get_g_loss(self, net, fakeB, realB):
        # First, G(A) should fake the discriminator
        self.pred_fake = net.forward(fakeB)

        # Real
        self.pred_real = net.forward(realB)
        errG = (torch.mean((self.pred_real - torch.mean(self.fake_pool.query()) + 1) ** 2) +
                torch.mean((self.pred_fake - torch.mean(self.real_pool.query()) - 1) ** 2)) / 2
        return errG

    def get_loss(self, net, fakeB, realB):
        # Fake
        # stop backprop to the generator by detaching fake_B
        # Generated Image Disc Output should be close to zero
        self.fake_B = fakeB.detach()
        self.real_B = realB
        self.pred_fake = net.forward(fakeB.detach())
        self.fake_pool.add(self.pred_fake)

        # Real
        self.pred_real = net.forward(realB)
        self.real_pool.add(self.pred_real)

        # Combined loss
        self.loss_D = (torch.mean((self.pred_real - torch.mean(self.fake_pool.query()) - 1) ** 2) +
                       torch.mean((self.pred_fake - torch.mean(self.real_pool.query()) + 1) ** 2)) / 2
        return self.loss_D

    def __call__(self, net, fakeB, realB):
        return self.get_loss(net, fakeB, realB)


class DiscLossLS(DiscLoss):
    def name(self):
        return 'DiscLossLS'

    def __init__(self):
        super(DiscLossLS, self).__init__()
        self.criterionGAN = GANLoss(use_l1=True)

    def get_g_loss(self, net, fakeB, realB):
        return DiscLoss.get_g_loss(self, net, fakeB)

    def get_loss(self, net, fakeB, realB):
        return DiscLoss.get_loss(self, net, fakeB, realB)


class DiscLossWGANGP(DiscLossLS):
    def name(self):
        return 'DiscLossWGAN-GP'

    def __init__(self):
        super(DiscLossWGANGP, self).__init__()
        self.LAMBDA = 10

    def get_g_loss(self, net, fakeB, realB):
        # First, G(A) should fake the discriminator
        self.D_fake = net.forward(fakeB)
        return -self.D_fake.mean()

    def calc_gradient_penalty(self, netD, real_data, fake_data):
        alpha = torch.rand(1, 1)
        alpha = alpha.expand(real_data.size())
        alpha = alpha.to(real_data.device)

        interpolates = alpha * real_data + ((1 - alpha) * fake_data)

        interpolates = interpolates.to(real_data.device)
        interpolates = Variable(interpolates, requires_grad=True)

        disc_interpolates = netD.forward(interpolates)

        gradients = autograd.grad(outputs=disc_interpolates, inputs=interpolates,
                                  grad_outputs=torch.ones(disc_interpolates.size(), device=disc_interpolates.device),
                                  create_graph=True, retain_graph=True, only_inputs=True)[0]

        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean() * self.LAMBDA
        return gradient_penalty

    def get_loss(self, net, fakeB, realB):
        self.D_fake = net.forward(fakeB.detach())
        self.D_fake = self.D_fake.mean()

        # Real
        self.D_real = net.forward(realB)
        self.D_real = self.D_real.mean()
        # Combined loss
        self.loss_D = self.D_fake - self.D_real
        gradient_penalty = self.calc_gradient_penalty(net, realB.data, fakeB.data)
        return self.loss_D + gradient_penalty


def get_loss(model):
    if model['content_loss'] == 'perceptual':
        content_loss = PerceptualLoss()
        content_loss.initialize(nn.MSELoss())
    elif model['content_loss'] == 'l1':
        content_loss = ContentLoss()
        content_loss.initialize(nn.L1Loss())
    else:
        raise ValueError("ContentLoss [%s] not recognized." % model['content_loss'])

    if model['disc_loss'] == 'wgan-gp':
        disc_loss = DiscLossWGANGP()
    elif model['disc_loss'] == 'lsgan':
        disc_loss = DiscLossLS()
    elif model['disc_loss'] == 'gan':
        disc_loss = DiscLoss()
    elif model['disc_loss'] == 'ragan':
        disc_loss = RelativisticDiscLoss()
    elif model['disc_loss'] == 'ragan-ls':
        disc_loss = RelativisticDiscLossLS()
    elif model['disc_loss'] == 'mcgan':
        # MCGAN loss - default Monte Carlo sample count is 10
        mc_size = model.get('mc_size', 10)
        use_leaky_clamp = model.get('use_leaky_clamp', False)
        clamp_range = tuple(model.get('clamp_range', [-1.5, 1.5]))
        disc_loss = MCGANLoss(mc_size=mc_size, clamp_range=clamp_range, 
                              use_leaky_clamp=use_leaky_clamp)
    else:
        raise ValueError("GAN Loss [%s] not recognized." % model['disc_loss'])
    return content_loss, disc_loss













class ModifiedLoss(nn.Module):
    """
    Extended loss: content, IQA, MOS and colour-consistency terms.
    """

    def __init__(self, content_weight=1.0, iqa_weight=0.05, mos_weight=0.01, color_consistency_weight=0.1):
        super(ModifiedLoss, self).__init__()
        self.content_weight = content_weight
        self.iqa_weight = iqa_weight
        self.mos_weight = mos_weight
        self.color_consistency_weight = color_consistency_weight

    def forward(self, fake, real, iqa_features, target_features, gen_mos, target_mos):
        # content term: keeps the image content consistent
        content_loss = self.content_weight * F.l1_loss(fake, real)

        # IQA term: lower weight, avoids colour distortion
        iqa_loss = self.iqa_weight * F.mse_loss(iqa_features, target_features)

        # MOS term: even lower weight, avoids over-optimisation
        # uses the gap to ideal quality (100), not to the target image
        ideal_quality_loss = self.mos_weight * F.mse_loss(gen_mos / 100.0, torch.ones_like(gen_mos) * 0.9)

        # colour-consistency term: keeps colour fidelity
        color_consistency_loss = self.color_consistency_weight * F.mse_loss(
            fake[:, :3],  # RGB channels
            real[:, :3]  # RGB channels of the target
        )

        # total loss
        total_loss = content_loss + iqa_loss + ideal_quality_loss + color_consistency_loss

        return total_loss


###############################################################################
# MCGAN Loss Functions
###############################################################################

class LeakyClamp(nn.Module):
    """
    LeakyClamp activation (from StyleGAN2-ada).
    Lets gradients flow outside the clamp bounds, which stabilises training.
    """

    def __init__(self, ub=5.0, lb=-5.0, scale=1.0, negative_slope=-0.9):
        super(LeakyClamp, self).__init__()
        self.ub = ub
        self.lb = lb
        self.scale = scale
        self.negative_slope = negative_slope

    def forward(self, x):
        # linear region
        mask_linear = (x >= self.lb) & (x <= self.ub)
        # leaky region above the upper bound
        mask_upper = x > self.ub
        # leaky region below the lower bound
        mask_lower = x < self.lb

        y = torch.zeros_like(x)
        y[mask_linear] = x[mask_linear]
        y[mask_upper] = self.ub + self.scale * (x[mask_upper] - self.ub)
        y[mask_lower] = self.lb + self.negative_slope * self.scale * (x[mask_lower] - self.lb)

        return y


class MCGANLoss(nn.Module):
    """
    MCGAN (Monte Carlo GAN) Loss
    
    Core idea: turn generator training into a regression problem.
    - an MSE loss matches the expected discriminator output of real and fake samples
    - the fake expectation is estimated with Monte Carlo sampling
    
    Paper: MCGAN - Enhancing GAN Training with Regression-Based Generator Loss.
    """

    def __init__(self, mc_size=10, clamp_range=(-1.5, 1.5), use_leaky_clamp=False):
        """
        Initialise the MCGAN loss.
        
        Args:
            mc_size (int): Monte Carlo samples used for the fake expectation
            clamp_range (tuple): clamps discriminator outputs to avoid exploding gradients
            use_leaky_clamp (bool): use LeakyClamp (recommended in StyleGAN2)
        """
        super(MCGANLoss, self).__init__()
        self.mc_size = mc_size
        self.clamp_min, self.clamp_max = clamp_range
        self.use_leaky_clamp = use_leaky_clamp

        if use_leaky_clamp:
            self.leaky_clamp = LeakyClamp(ub=self.clamp_max, lb=self.clamp_min,
                                          scale=0.9, negative_slope=-0.9)

    def clamp_output(self, x):
        """Clamp discriminator outputs."""
        if self.use_leaky_clamp:
            return self.leaky_clamp(x)
        else:
            return torch.clamp(x, min=self.clamp_min, max=self.clamp_max)

    def forward(self, D_real, D_fake_mc):
        """
        Compute the MCGAN regression loss.
        
        Args:
            D_real (torch.Tensor): discriminator output on real samples, [batch_size, ...]
            D_fake_mc (torch.Tensor): Monte Carlo estimate of the fake expectation
                                    (must match D_real)
        
        Returns:
            torch.Tensor: scalar MCGAN regression loss
        """
        # shapes must agree
        assert D_real.shape == D_fake_mc.shape, \
            f"D_real shape {D_real.shape} != D_fake_mc shape {D_fake_mc.shape}"

        # clamp the outputs (optional, improves stability)
        D_real_clamped = self.clamp_output(D_real)
        D_fake_mc_clamped = self.clamp_output(D_fake_mc)

        # MSE loss
        loss = (D_real_clamped - D_fake_mc_clamped).pow(2).mean()

        return loss


class MCGANWithIQALoss(nn.Module):
    """
    MCGAN + IQA joint loss: combines IQADiscriminator with MCGANLoss.
    
    The class wraps the feature extractor and the MCGAN loss behind a single
    interface used by train.py.
    
    Usage:
        iqa_discriminator = IQADiscriminator(feat_out_dim=128)
        mc_iqa_loss = MCGANWithIQALoss(iqa_discriminator, 
                                        feature_weight=0.2,
                                        mos_weight=0.1)
        
        # inside the training loop
        total_loss, feature_loss, mos_loss = mc_iqa_loss(outputs, targets)
    """
    
    def __init__(self, iqa_discriminator, feature_weight=500, 
                 mc_mos_weight=0.5, ideal_quality_weight=1.0, 
                 consistency_weight=1.0, total_feature_scale=0.2, 
                 total_mos_scale=0.1):
        """
        Args:
            iqa_discriminator: an IQADiscriminator instance
            feature_weight: weight of the feature loss
            mc_mos_weight: weight of the MCGAN variance-weighted MOS loss
            ideal_quality_weight: weight of the ideal-quality loss
            consistency_weight: weight of the consistency loss
            total_feature_scale: scale applied to the final feature loss
            total_mos_scale: scale applied to the final MOS loss
        """
        super(MCGANWithIQALoss, self).__init__()
        self.iqa_discriminator = iqa_discriminator
        self.feature_weight = feature_weight
        self.mc_mos_weight = mc_mos_weight
        self.ideal_quality_weight = ideal_quality_weight
        self.consistency_weight = consistency_weight
        self.total_feature_scale = total_feature_scale
        self.total_mos_scale = total_mos_scale
    
    def forward(self, generated, target):
        """
        Compute the MCGAN + IQA joint loss.
        
        Args:
            generated: generated image
            target: target image
        
        Returns:
            tuple: (total_loss, feature_loss, mos_loss)
        """
        # features and MOS from the IQA discriminator
        gen_features, target_features, gen_mos, target_mos = self.iqa_discriminator(generated, target)
        
        # numerical sanity check
        mean_gen_mos = torch.mean(gen_mos)
        
        # MCGAN variance-weighted MOS loss
        mc_mos_loss = torch.mean((target_mos - mean_gen_mos)**2)
        
        # guard against NaN / inf
        if torch.isnan(mc_mos_loss) or torch.isinf(mc_mos_loss):
            mc_mos_loss = torch.tensor(0.0, device=mc_mos_loss.device)
        
        # L2 distance in feature space
        feature_loss_raw = torch.mean((gen_features - target_features) ** 2) * self.feature_weight
        
        # numerical sanity check
        if torch.isnan(feature_loss_raw) or torch.isinf(feature_loss_raw):
            feature_loss_raw = torch.tensor(0.0, device=feature_loss_raw.device)
        
        # MOS loss: ideal-quality term plus consistency term
        ideal_quality_loss = torch.mean(((100.0 - gen_mos) / 100.0) ** 2) * self.ideal_quality_weight
        consistency_loss = torch.mean(((gen_mos - target_mos) / 100.0) ** 2) * self.consistency_weight
        
        # total MOS loss
        mos_loss = mc_mos_loss * self.mc_mos_weight + ideal_quality_loss + consistency_loss
        
        # numerical sanity check
        if torch.isnan(mos_loss) or torch.isinf(mos_loss):
            mos_loss = torch.tensor(0.0, device=mos_loss.device)
        
        # final joint loss
        total_loss = feature_loss_raw * self.total_feature_scale + mos_loss * self.total_mos_scale
        
        # rescale to the original magnitude (keeps the returned values consistent)
        feature_loss = feature_loss_raw * self.total_feature_scale
        mos_loss = mos_loss * self.total_mos_scale
        
        return total_loss, feature_loss, mos_loss


class RMOFLoss(nn.Module):
    """
    RMOF-style joint loss:
    - a content term measures agreement between the deblurred and the sharp image (L_pix)
    - an IQA feature-space distance (L_feat)
    - MOS consistency plus a high-quality constraint on the sharp image (L_mos)
    - an optional term rewarding deblurred output over the blurred input (L_improve)
    """
    def __init__(
        self,
        iqa_discriminator,
        content_loss_fn,
        pixel_weight: float = 1.0,
        feat_weight: float = 0.2,
        mos_consistency_weight: float = 1.0,
        mos_clear_weight: float = 1.0,
        blur_improvement_weight: float = 0.0,
    ):
        super(RMOFLoss, self).__init__()
        self.iqa_discriminator = iqa_discriminator
        self.content_loss_fn = content_loss_fn
        self.pixel_weight = pixel_weight
        self.feat_weight = feat_weight
        self.mos_consistency_weight = mos_consistency_weight
        self.mos_clear_weight = mos_clear_weight
        self.blur_improvement_weight = blur_improvement_weight

    def forward(self, deblurred, sharp, blurred=None):
        """
        Args:
            deblurred: deblurred image (I_d)
            sharp: sharp reference (I_s)
            blurred: optional blurred input (I_b) for the improvement term
        Returns:
            total_loss, feat_loss, mos_loss, improve_loss
        """
        # content term (L1 or PerceptualLoss)
        pixel_loss = self.content_loss_fn(deblurred, sharp)

        # features and MOS from the IQA discriminator
        gen_feat, sharp_feat, gen_mos, sharp_mos = self.iqa_discriminator(deblurred, sharp)

        # feature-space distance
        feat_loss = F.mse_loss(gen_feat, sharp_feat)

        # MOS consistency: push the deblurred MOS towards the sharp one
        mos_consistency = F.mse_loss(gen_mos / 100.0, sharp_mos / 100.0)

        # high-quality constraint: sharp_mos approaches 1.0 (100)
        mos_clear = F.mse_loss(sharp_mos / 100.0, torch.ones_like(sharp_mos))

        mos_loss = self.mos_consistency_weight * mos_consistency + self.mos_clear_weight * mos_clear

        # optional: the deblurred output should beat the blurred input
        improve_loss = torch.tensor(0.0, device=deblurred.device)
        if blurred is not None and self.blur_improvement_weight > 0.0:
            with torch.no_grad():
                blur_mos = self.iqa_discriminator.get_mos(blurred)
            # penalty when the deblurred quality drops below the input
            improve_loss = F.relu((blur_mos - gen_mos) / 100.0).mean()

        total_loss = (
            self.pixel_weight * pixel_loss
            + self.feat_weight * feat_loss
            + mos_loss
            + self.blur_improvement_weight * improve_loss
        )

        return total_loss, feat_loss, mos_loss, improve_loss


class MCGANGeneratorWrapper(nn.Module):
    """
    MCGAN generator wrapper - handles Monte Carlo sampling.
    
    Example:
        # setup
        mc_loss = MCGANLoss(mc_size=10)
        mc_wrapper = MCGANGeneratorWrapper(G, D, mc_loss)
        
        # in the training loop
        for real_img, labels in dataloader:
            loss = mc_wrapper.train_generator(real_img, labels)
            loss.backward()
            G_optimizer.step()
    """

    def __init__(self, G, D, mc_loss, diffaugment_policy=None):
        """
        Args:
            G (nn.Module): generator
            D (nn.Module): discriminator
            mc_loss (MCGANLoss): MCGAN loss instance
            diffaugment_policy (str): optional DiffAugment policy
        """
        super(MCGANGeneratorWrapper, self).__init__()
        self.G = G
        self.D = D
        self.mc_loss = mc_loss
        self.diffaugment = diffaugment_policy

        # keep the original batch size for MC sampling
        self._batch_size = None

    def apply_diffaugment(self, x):
        """Apply DiffAugment when a policy is configured."""
        if self.diffaugment:
            try:
                from DiffAugment_pytorch import DiffAugment
                return DiffAugment(x, policy=self.diffaugment)
            except ImportError:
                print("Warning: DiffAugment not found, skipping augmentation")
        return x

    def train_generator(self, real_img, labels, z=None):
        """
        Compute the MCGAN loss for the generator.
        
        Args:
            real_img (torch.Tensor): real images, [batch_size, C, H, W]
            labels (torch.Tensor): conditioning labels, [batch_size, ...]
            z (torch.Tensor, optional): noise vector; sampled when None
        
        Returns:
            torch.Tensor: MCGAN loss
        """
        batch_size = real_img.shape[0]
        device = real_img.device

        # 1. discriminator output on real samples
        real_img_aug = self.apply_diffaugment(real_img)
        D_real = self.D(real_img_aug, labels)

        # 2. Monte Carlo sampling: draw several fakes and average
        if z is None:
            # sample the noise for the MC draws
            z_mc = torch.randn(batch_size * self.mc_loss.mc_size,
                               self.G.dim_z, device=device)
        else:
            # reuse the given noise mc_size times
            z_mc = z.repeat(self.mc_loss.mc_size, 1)

        # repeat the labels mc_size times
        labels_mc = labels.repeat(self.mc_loss.mc_size)

        # generate the MC samples
        fake_imgs_mc = self.G(z_mc, self.G.shared(labels_mc))
        fake_imgs_mc_aug = self.apply_diffaugment(fake_imgs_mc)

        # 3. discriminator output on the fakes, reshaped
        D_fake_mc = self.D(fake_imgs_mc_aug, labels_mc)

        # Reshape: [mc_size * batch_size, ...] -> [mc_size, batch_size, ...]
        D_fake_mc = D_fake_mc.reshape(self.mc_loss.mc_size, batch_size, -1)

        # 4. average over the MC axis to estimate the expectation
        D_fake_expected = D_fake_mc.mean(dim=0)

        # shapes must agree
        assert D_fake_expected.shape == D_real.shape

        # 5. Compute the MCGAN regression loss.
        loss = self.mc_loss(D_real, D_fake_expected)

        return loss

def rmof_iqa_loss(iqa_discriminator, deblurred, sharp, eps=1e-4):
    """IQA-network loss LQ of RMOF, eq.(18) of the paper.

    f1(x) = log(x) and f2(x) = log(1 - x) are applied to the relative quality
    scores QL(S) and QL(D(B)).  Here QL(x) is the MOS predicted by the IQA
    network rescaled to [0, 1].  The value is reported for monitoring only and
    does not take part in the backward pass.
    """
    q_sharp = (iqa_discriminator.get_mos(sharp).mean() / 100.0).clamp(eps, 1.0 - eps)
    q_deblur = (iqa_discriminator.get_mos(deblurred).mean() / 100.0).clamp(eps, 1.0 - eps)
    return float(-torch.log(q_sharp) - torch.log(1.0 - q_deblur))
