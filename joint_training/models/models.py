import numpy as np
import torch.nn as nn
# scikit-image version compatibility
try:
    from skimage.metrics import structural_similarity as SSIM
except ImportError:
    from skimage.measure import compare_ssim as SSIM

from util.metrics import PSNR
import torch
# device
if torch.cuda.is_available():
    device = torch.device("cuda:0")
else:
    device = torch.device("cpu")


class DeblurModel(nn.Module):
    def __init__(self):
        super(DeblurModel, self).__init__()

    def get_input(self, data):
        img = data['a']
        inputs = img
        targets = data['b']
        inputs, targets = inputs.to(device), targets.to(device)

        return inputs, targets

    def tensor2im(self, image_tensor, imtype=np.uint8):
        image_numpy = image_tensor[0].cpu().float().numpy()
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
        return np.clip(image_numpy, 0, 255).astype(imtype)

    def get_images_and_metrics(self, inputs, outputs, targets):
        # tensor -> image
        inp = self.tensor2im(inputs)
        fake = self.tensor2im(outputs.data)
        real = self.tensor2im(targets.data)
        
        # keep the values in range
        fake = np.clip(fake, 0, 255)
        real = np.clip(real, 0, 255)

        # PSNR (inputs are expected in 0-255)
        psnr = PSNR(fake, real)

        # SSIM with version-safe parameters
        try:
            if fake.shape[0] >= 7 and fake.shape[1] >= 7:
                # multi-channel images need channel_axis
                if len(fake.shape) == 3 and fake.shape[2] in [1, 3, 4]:
                    ssim = SSIM(fake, real, channel_axis=2, data_range=255, win_size=min(11, min(fake.shape[0], fake.shape[1])//2*2+1))
                else:
                    # grayscale image
                    ssim = SSIM(fake, real, channel_axis=None, data_range=255, win_size=min(11, min(fake.shape[0], fake.shape[1])//2*2+1))
            else:
                # image too small for SSIM
                ssim = 0.0
                print("image too small for SSIM")
        except Exception as e:
            # still failing: fall back to defaults
            print(f"SSIM failed: {e}")
            ssim = 0.0

        # first image, used for visualisation
        vis_img = np.hstack((inp, fake, real))

        return psnr, ssim, vis_img


def get_model(model_config):
    return DeblurModel()