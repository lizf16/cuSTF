import numpy as np
import torch.nn.functional as F
import torch

# Calculate constants
C1 = 1.0e-4
C2 = 9.0e-4
kernel = torch.ones(1, 1, 11, 11, dtype=torch.float64).cuda()


def ssim(GT, P, max_val=1.0, **kwargs):
    # kernel = torch.ones(1, 1, 11, 11, dtype=torch.float64).cuda()
    if max_val != 1.0:
        GT = GT / max_val
        P = P / max_val

    with torch.no_grad():
        # Convert inputs to float64
        GT = torch.from_numpy(GT.astype(np.float64)).cuda().unsqueeze(0).unsqueeze(0)
        P = torch.from_numpy(P.astype(np.float64)).cuda().unsqueeze(0).unsqueeze(0)
        # kernel = torch.ones(1, 1, 11, 11, dtype=torch.float64).cuda()
        # Calculate means
        mu1 = F.conv2d(GT, kernel, padding=0) / 121
        mu2 = F.conv2d(P, kernel, padding=0) / 121

        # Calculate squares of means
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        # Calculate variances and covariance
        sigma1_sq = F.conv2d(GT * GT, kernel, padding=0) / 121 - mu1_sq
        sigma2_sq = F.conv2d(P * P, kernel, padding=0) / 121 - mu2_sq
        sigma12 = F.conv2d(GT * P, kernel, padding=0) / 121 - mu1_mu2

        # Calculate SSIM map
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
                (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        # Return mean values
        return np.mean(ssim_map.cpu().numpy()), None