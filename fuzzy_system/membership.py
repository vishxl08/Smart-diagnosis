import torch
import torch.nn as nn

class GaussianMembership(nn.Module):
    def __init__(self, num_features, num_mfs):
        super(GaussianMembership, self).__init__()
        self.num_features = num_features
        self.num_mfs = num_mfs
        
        # Initialize centers uniformly across the normalized [0, 1] range
        # Shape: (num_features, num_mfs)
        init_centers = torch.linspace(0.1, 0.9, num_mfs).unsqueeze(0).repeat(num_features, 1)
        self.centers = nn.Parameter(init_centers)
        
        # Initialize widths widely
        init_sigmas = torch.ones(num_features, num_mfs) * 0.2
        self.sigmas = nn.Parameter(init_sigmas)

    def forward(self, x):
        # x shape: (batch_size, num_features)
        # Output shape: (batch_size, num_features, num_mfs)
        batch_size = x.shape[0]
        
        # Expand x to match (batch, features, mfs)
        x_expanded = x.unsqueeze(2).expand(batch_size, self.num_features, self.num_mfs)
        
        # Gaussian curve: exp(-((x - center) / sigma)^2)
        # Using a small epsilon to prevent division by zero in case sigma gets too small
        sigmas_clamped = torch.clamp(self.sigmas, min=1e-4)
        mfs = torch.exp(-torch.pow((x_expanded - self.centers) / sigmas_clamped, 2))
        return mfs
