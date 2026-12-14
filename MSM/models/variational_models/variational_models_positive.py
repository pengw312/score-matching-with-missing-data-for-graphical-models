from .variational_models import (  # noqa: E402
    VariationalDensity,
    _model_dict,
    NormalImputer,
)
from abc import abstractmethod, ABC
import numpy as np
import torch
from torch import distributions as dists
from torch import nn
from typing import Literal, Tuple, Union
from types import MappingProxyType
from ..base import fc_nn
normal = dists.Normal(0, 1)

import torch
import torch.nn as nn
import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Union

import torch
import torch.nn as nn
import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Union


#############################################
# 🔥 Utility: Truncated Normal Sampling x > 0
#############################################
def sample_trunc_normal(mean, std):
    """
    Sample from a truncated normal N(mean, std^2) with support (0, ∞).
    Rejection sampling with vectorization.
    """
    shape = mean.shape
    device = mean.device

    samples = torch.randn(*shape, device=device) * std + mean
    mask_ok = samples > 0

    # resample those that fall below zero
    while not mask_ok.all():
        n_bad = (~mask_ok).sum().item()
        redraw = torch.randn(n_bad, device=device) * std.flatten()[0] + mean.flatten()[0]
        samples[~mask_ok] = redraw
        mask_ok = samples > 0

    return samples

#############################################
# 🔥 Truncated-Normal Variational Density
#############################################
class VariationalPositiveTruncatedNormalDensity(VariationalDensity):
    has_sample_and_log_prob = True

    @abstractmethod
    def __init__(self):
        super().__init__()

    @abstractmethod
    def moment_model(self, X_cond, mask):
        pass


    #############################################
    # 🔥 Truncated Normal Log Prob
    #############################################
    def log_prob(self, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Conditional log density for truncated normal x > 0.
        """
        miss_dims = torch.sum(1 - mask, dim=-1)

        mean, log_std = self.moment_model(X, mask)
        std = torch.exp(log_std)

        # normal density (untruncated)
        mahal = (X - mean) ** 2 * torch.exp(-2 * log_std)
        e = -0.5 * torch.sum((1 - mask) * mahal, dim=-1)
        reg = torch.sum(-(log_std) * (1 - mask), dim=-1)
        c = -0.5 * miss_dims * np.log(2 * np.pi)
        log_normal = e + reg + c

        # truncation correction: log(1 - Φ((0-μ)/σ))
        alpha = (0 - mean) / std
        Phi_lower = 0.5 * (1 + torch.erf(alpha / np.sqrt(2)))
        log_Z = torch.log(1 - Phi_lower + 1e-12)  # stabilizer

        log_Z = (1 - mask) * log_Z
        log_Z = log_Z.sum(-1)

        return log_normal - log_Z


    #############################################
    # 🔥 Sample from truncated normal
    #############################################
    def impute_sample(self, X_cond: torch.Tensor, mask: torch.Tensor,
                      ncopies=10, sample=None, return_all=False):

        if sample is not None:
            X_miss = sample.to(X_cond.device)
        else:
            mean, log_std = self.moment_model(X_cond, mask)
            std = torch.exp(log_std)

            # truncated normal sampling
            X_miss = sample_trunc_normal(mean, std)

        X_imputed = X_cond * mask + X_miss * (1 - mask)
        return X_imputed if not return_all else (X_imputed, None)


    #############################################
    # 🔥 Sample + log-prob (only normal part kept)
    #############################################
    def impute_sample_and_log_prob(self, X_cond, mask, ncopies):
        mean, log_std = self.moment_model(X_cond, mask)
        std = torch.exp(log_std)

        # standard normal sample
        z = torch.randn(ncopies, *X_cond.shape, device=X_cond.device)
        z_log_prob = -0.5 * (z**2 + np.log(2*np.pi))

        x_log_prob = ((z_log_prob - log_std) * (1 - mask)).sum(-1)

        X_miss = mean + z * std
        X_imputed = X_cond * mask + X_miss * (1 - mask)

        return X_imputed, x_log_prob



#############################################
# Constant Parameters Version
#############################################
class VariationalPositiveTruncatedConstantNormal(VariationalPositiveTruncatedNormalDensity):
    def __init__(self, dim, mean=None, std=None):
        super().__init__()

        if mean is None:
            mean = torch.zeros(dim)
        if std is None:
            std = torch.ones(dim)

        self.mean = nn.Parameter(mean)
        self.log_std = nn.Parameter(torch.log(std))

    def moment_model(self, X_cond, mask):
        return torch.stack([self.mean * (1-mask), self.log_std * (1-mask)], dim=0)


