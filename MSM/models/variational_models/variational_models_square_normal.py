from gmpy2 import square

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
import math

import torch
import torch.nn as nn
import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Union


class VariationalSquaredNormalDensity(VariationalDensity):
    has_sample_and_log_prob = True

    @abstractmethod
    def __init__(self):
        pass

    @abstractmethod
    def moment_model(self, X_cond, mask):
        pass

    def log_prob(self, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Provide doncidtional Log density

        Args:
            X (torch.Tensor): Tnsor containing all x values (both conditioning and evaluation)
            mask (torch.Tensor): mask indicating wheter to condition or not (1 for conditioning, 0 for evaluation)

        Returns:
            torch.Tensor: The conditional log density for each sample
        """
        miss_mask = 1 - mask
        miss_dims = torch.sum(1-mask, dim=-1)
        moments = self.moment_model(X, mask)
        mean = moments[0]
        log_std = moments[1]
        Y = torch.sqrt(X)  #  √x
        inv_var = torch.exp(-2.0 * log_std)  # 1/σ^2

        # A(x) = - ( (√x - μ)^2 / (2 σ^2) )
        A = -0.5 * (Y - mean) ** 2 * inv_var
        # B(x) = - ( (√x + μ)^2 / (2 σ^2) )
        B = -0.5 * (Y + mean) ** 2 * inv_var

        # log( e^A + e^B )
        log_exp_sum = torch.logaddexp(A, B)


        # log f_X = log_sum - log(2σ) - 0.5 log(2π) - 0.5 log x
        per_dim = (
                log_exp_sum
                - log_std  # -log σ
                - math.log(2.0)  # -log 2
                - 0.5 * torch.log(X)
        )


        miss_dims = torch.sum(miss_mask, dim=-1)
        c = -0.5 * math.log(2.0 * math.pi) * miss_dims


        main = torch.sum(per_dim * miss_mask, dim=-1)

        return main + c

    def impute_sample(self, X_cond: torch.Tensor, mask: torch.Tensor,
                      ncopies=10, sample: Union[torch.Tensor, None] = None, return_all=False) -> torch.Tensor:
        """Impute samples from the conditional distribution

        Args:
            X_cond (torch.Tensor): Data to condition on
            mask (torch.Tensor): Points in data to condition on (1 for conditioning, 0 for points to impute)
            ncopies (int, optional): Number of imputation per sample. Defaults to 10.
            sample (torch.Tensor, optional): A sample to impute with. Defaults to None.

        Returns:
            torch.Tensor: The imputed sample.
        """
        if sample is not None:
            X_miss = sample.to(X_cond.device)
        else:
            moments = self.moment_model(X_cond, mask)
            mean = moments[0]
            std = torch.exp(moments[1])
            X_miss = (mean + torch.randn(ncopies, *X_cond.shape, device=X_cond.device) * std)**2
        X_imputed = X_cond * mask + X_miss * (1 - mask)
        if not return_all:
            return X_imputed
        else:
            return X_imputed, None

    import math

    def impute_sample_and_log_prob(self,
                                   X_cond: torch.Tensor,
                                   mask: torch.Tensor,
                                   ncopies: int = 10
                                   ) -> Tuple[torch.Tensor, torch.Tensor]:
        # X_cond, mask: shape (batch, dim)
        moments = self.moment_model(X_cond, mask)
        mean = moments[0]  # (batch, dim), μ_{nj}
        log_std = moments[1]  # (batch, dim), log σ_{nj}
        std = torch.exp(log_std)

        # ---- 1) sample Z, Y, X (squared normal) ----
        z_sample = torch.randn(ncopies, *X_cond.shape, device=X_cond.device)  # (L, batch, dim)
        Y_miss = mean.unsqueeze(0) + z_sample * std.unsqueeze(0)  # (L, batch, dim)
        X_miss = Y_miss ** 2  # (L, batch, dim)

        # 合并观测 & 缺失
        X_imputed = (
                X_cond.unsqueeze(0) * mask.unsqueeze(0)
                + X_miss * (1 - mask.unsqueeze(0))
        )

        # ---- 2) compute log q_phi(X_miss | X_cond) on missing dims ----
        miss_mask = (1 - mask).unsqueeze(0)  # (1, batch, dim)
        X_safe = torch.clamp(X_miss, min=1e-12)  # avoid log(0)
        Y_abs = torch.sqrt(X_safe)  # = sqrt(x)

        inv_var = torch.exp(-2.0 * log_std).unsqueeze(0)  # (1, batch, dim)

        # A = - ( (sqrt(x) - μ)^2 / (2 σ^2) )
        A = -0.5 * (Y_abs - mean.unsqueeze(0)) ** 2 * inv_var
        # B = - ( (sqrt(x) + μ)^2 / (2 σ^2) )
        B = -0.5 * (Y_abs + mean.unsqueeze(0)) ** 2 * inv_var

        # log(e^A + e^B)
        log_exp_sum = torch.logaddexp(A, B)

        # per-dimension log-density (minus the constant -0.5 log(2π))
        per_dim = (
                log_exp_sum
                - log_std.unsqueeze(0)  # -log σ
                - math.log(2.0)  # -log 2
                - 0.5 * torch.log(X_safe)  # -0.5 log x
        )

        # sum over missing dimensions
        main = torch.sum(per_dim * miss_mask, dim=-1)  # (L, batch)

        miss_dims = torch.sum(miss_mask, dim=-1)  # (1, batch)
        const = -0.5 * math.log(2.0 * math.pi) * miss_dims  # (1, batch)

        x_log_prob = main + const  # (L, batch)

        return X_imputed, x_log_prob


class VariationalConstantSquaredNormal(VariationalSquaredNormalDensity):
    def __init__(self, dim, mean=None, std=None):
        nn.Module.__init__(self)
        if mean is None:
            mean = torch.zeros(dim)
        if std is None:
            std = torch.ones(dim)
        self.mean = nn.Parameter(mean)
        self.log_std = nn.Parameter(torch.log(std))

    def moment_model(self, X_cond, mask):
        return torch.stack([self.mean*(1-mask), self.log_std*(1-mask)], dim=0)
