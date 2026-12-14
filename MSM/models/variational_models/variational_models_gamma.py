from abc import abstractmethod, ABC
import numpy as np
import torch
from torch import distributions as dists
from torch import nn
from typing import Literal, Tuple, Union
from types import MappingProxyType

from torch.onnx.symbolic_opset11 import clamp

from ..base import fc_nn
normal = dists.Normal(0, 1)
from torch.special import gammaln # ln Gamma(alpha)
import torch.distributions as dists

class Imputer(ABC, nn.Module):
    @abstractmethod
    def __init__(self):
        nn.Module.__init__(self)

    @abstractmethod
    def impute_sample(self, X_cond, mask, ncopies, return_all=False) -> torch.Tensor:
        raise NotImplementedError

class VariationalDensity(Imputer):
    has_sample_and_log_prob = False

    def __init__(self):
        nn.Module.__init__(self)

    def log_prob(self, X, mask):
        return torch.log(self.forward(X, mask))

    def forward(self, X, mask):
        return torch.exp(self.log_prob(X, mask))

    @abstractmethod
    def impute_sample(self, X_cond, mask, ncopies, return_all=False) -> torch.Tensor:
        raise NotImplementedError

    def impute_sample_and_log_prob(self, X_cond, mask, ncopies) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class VariationalGammaDensity(VariationalDensity):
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
        miss_dims = torch.sum(1-mask, dim=-1)
        moments = self.moment_model(X, mask)
        mean = moments[0]
        log_std = moments[1]
        alpha = torch.exp(mean)
        beta = torch.exp(log_std)
        X = clamp(X,1e-8)
        term1 = alpha*log_std
        term2 = -torch.lgamma(alpha)
        term3=(alpha-1)*torch.log(X)
        term4=-beta*X
        log_p_elementwise = term1 + term2 + term3 + term4
        return torch.sum(log_p_elementwise * (1 - mask), dim=-1)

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
            alpha = torch.exp(mean)
            beta = std

            # Create distribution object
            gamma_dist = dists.Gamma(alpha, beta)
            # rsample provides pathwise gradients (reparameterization)
            X_miss = gamma_dist.rsample(sample_shape=torch.Size([ncopies]))

            # Handle 3D broadcasting: (ncopies, Batch, Dim)
        X_imputed = X_cond.unsqueeze(0) * mask.unsqueeze(0) + X_miss * (1 - mask).unsqueeze(0)

        return X_imputed if not return_all else (X_imputed, None)


def impute_sample_and_log_prob(self, X_cond: torch.Tensor, mask: torch.Tensor,
                                   ncopies=10) -> Tuple[torch.Tensor, torch.Tensor]:
        moments = self.moment_model(X_cond, mask)
        mean = moments[0]
        std = torch.exp(moments[1])
        alpha = torch.exp(mean)
        beta = std

        gamma_dist = dists.Gamma(alpha, beta)
        X_miss = gamma_dist.rsample(sample_shape=torch.Size([ncopies]))

        # Calculate log_prob directly using the distribution object
        # This handles the Gamma PDF math internally
        log_px = gamma_dist.log_prob(X_miss)

        x_log_prob = torch.sum(log_px * (1 - mask).unsqueeze(0), dim=-1)
        X_imputed = X_cond.unsqueeze(0) * mask.unsqueeze(0) + X_miss * (1 - mask).unsqueeze(0)

        return X_imputed, x_log_prob


class VariationalConstantGamma(VariationalGammaDensity):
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










