from abc import abstractmethod, ABC
import numpy as np
import torch
from torch import distributions as dists
from torch import nn
from typing import Literal, Tuple, Union
from types import MappingProxyType
from ..base import fc_nn
normal = dists.Normal(0, 1)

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



class VariationalLogNormalDensity(VariationalDensity):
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
        mahalanobis = (torch.log(X+ 1e-8) - mean) ** 2 * torch.exp(-2. * log_std)
        e = -0.5 * torch.sum((1-mask)*(mahalanobis), dim=-1)
        reg = torch.sum(-log_std*(1-mask), dim=-1)
        c = np.log(2 * np.pi) * miss_dims * -0.5
        d = torch.sum(-(1-mask)*(torch.log(X+ 1e-8)), dim=-1)
        return e + reg + c+ d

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
            X_miss = torch.exp(mean + torch.randn(ncopies, *X_cond.shape, device=X_cond.device) * std)
        X_imputed = X_cond * mask + X_miss * (1 - mask)
        if not return_all:
            return X_imputed
        else:
            return X_imputed, None

    def impute_sample_and_log_prob(self, X_cond: torch.Tensor, mask: torch.Tensor,
                                   ncopies=10) -> Tuple[torch.Tensor, torch.Tensor]:
        moments = self.moment_model(X_cond, mask)
        mean = moments[0]
        std = torch.exp(moments[1])
        z_sample = torch.randn(ncopies, *X_cond.shape, device=X_cond.device)
        z_sample_log_prob = normal.log_prob(z_sample)
        #x_log_prob = ((z_sample_log_prob - moments[1])*(1-mask)).sum(-1)-torch.sum((1-mask)*(mean + z_sample*std), dim=-1)

        x_log_prob = ((z_sample_log_prob - moments[1]- mean - z_sample * std) * (1 - mask)).sum(-1)


        X_miss = torch.exp(mean + z_sample * std)
        X_imputed = X_cond * mask + X_miss * (1 - mask)
        return X_imputed, x_log_prob



class VariationalConstantLogNormal(VariationalLogNormalDensity):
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


