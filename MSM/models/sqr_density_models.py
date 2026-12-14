
from abc import abstractmethod
import torch
from torch import nn
from torch.autograd import grad
from typing import Union

from .base import fc_nn

class UDensity(nn.Module):
    # Set-up way to check that at least one of udensity and ldensity is implemented
    # def __init_subclass__(cls, **kwargs):
    #     super().__init_subclass__(**kwargs)
    #     if (not any('ldensity' in B.__dict__ for B in cls.__mro__)
    #             and not any('foward' in B.__dict__ for B in cls.__mro__)):
    #         raise TypeError(f"Can't instantiate class {cls.__name__} without defining 'ldensity' or 'forward'")
    #     if not any("__init__" in B.__dict__ for B in cls.__mro__):
    #         raise TypeError(f"Can't instantiate class {cls.__name__} without defining '__init__'")

    @abstractmethod
    def __init__(self):
        nn.Module.__init__(self)

    def log_prob(self, X: torch.Tensor) -> torch.Tensor:
        return torch.log(self.forward(X))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_prob(X))

    def score(self, X: torch.Tensor, require_grad=True) -> torch.Tensor:
        X.requires_grad_(True)
        ldensity = self.log_prob(X)
        grad_density = grad(torch.sum(ldensity), X, create_graph=require_grad)
        return grad_density[0]


class MargUDensity(UDensity):
    @abstractmethod
    def generate_conditional(self, X: torch.Tensor, ind, neg_ind):
        pass

    def marg_log_prob(self, X: torch.Tensor, ind, neg_ind):
        return torch.log(self.marg_density(X, ind, neg_ind))

    def marg_density(self, X: torch.Tensor, ind, neg_ind):
        return torch.exp(self.marg_log_prob(X, ind, neg_ind))

class SQRDensity(MargUDensity):
    def __init__(self, dim=None, mean: Union[torch.Tensor, None] = None,
                 Precision: Union[torch.Tensor, None] = None, normalised=False,
                 boundary_func=None):
        nn.Module.__init__(self)
        if dim is None and (mean is None or Precision is None):
            raise ValueError("Precision and mean must be provided if dim is not")
        dim = dim if dim is not None else mean.shape[0]
        # Set up default values
        V_sqrt = torch.randn(dim, dim)
        Precision = torch.inverse(V_sqrt.T @ V_sqrt) if Precision is None else Precision
        mean = torch.randn(dim) if mean is None else mean
        # Set up parameters
        self.mean = nn.Parameter(mean.detach().clone())
        self.Precision = nn.Parameter(Precision.detach().clone())

        self.normalised = normalised
        self.boundary_func = boundary_func

    def log_prob(self, X: torch.Tensor) -> torch.Tensor:
        eps = 0.2
        sqrt_x = torch.sqrt(torch.clamp(X, min=eps))

        mahalanobis = -torch.sum((sqrt_x @ self.Precision) * sqrt_x, dim=-1)+  torch.sum(self.mean * sqrt_x, dim=-1)-2.0*torch.sum(sqrt_x,dim=-1)
        if self.boundary_func is None:
            return mahalanobis
        else:
            # If boundary function set all points outside boundary to -inf
            boundary_val = self.boundary_func(X)
            return torch.where(boundary_val, mahalanobis, -torch.inf)

    def generate_conditional(self, X: torch.Tensor, ind, neg_ind):
        raise NotImplementedError("Conditional generation is not analytically available for SQR models.")

    def marg_ldensity(self, X: torch.Tensor, ind, neg_ind):
        raise NotImplementedError("Marginal density is not analytically available for SQR models.")

class SQRSpecialParam(SQRDensity):
    @abstractmethod
    def __init__(self):
        nn.Module.__init__(self)

    @abstractmethod
    def update_params(self):
        """Updates dowsntream parameters to be used in actual calculations.
        """
        pass

    def log_prob(self, X: torch.Tensor) -> torch.Tensor:
        self.update_params()
        return super().log_prob(X)

    def generate_conditional(self, X: torch.Tensor, ind, neg_ind):
        self.update_params()
        return super().generate_conditional(X, ind, neg_ind)

    def marg_ldensity(self, X: torch.Tensor, ind, neg_ind):
        self.update_params()
        return super().marg_ldensity(X, ind, neg_ind)

class SQRSymDensity(SQRSpecialParam):
    def __init__(self, dim=None, mean: Union[torch.Tensor, None] = None,
                 Precision: Union[torch.Tensor, None] = None, normalised=False, boundary_func=None):
        nn.Module.__init__(self)
        if dim is None and (mean is None or Precision is None):
            raise ValueError("Precision and mean must be provided if dim is not")
        dim = dim if dim is not None else mean.shape[0]
        mean = torch.randn(dim) if mean is None else mean
        V_sqrt = torch.randn(dim, dim)
        Precision = torch.inverse(V_sqrt.T @ V_sqrt) if Precision is None else Precision
        self.dim = mean.shape[0]
        self.prec_ind = torch.tril_indices(dim, dim, offset=-1)

        # # ############# Old Method #############
        # # Set up precision as diagonal and off-diagonal
        # off_diag_d = int(dim*(dim-1)/2)
        # prec_diag = torch.randn(dim) if Precision is None else Precision.diag()

        # Init parameters
        self.mean = nn.Parameter(mean.detach().clone())
        self.prec_off = nn.Parameter(Precision[self.prec_ind[0], self.prec_ind[1]].detach().clone())
        self.prec_diag = nn.Parameter(torch.sqrt(torch.diagonal(Precision.detach().clone())))
        self.register_buffer("Precision", Precision)
        self.normalised = normalised
        self.boundary_func = boundary_func

    def update_params(self):
        # Set diagonal
        self.Precision = torch.diag_embed(self.prec_diag**2)
        # Set off-diagonals
        self.Precision[self.prec_ind[0], self.prec_ind[1]] = self.prec_off
        self.Precision[self.prec_ind[1], self.prec_ind[0]] = self.prec_off

