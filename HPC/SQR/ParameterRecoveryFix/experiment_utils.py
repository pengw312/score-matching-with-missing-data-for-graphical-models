import numpy as np
import torch
from rpy2 import robjects as ro
from rpy2.robjects import numpy2ri, conversion
from torch.nn import functional as F

def make_prec(num_blocks, block_size, prob_connected, min_eval, val_interval=(0.5, 1)):
    if val_interval[0] > val_interval[1]:
        raise ValueError("Interval must be lower bound then upper bound, both in [0,1].")
    dim = block_size * num_blocks

    prec = torch.zeros(dim, dim)
    for i in range(num_blocks):
        # Get non zero entries
        nonzeros = (torch.rand((block_size, block_size)) < prob_connected).float()
        # Uniformly sample non-zero entries on [val_interval[0],val_interval[1]]
        values = nonzeros * (
            (val_interval[1]-val_interval[0]) * torch.rand_like(nonzeros) + val_interval[0])
        # Take upper triagle as both for symmetry.
        values = torch.tril(values) + torch.tril(values).T
        # Add to precision matrix
        prec[i * block_size: (i + 1) * block_size, :][
            :, i * block_size: (i + 1) * block_size
        ] = values

    # Change diagonals to 0 and then calculate value to give min eval 0.1
    prec = prec * (1 - torch.eye(dim))
    diagonal_val = -1 * torch.linalg.eigvalsh(prec).min() + min_eval
    prec = prec + diagonal_val * torch.eye(dim)
    return prec


def make_star_prec(dim, prob_connected, val_interval=(0.7, 1)):
    if val_interval[0] > val_interval[1]:
        raise ValueError("Interval must be lower bound then upper bound, both in [0, 1].")
    prec = torch.eye(dim)
    max_offdiag = np.sqrt(1/(dim-1))
    nonzeros = torch.bernoulli(torch.ones(dim-1)*prob_connected)
    # Uniformly sample on [val_interval[0]*max_offdiag, val_interval[1]*max_offdiag]
    values = nonzeros*max_offdiag*((torch.rand(dim-1)*(val_interval[1]-val_interval[0]))+val_interval[0])
    prec[1:, 0] = values.detach().clone()
    prec[0, 1:] = values.detach().clone()
    return prec


def make_multistar_prec(dim, prob_connected, min_eval, val_interval=(0.7, 1), num_stars=1):
    if val_interval[0] > val_interval[1]:
        raise ValueError("Interval must be lower bound then upper bound, both in [0, 1].")
    prec = torch.eye(dim)
    max_offdiag = np.sqrt(1/(dim-1))
    centres = torch.randperm(dim)[:num_stars]

    nonzeros = torch.bernoulli(torch.ones(centres.shape[0], dim)*prob_connected)
    # Uniformly sample on [val_interval[0], val_interval[1]]
    values = nonzeros*max_offdiag*(
        (torch.rand(centres.shape[0], dim)*(val_interval[1]-val_interval[0]))+val_interval[0])
    prec[centres, :] = torch.maximum(prec[centres, :], values.detach().clone())
    prec[:, centres] = torch.maximum(prec[:, centres], values.detach().clone().t())
    prec[centres, centres] = 1

    return prec


def make_multistar_fixed_prec(dim, prob_connected, min_eval, val=0.7, num_stars=1):
    prec = torch.eye(dim)
    centres = torch.arange(num_stars).int()

    nonzeros = torch.bernoulli(torch.ones(centres.shape[0], dim)*prob_connected)
    # Uniformly sample on [val_interval[0], val_interval[1]]
    values = nonzeros*val
    prec[centres, :] = torch.maximum(prec[centres, :], values.detach().clone())
    prec[:, centres] = torch.maximum(prec[:, centres], values.detach().clone().t())
    prec[centres, centres] = 1

    # Change diagonals to 0 and then calculate value to give min eval 0.1
    prec = prec * (1 - torch.eye(dim))
    diagonal_val = -1 * torch.linalg.eigvalsh(prec).min() + min_eval
    prec = prec + diagonal_val * torch.eye(dim)
    return prec


def tpr(true_adj: torch.Tensor, est_adj: torch.Tensor):
    # Filter out diagonal
    true_adj = true_adj[..., ~torch.eye(true_adj.shape[-1]).bool()]
    est_adj = est_adj[..., ~torch.eye(est_adj.shape[-1]).bool()]
    # Calculate TPR
    return torch.sum((est_adj == 1) & (true_adj == 1), dim=-1) / torch.sum(
        true_adj == 1, dim=-1
    )


def fpr(true_adj: torch.Tensor, est_adj: torch.Tensor):
    # Filter out diagonal
    true_adj = true_adj[..., ~torch.eye(true_adj.shape[-1]).bool()]
    est_adj = est_adj[..., ~torch.eye(est_adj.shape[-1]).bool()]
    # Calculate FPR
    return torch.sum((est_adj == 1) & (true_adj == 0), dim=-1) / torch.sum(
        true_adj == 0, dim=-1
    )


def roc(true_adj: torch.Tensor, est_prec: torch.Tensor):
    # Remove diagonal elements
    true_adj = true_adj[..., ~torch.eye(true_adj.shape[-1]).bool()]
    est_prec = est_prec[..., ~torch.eye(est_prec.shape[-1]).bool()]

    values, indices = torch.sort(est_prec, descending=True)
    # Sort in increasing order
    true_adj = true_adj[indices]
    tpr = torch.cumsum(true_adj == 1, -1)/torch.sum(true_adj, -1, keepdim=True)
    fpr = torch.cumsum(true_adj == 0, -1)/torch.sum(1-true_adj, -1, keepdim=True)
    return tpr, fpr


def AUC(tprs, fprs):
    return torch.trapz(tprs, fprs, dim=-1)


def make_planar_funcs(norm_vec: torch.Tensor, intercept: float):
    """Creates planar g functions

    Args:
        norm_vec (torch.Tensor): Vector perp to hyperplane
        intercept (float): intercept.

    Returns:
        (planar_g, planar_g_mask, planar_boundary)
    """
    def planar_g(x: torch.Tensor):
        return torch.clamp(x @ norm_vec + intercept, 0.0, 1.0)

    def planar_boundary(x: torch.Tensor):
        return planar_g(x) > 0

    def planar_g_mask(x: torch.tensor, mask: torch.tensor):
        "Returns g is every coordinate is 1 otherwise returns 0"
        all_obs = torch.min(mask, dim=-1)[0]
        return all_obs * planar_g(x) + (1 - all_obs) * torch.ones_like(x[..., 0])

    return (planar_g, planar_g_mask, planar_boundary)


from rpy2.robjects.conversion import localconverter

def sqr_sample_x(K, n_samples, seed=123, eta=None):
    if not isinstance(K, torch.Tensor):
        raise TypeError("K must be a torch.Tensor")

    K_np = K.detach().cpu().numpy()
    dim = K_np.shape[0]

    if eta is None:
        eta_np = np.zeros(dim, dtype=float)
    else:
        if isinstance(eta, torch.Tensor):
            eta_np = eta.detach().cpu().numpy().astype(float)
        else:
            eta_np = np.asarray(eta, dtype=float)
        if eta_np.shape[0] != dim:
            raise ValueError("Dimension of eta does not match K")

    ro.r('library(genscore)')
    ro.r(f'set.seed({seed})')
    gen_func = ro.r['gen']

    # 关键：用 default_converter + numpy2ri，一次性处理 numpy → R
    with localconverter(ro.default_converter + numpy2ri.converter):
        domain = ro.r(f"make_domain('R+', p = {dim})")
        X_r = gen_func(
            n_samples,
            "ab_1/2_1/2",
            False,
            eta_np,     # 直接传 numpy，让 converter 处理
            K_np,       # 直接传 numpy，让 converter 处理
            domain,
            finite_infinity=1e6
        )
        X_np = np.asarray(X_r)

    return torch.from_numpy(X_np).float()


def my_g_weights(x, max_val=1):
    return F.hardtanh(x, min_val=0, max_val=max_val)/max_val


def orthant_boundary(x: torch.Tensor):
    # x: (..., dim)
    return (x > 0).all(dim=-1)

'''
def sqr_sample_x(K, n_samples = 10, seed=123, eta=None):
    """
    Generate and save SQR data using genscore
    Automatically creates subfolder by K-function name and parameters setting
    """
    #transfer save_dir into absolute path
    #save_dir = os.path.abspath(save_dir)
    #K
    #if make_K_args is None:
       # make_K_args = {}

    #K = make_K_func(**make_K_args)

    if not isinstance(K, torch.Tensor):
      raise TypeError("K not return a torch.Tensor")
    #func_name = make_K_func.__name__
    #func_dir = os.path.join(save_dir,func_name)
    #os.makedirs(func_dir, exist_ok=True)

    #generate file name
    #arg_str = "_".join(f"{k}{v}" for k,v in make_K_args.items())
    #filename = f"{arg_str}_n{n_samples}_seed{seed}.pt"
    #file_path = os.path.join(func_dir, filename)

    #use R genscore to generate SQR data
    ro.r('install.packages("genscore", repos="http://cran.us.r-project.org")')
    ro.r('library(genscore)')
    ro.r(f'set.seed({seed})')

    #R cannot recognize Pytorch tensor, so we need transfer Pytorch object into numpy
    K_np = K.numpy()
    #transfer numpy into R matrix
    dim = K_np.shape[0]
    with conversion.localconverter(numpy2ri.converter):
        K_r = ro.r.matrix(K_np, nrow=K_np.shape[0], ncol=K_np.shape[1])
    # eta
    if eta is None:
        eta_np = np.zeros(dim)
    else:
        eta_np = np.array(eta, dtype=float)
        if eta_np.shape[0] != dim:
            raise ValueError("dim doesnt match")
    with conversion.localconverter(numpy2ri.converter):
     eta_r = ro.FloatVector(eta_np.tolist())

    #define non-negative domain
    ro.r(f"domain <- make_domain('R+', {dim})")
    #use gen() to sample
    gen_func = ro.r['gen']
    with conversion.localconverter(numpy2ri.converter):
        X_r = gen_func(
          n_samples,
         "ab_1/2_1/2",
          False,
          eta_r,
          K_r,
          ro.r("domain"),
          finite_infinity=ro.FloatVector([1e6])
       )
    #transfer R matrix into numpy and torch
    X_np = np.array(X_r)
    X_tensor = torch.from_numpy(X_np).float()
    eta_tensor = torch.from_numpy(eta_np)

    #save as .pt file
    #print("X_np:",X_np)
    #print("X_tensor:",X_tensor)
    #print("eta_tensor:",eta_tensor)
    #print(f"   Shape of X: {X_tensor.shape}")

    return X_tensor

#K = torch.tensor([[1.0, 0.3],
#                  [0.3, 1.5]], dtype=torch.float32)

#eta = torch.tensor([0.2, -0.1], dtype=torch.float32)

#sqr_sample_x(K=K,n_samples = 10, seed=123, eta=eta)
'''