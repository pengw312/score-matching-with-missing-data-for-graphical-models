import os

import numpy as np
import torch
from PIL.ImageChops import offset
from torch import nn
import rpy2.robjects as ro
from rpy2.robjects import conversion, numpy2ri



def make_block_sqr_K (num_blocks, block_size, prob_connected, val_interval=(0.5,1)):
    """
    num_blocks (int): number of independent blocks
    block_size (int): number of variables per block
    prob_connected (float): control the sparcity. prob_connected = Pr(Kij!=0)
    val_interval (tuple): range of edge weights, e.g.Kij~uniform(val_interval)
    In SQR，we only require a copositivity constraint in K （AISTATS 2016, §3.2）
    if a matrix is symmetric and all its elements are nonnegative, then it is necessarily copositive
    keeping the off-diagonal entries Kij in the range 0.4-0.9 is the most numerically stable choice
    large Kij causes gradient explosion and numerical instability
    """
    if val_interval[0] > val_interval[1]:
        raise ValueError("The low ")

    if val_interval[0] > 1 or val_interval[0] <0 or val_interval[1]>1 or val_interval[1]<0:
        raise ValueError("")

    dim = num_blocks*block_size
    K = torch.zeros(dim,dim)
    for i in range(num_blocks):
     #generate 0/1 metric for each block"
     nonzeros = (torch.rand(block_size,block_size)<prob_connected).float()
     #generate real value
     values = nonzeros*(val_interval[0]+torch.rand_like(nonzeros)*(val_interval[1]-val_interval[0]))
     #print(values)
     values = torch.tril(values) + torch.tril(values).T
     K[i*block_size:(i+1)*block_size, i*block_size:(i+1)*block_size] = values

    K.fill_diagonal_(1.0)
    #print(K)
    return K

#make_block_sqr_K(2,2,0.5,(0.5,0.9))

def generate_full_SQR_dataset(make_K_func, make_K_args = None, n_samples = 100, seed=123, eta=None, save_dir='/Users/vv/Desktop/master thesis/Score Matching with Missing Data for Graphical Models/simulated_data/SQR'):
    """
    Generate and save SQR data using genscore
    Automatically creates subfolder by K-function name and parameters setting
    """
    #transfer save_dir into absolute path
    save_dir = os.path.abspath(save_dir)
    #K
    if make_K_args is None:
        make_K_args = {}

    K = make_K_func(**make_K_args)

    if not isinstance(K, torch.Tensor):
      raise TypeError("K not return a torch.Tensor")
    func_name = make_K_func.__name__
    func_dir = os.path.join(save_dir,func_name)
    os.makedirs(func_dir, exist_ok=True)

    #generate file name
    arg_str = "_".join(f"{k}{v}" for k,v in make_K_args.items())
    filename = f"{arg_str}_n{n_samples}_seed{seed}.pt"
    file_path = os.path.join(func_dir, filename)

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
    torch.save({'K':K, 'eta':eta_tensor, 'X':X_tensor}, file_path)
    print(f"✅ Saved SQR dataset → {file_path}")
    print(f"   Shape of X: {X_tensor.shape}")
    return {'K': K, 'eta': eta_tensor, 'X': X_tensor, 'filepath': file_path}


"""
#generate data
make_K_args = {
        'num_blocks': 2,
        'block_size': 3,
        'prob_connected': 0.6,
        'val_interval': (0.4, 0.9)
    }


result = generate_SQR_dataset(
        make_K_func=make_block_sqr_K,
        make_K_args=make_K_args,
        n_samples=100,
        seed=42,
        eta=None,
        save_dir='/Users/vv/Desktop/master thesis/Score Matching with Missing Data for Graphical Models/simulated_data/SQR'
    )


"""

def make_sqr_planar_funcs(norm_vec: torch.Tensor, intercept: float):
    """
    norm_vec:a
    intercept:b

    """
    def planar_g(x: torch.Tensor):
        sqrt_x = torch.sqrt(torch.clamp(x, min=1e-8)) #√x
        return torch.clamp(sqrt_x @ norm_vec + intercept, 0.0, 1.0)
    #a√x+b

    def planar_boundary(x: torch.Tensor):
        return planar_g(x) > 0 #a√x+b >0

    def planar_g_mask(x: torch.Tensor, mask: torch.Tensor):
        all_obs = torch.min(mask, dim=-1)[0]
        return all_obs * planar_g(x) + (1 - all_obs) * torch.ones_like(x[..., 0])


    return (planar_g, planar_g_mask, planar_boundary)








