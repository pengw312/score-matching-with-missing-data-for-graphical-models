import torch
from torch import distributions as dists
from tqdm import tqdm
import sys, os
from MSM.utils import Prox_SGD
from MSM.models.variational_models.variational_models_trunc  import VariationalTruncConstantNormal
from MSM.models import density_models as models
import MSM.runners as runners
from experiment_utils import make_block_sqr_K, generate_full_SQR_dataset
make_K_args = {
        'num_blocks': 2,
        'block_size': 3,
        'prob_connected': 0.6,
        'val_interval': (0.4, 0.9)
    }


result = generate_full_SQR_dataset(
        make_K_func=make_block_sqr_K,
        make_K_args=make_K_args,
        n_samples=100,
        seed=42,
        eta=None,
        save_dir='/Users/vv/Desktop/master thesis/Score Matching with Missing Data for Graphical Models/simulated_data/SQR'
    )

X_full = result["X"]
K_true = result["K"]
dim = K_true.shape[0]
#print(X_full)
#print(K_true)

miss_prob = 0.3
mask = torch.bernoulli(torch.ones_like(X_full)*(1 - miss_prob))
X_missing = X_full*mask

#print(X_missing)
#print("actual missing percentage", (X_missing == 0).float().mean().item())
q_theta = models.SQRSymDensity(
        dim=dim,
        eta=torch.zeros(dim),
        K_init=torch.eye(dim)
)

p_phi = VariationalTruncConstantNormal(
    dim=dim,
    lowers=torch.zeros(dim),
    uppers=None,
)

theta_optimizer = Prox_SGD(
    [
        {"params": [q_theta.K_diag], "l1_reg": 0},
        {"params": [q_theta.K_off], "l1_reg": 0.02},
    ],
    lr=0.1,
)

runner = runners.VariationalScoreMatchingRunner(q_theta, p_phi, theta_optimizer)
runner.init_dataset(X_missing, mask)
runner.train(nepochs=1000)