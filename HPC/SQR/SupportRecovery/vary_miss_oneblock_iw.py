import torch
from torch import distributions as dists
from tqdm import tqdm
import sys
import os
from experiment_utils import make_prec, tpr, fpr, roc, AUC, make_planar_funcs

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from MSM.models import sqr_density_models as models  # noqa: E402
from MSM.models import variational_models as var_models  # noqa: E402
import MSM.runners as runners  # noqa: E402
from MSM.utils import NaNModel, Prox_SGD  # noqa: E402
from experiment_utils import sqr_sample_x

save_path = os.path.join(
    os.path.pardir,
    os.path.pardir,
    os.path.pardir,
    "simulated_data",
    "SQR",
    "SupportRecovery",
    "IW",
    "OneBlock"
    "PositiveNormal",
    "10dim"
)

os.makedirs(save_path, exist_ok=True)
nrep = int(sys.argv[1])
miss_iter = int(sys.argv[2])
miss_probs = torch.arange(0.1, 0.91, step=0.1)

num_blocks = 1
block_size = 10
dim = num_blocks * block_size
prob_connected = 0.5
min_eval = 0.1
sample_size = 1000
miss_prob = miss_probs[miss_iter].item()

training_args = {
    "nepochs": 1000,
    "niters": 500,
    "snapshot_freq": 10,
    "min_loss_val": -1e6,
    "true_loss": False,
}

l1_regs = torch.logspace(-1, -4, 101)
niters = torch.tensor([200] + [10] * 100).int()
threshold = 0.02

change_points = (torch.cumsum(niters, 0) / training_args["snapshot_freq"]).int()
new_stored_vals = {
    "TPR": [],
    "FPR": [],
    "TPR_abs": [],
    "FPR_abs": [],
    "AUC": [],
    "Prec_Dist": [],
    "Losses": [],
}
new_stored_vals["Change_Points"] = change_points
# precs = {"True_Precs": [], "Est_Precs": []}

for i in range(nrep):
    # Make distribution
    prec = make_prec(num_blocks, block_size, prob_connected, min_eval)
    #print(prec)
    true_adj = (torch.abs(prec) > 0).int()
    #print(true_adj)
    cov = torch.linalg.inv(prec)
    mean = torch.zeros(dim)
    #untrunc_dist = dists.MultivariateNormal(mean, cov)

    # Make boundary
    #norm_vec = torch.randn(dim) / torch.linalg.vector_norm(torch.randn(dim))
    v = torch.ones(dim)
    norm_vec = v / v.norm()
    #intercept = -torch.quantile(
    #    untrunc_dist.sample((1000,)) @ norm_vec, q=torch.tensor(0.2)
    #).item()

    intercept = 0.0

    planar_g, planar_g_mask, planar_boundary = make_planar_funcs(norm_vec, intercept)
    #print(planar_g)
    #print(planar_g_mask)
    #print(planar_boundary)

    # Generate data
    #X_untrunc = untrunc_dist.sample((2 * sample_size,))
    #sample_size_int = sample_size.item()
    # print("sample_size:", type(sample_size))
    X_untrunc = sqr_sample_x(K=cov, n_samples=sample_size * 2, eta=mean)
    #print(X_untrunc)
    X = X_untrunc[planar_g(X_untrunc) > 0][:sample_size]
    #print(X)
    if X.shape[0] < sample_size:
        raise ValueError("Not enough samples")

    # Create mask
    mask = torch.bernoulli(torch.ones_like(X) * (1 - miss_prob))
    X_corrupted = X * mask
    #print(X_corrupted)

    full_stored_vals = {"Losses": [], "q_State_dicts": []}
    # Set up models
    q_theta = models.SQRSymDensity(
        dim=dim,
        mean=torch.zeros(dim),
        Precision=torch.eye(dim),
        boundary_func=planar_boundary,
    )
    fixed_phi = var_models.VariationalPositiveTruncatedConstantNormal(
        dim=dim, mean=torch.zeros(dim), std=0.1 * torch.ones(dim))
    # Set up optimisers
    theta_optimizer = Prox_SGD(
        [
            {"params": [q_theta.prec_diag], "l1_reg": 0},
            {"params": [q_theta.prec_off], "l1_reg": 0.02},
        ],
        lr=0.005,
    )
    runner = runners.TruncatedIWScoreMatchingRunner(
        q_theta,
        fixed_phi,
        theta_optimizer,
        planar_g_mask,
        elementwise_trunc=False,
        ncopies=25,
    )
    runner.init_dataset(X_corrupted, mask, batch_size=100)
    runner.set_grad_opts(control_method="clip", max_norm=0.5, norm_type=2)
    for i, l1_reg in tqdm(enumerate(l1_regs)):
        # Update optimiser
        theta_optimizer.param_groups[1]["l1_reg"] = l1_reg.item()
        # Update training args
        training_args["niters"] = niters[i].item()
        try:
            runner.train(**training_args)
        except NaNModel:
            print("Nan model")
        except IndexError:
            print("Index Error")

        for key, val in runner.stored_vals.items():
            # Add stored vals from this run to all stored_vals
            full_stored_vals[key] += val

    est_precs = torch.stack(
        [state_dict["Precision"] for state_dict in full_stored_vals["q_State_dicts"]]
    )
    est_adjs_abs = (torch.abs(est_precs) > threshold).int()
    est_adjs = (est_precs > threshold).int()
    prec_dists = torch.linalg.matrix_norm(est_precs - prec, dim=(1, 2))
    fprs = fpr(true_adj, est_adjs)
    tprs = tpr(true_adj, est_adjs)
    fprs_abs = fpr(true_adj, est_adjs_abs)
    tprs_abs = tpr(true_adj, est_adjs_abs)
    aucs = AUC(*roc(true_adj, est_precs))

    # precs["True_Precs"].append(prec)
    # precs["Est_Precs"].append(est_precs[change_points - 1])
    new_stored_vals["TPR"].append(tprs)
    new_stored_vals["FPR"].append(fprs)
    new_stored_vals["TPR_abs"].append(tprs_abs)
    new_stored_vals["FPR_abs"].append(fprs_abs)
    new_stored_vals["Prec_Dist"].append(prec_dists)
    new_stored_vals["AUC"].append(aucs)
    new_stored_vals["Losses"].append(full_stored_vals["Losses"])

    torch.save(new_stored_vals, os.path.join(save_path, f"iw_fullauc_repeat_missprob_{miss_prob:.1f}.pth"))
    # torch.save(
    #     precs, os.path.join(save_path, "iw_fullauc_repeat_prec_LARGE.pth")
    # )
