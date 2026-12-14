# -*- coding: utf-8 -*-

# =============================================================================
# InsuranceLoss（已缺失）+ Variational (BiLevelMarginal)
# 固定分位数 abs_q（默认 0.3）来确定阈值 tau_abs
# StARS：subsampling -> pi_hat(λ) -> Delta(λ) -> stable set
# Penalized objective：在 stable set 内选 obj = loss + λ * ||K_off||_1 最小的 λ，
# 并在该 λ 的所有 snapshots 里再选 obj 最小的 snapshot 作为最终模型
# =============================================================================

import os
import sys
import numpy as np
import torch
from tqdm import tqdm

# 把项目根目录加入 sys.path（保持你喜欢的写法）
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from MSM.models import sqr_density_models as models  # noqa: E402
from MSM.models import variational_models as var_models  # noqa: E402
import MSM.runners as runners  # noqa: E402
from MSM.utils import NaNModel, Prox_SGD, convert_state_dicts  # noqa: E402


# =============================================================================
# Small helpers (avoid using MSM.utils.reg_gridsearch because it passes nepochs=...)
# =============================================================================
def extrapolate(x, y, log=False):
    if log:
        x = np.log10(x)
        y = np.log10(y)
    newx = 2 * x - y
    if log:
        newx = 10 ** newx
    return newx


def reg_gridsearch_epochs(
    runner,
    density_range,
    abs_density_range,
    start_range,
    steps,
    threshold,
    abs_threshold,
    iter_per_step=10,
    burn_in=200,
    max_recur=5,
    log=True,
):
    """
    A drop-in replacement of MSM.utils.reg_gridsearch but calls runner.train(epochs=..., niters=...)
    instead of (nepochs=...) to be compatible with bilevel runners.
    """
    lower_ind = torch.tril_indices(
        row=runner.q_theta.Precision.shape[0],
        col=runner.q_theta.Precision.shape[1],
        offset=-1,
    )

    # Re-order so larger -> smaller
    if start_range[0] < start_range[1]:
        currentrange = (start_range[1], start_range[0])
    else:
        currentrange = start_range

    print(f"Starting range: {currentrange}")
    niters = torch.tensor([burn_in] + [iter_per_step] * (steps - 1)).int()

    for _ in range(max_recur):
        if log:
            l1_regs = torch.logspace(
                np.log10(max(currentrange[0], 1e-12)),
                np.log10(max(currentrange[1], 1e-12)),
                steps=steps,
            )
        else:
            l1_regs = torch.linspace(currentrange[0], currentrange[1], steps=steps)

        stored_vals = []
        abs_stored_vals = []

        for j, l1_reg in enumerate(l1_regs):
            runner.q_theta_opt.param_groups[1]["l1_reg"] = float(l1_reg.item())

            # IMPORTANT: bilevel runner uses epochs, not nepochs.
            runner.train(
                epochs=10_000,
                niters=int(niters[j].item()),
                snapshot_freq=100,
                min_loss_val=-1e6,
            )

            lower_prec = runner.q_theta.Precision[lower_ind[0], lower_ind[1]]
            stored_vals.append(torch.mean((lower_prec > threshold).float()).item())
            abs_stored_vals.append(torch.mean((torch.abs(lower_prec) > abs_threshold).float()).item())

        stored_vals = torch.tensor(stored_vals)
        abs_stored_vals = torch.tensor(abs_stored_vals)

        # Update range
        if (stored_vals[0] > density_range[0]) or (abs_stored_vals[0] > abs_density_range[0]):
            l1_new_start = extrapolate(l1_regs[0].item(), l1_regs[(steps // 10) + 1].item(), log=log)
            print("Upper extrapolated")
        else:
            new_start = (
                torch.min(
                    torch.cat(
                        (
                            torch.nonzero(stored_vals > density_range[0]),
                            torch.nonzero(abs_stored_vals > abs_density_range[0]),
                        )
                    )
                ).item()
                - 1
            )
            new_start = max(new_start, 0)
            l1_new_start = l1_regs[new_start].item()

        if (stored_vals[-1] < density_range[1]) or (abs_stored_vals[-1] < abs_density_range[1]):
            l1_new_end = extrapolate(l1_regs[-1].item(), l1_regs[((9 * steps) // 10) - 1].item(), log=log)
            print("Lower extrapolated")
        else:
            new_end = (
                torch.max(
                    torch.cat(
                        (
                            torch.nonzero(stored_vals < density_range[1]),
                            torch.nonzero(abs_stored_vals < abs_density_range[1]),
                        )
                    )
                ).item()
                + 1
            )
            new_end = min(new_end, steps - 1)
            l1_new_end = l1_regs[new_end].item()

        currentrange = (l1_new_start, l1_new_end)
        print(f"New range: {currentrange}")

    return currentrange


def build_bilevel_runner(
    md,
    mk,
    dim,
    l1_reg_init: float,
    *,
    theta_lr: float = 0.1,
    phi_lr: float = 0.0038,
    n_phi_step: int = 10,
    n_theta_step: int = 1,
    do_iw: bool = False,   # variational bilevel 常用 do_iw=False
    ncopies: int = 10,
    inner_loss: str = "fisher",
    batch_size: int = 128,
    max_norm: float = 0.5,
    device=None,
):
    # ---- q_theta ----
    q_theta = models.SQRSymDensity(
        dim=dim,
        mean=torch.zeros(dim),
        Precision=torch.eye(dim),
    )

    # ---- p_phi: elementwise trunc to [0, +inf) ----
    lowers = torch.zeros(dim)
    uppers = torch.full((dim,), float("inf"))
    p_phi = var_models.VariationalMLPTruncConstVarNormal(
        dim=dim,
        boundary_func=None,
        lowers=lowers,
        uppers=uppers,
        separate_boundary=False,
        std_lb=0.1,
        sampling_factor=10,
        std_increase=0.1,
    )

    theta_optimizer = Prox_SGD(
        [
            {"params": [q_theta.prec_diag], "l1_reg": 0.0},
            {"params": [q_theta.prec_off], "l1_reg": float(l1_reg_init)},
        ],
        lr=theta_lr,
    )
    phi_optimizer = torch.optim.Adam(p_phi.parameters(), lr=phi_lr)

    runner = runners.BiLevelMarginal(
        q_theta,
        p_phi,
        theta_optimizer,
        phi_optimizer,
        n_phi_step=n_phi_step,
        n_theta_step=n_theta_step,
        do_iw=do_iw,
        ncopies=ncopies,
        inner_loss=inner_loss,
        device=device,
    )

    runner.init_dataset(md, mk, batch_size=batch_size, drop_last=True)

    runner.set_grad_opts("both", control_method="clip", max_norm=max_norm, norm_type=2)

    return runner, q_theta, p_phi, theta_optimizer, phi_optimizer


# =============================================================================
# Paths
# =============================================================================
data_path = os.path.join(
    os.pardir,
    os.pardir,
    "real_world_experiments",
    "InsuranceLossData",
    "sqrt_lr_lag10_tensor.pt",
)

save_path = os.path.join(
    os.pardir,
    os.pardir,
    "real_world_experiments",
    "Results",
    "insurance_loss",
    "StARS_Penalized_fixedq_variational",
)
os.makedirs(save_path, exist_ok=True)


# =============================================================================
# Command line args（保持 sys.argv 风格）
#
# 示例：
#   python insurance_stars_penalized_fixedq_variational.py 50 0 0.3 0.05 0.5
#
#   50   -> B：subsampling 次数
#   0    -> seed
#   0.3  -> abs_q：固定分位数
#   0.05 -> beta：StARS instability 阈值
#   0.5  -> subsample_frac：每次抽样比例
# =============================================================================
B = int(sys.argv[1]) if len(sys.argv) > 1 else 50
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
abs_q = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
beta = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
subsample_frac = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5

abs_q = max(0.0, min(abs_q, 1.0))
min_obs_dims = 1

torch.manual_seed(seed)
np.random.seed(seed)


# =============================================================================
# Load pt (dict: data + mask + meta)
# =============================================================================
obj = torch.load(data_path, weights_only=False, map_location="cpu")

data_tensor = obj["data"].float()
mask_tensor = obj["mask"].float()
lob_names = obj.get("lob_names", None)

missing_data = data_tensor * mask_tensor

n_all, dim = missing_data.shape

obs_per_row = mask_tensor.sum(dim=1)
keep = obs_per_row >= min_obs_dims
missing_data = missing_data[keep]
mask_tensor = mask_tensor[keep]
n, dim = missing_data.shape

print("Loaded:", data_path)
print("Original N =", n_all, "Kept N =", n, "dim =", dim)
print("Observed rate =", float(mask_tensor.mean().item()))

eye = torch.eye(dim)
lower = torch.tril_indices(dim, dim, offset=-1)


# =============================================================================
# Training hyperparams
# =============================================================================
# 这里沿用你“路径法”的核心设计：每个 lambda 只跑 niters[j] 次迭代，snapshot_freq=1
training_args = {
    "epochs": 10_000,       # 足够大即可；到 niters 会自动停
    "snapshot_freq": 1,
    "loss_avg_length": 100,
    "min_loss_val": -1e6,
    "true_loss": False,
    "verbose": False,
}

grid_steps = 60
niters = torch.tensor([200] + [10] * grid_steps).int()
change_points = (torch.cumsum(niters, 0) / training_args["snapshot_freq"]).int()
max_cp = int(change_points.max().item())


# =============================================================================
# Step2: Threshold calibration（固定分位数 abs_q -> thr / tau_abs）
# =============================================================================
print("\n=== Step2: threshold calibration (fixed quantile) [Variational BiLevel] ===")

temp_runner, q_theta_tmp, p_phi_tmp, theta_opt_tmp, phi_opt_tmp = build_bilevel_runner(
    missing_data,
    mask_tensor,
    dim,
    l1_reg_init=0.0,
    theta_lr=0.05,
    phi_lr=0.0038,
    n_phi_step=10,
    do_iw=False,
    ncopies=10,
    inner_loss="fisher",
    batch_size=128,
    max_norm=2.0,
)

# 只为了拿到一个“合理的 Precision”分布用于设阈值
temp_runner.train(
    epochs=2_000,
    niters=1_000,
    snapshot_freq=10,
    loss_avg_length=100,
    min_loss_val=-1e6,
    true_loss=False,
    verbose=False,
)

lower_diag = q_theta_tmp.Precision[lower[0], lower[1]].detach()

pos_vals = lower_diag[lower_diag > 0]
if pos_vals.numel() == 0:
    thr = torch.quantile(torch.abs(lower_diag), torch.tensor(abs_q)).item()
else:
    thr = torch.quantile(pos_vals, torch.tensor(abs_q)).item()

tau_abs = torch.quantile(torch.abs(lower_diag), torch.tensor(abs_q)).item()

print("Fixed abs_q =", abs_q)
print("  thr (non-abs, for density control) =", thr)
print("  tau_abs (abs threshold for adjacency) =", tau_abs)


# =============================================================================
# Step3: StARS (subsampling -> pi_hat(λ) -> Delta(λ) -> stable set)
# =============================================================================
print("\n=== Step3: StARS subsampling [Variational BiLevel] ===")

# 先找一段合适的 l1_reg 范围（用我们自己的 reg_gridsearch_epochs）
runner_gs, q_theta_gs, p_phi_gs, theta_opt_gs, phi_opt_gs = build_bilevel_runner(
    missing_data,
    mask_tensor,
    dim,
    l1_reg_init=1e-2,
    theta_lr=0.1,
    phi_lr=0.0038,
    n_phi_step=10,
    do_iw=False,
    ncopies=10,
    inner_loss="fisher",
    batch_size=128,
    max_norm=0.5,
)

levels = reg_gridsearch_epochs(
    runner_gs,
    density_range=(0.0, 0.3),
    abs_density_range=(0.0, 0.4),
    start_range=(1e-5, 1e-1),
    steps=80,
    threshold=thr,
    abs_threshold=tau_abs,
    iter_per_step=10,
    burn_in=200,
    max_recur=5,
    log=True,
)

l1_start, l1_end = float(levels[0]), float(levels[1])
l1_start = max(l1_start, 1e-12)
l1_end = max(l1_end, 1e-12)

l1_regs = torch.logspace(np.log10(l1_start), np.log10(l1_end), grid_steps + 1)
n_lambda = len(l1_regs)

print("l1 range:", l1_start, "to", l1_end, "| n_lambda =", n_lambda)

counts_abs = torch.zeros(n_lambda, dim, dim)
rng = np.random.default_rng(seed)
B_success = 0

for b in tqdm(range(B)):
    m = int(np.floor(subsample_frac * n))
    idx = rng.choice(n, size=m, replace=False)

    md_sub = missing_data[idx]
    mk_sub = mask_tensor[idx]

    runner, q_theta, p_phi, theta_optimizer, phi_optimizer = build_bilevel_runner(
        md_sub,
        mk_sub,
        dim,
        l1_reg_init=l1_regs[0].item(),
        theta_lr=0.1,
        phi_lr=0.0038,
        n_phi_step=10,
        do_iw=False,
        ncopies=10,
        inner_loss="fisher",
        batch_size=128,
        max_norm=0.5,
    )

    stored_vals_sub = {"Losses": [], "q_State_dicts": []}
    subsample_ok = True

    for j, l1_reg in enumerate(l1_regs):
        theta_optimizer.param_groups[1]["l1_reg"] = float(l1_reg.item())

        try:
            runner.train(
                epochs=training_args["epochs"],
                niters=int(niters[j].item()),
                snapshot_freq=training_args["snapshot_freq"],
                loss_avg_length=training_args["loss_avg_length"],
                min_loss_val=training_args["min_loss_val"],
                true_loss=training_args["true_loss"],
                verbose=training_args["verbose"],
            )
        except (NaNModel, IndexError) as e:
            print("\nSubsample", b, "failed at lambda", j, "->", repr(e))
            subsample_ok = False
            break

        # 丢掉 p_State_dicts（非常占内存）
        runner.stored_vals.pop("p_State_dicts", None)

        for key, val in runner.stored_vals.items():
            if key in stored_vals_sub:
                stored_vals_sub[key] += val

    if not subsample_ok:
        continue

    if len(stored_vals_sub["q_State_dicts"]) < max_cp:
        print("\nSubsample", b, "has insufficient snapshots:", len(stored_vals_sub["q_State_dicts"]), "<", max_cp)
        continue

    q_theta_params = convert_state_dicts(stored_vals_sub["q_State_dicts"])
    precs_all = torch.stack(q_theta_params["Precision"])  # [T, dim, dim]

    if precs_all.shape[0] < max_cp:
        print("\nSubsample", b, "precision snapshots insufficient:", precs_all.shape[0], "<", max_cp)
        continue

    precs_end = precs_all[change_points - 1]  # [n_lambda, dim, dim]

    for k in range(n_lambda):
        prec = precs_end[k]
        prec_off = prec * (1.0 - eye)
        A = (torch.abs(prec_off) > tau_abs)
        A = A | A.T
        counts_abs[k] += A.float()

    B_success += 1

if B_success == 0:
    raise RuntimeError("All subsamples failed. Try reducing n_phi_step/ncopies or lr/max_norm.")

if B_success < B:
    print("\nWARNING: only", B_success, "successful subsamples out of", B, "-> pi_hat uses B_success.")

pi_hat_abs = counts_abs / float(B_success)

pi_lower = pi_hat_abs[:, lower[0], lower[1]]
Delta = (4.0 / (dim * (dim - 1))) * torch.sum(pi_lower * (1.0 - pi_lower), dim=1)

stable_mask = Delta <= beta
stable_indices = torch.where(stable_mask)[0]

print("\nDelta(λ) =", Delta.detach().cpu().numpy())
print("beta =", beta)
print("stable_indices =", stable_indices.detach().cpu().numpy())

if stable_indices.numel() == 0:
    k_star = int(torch.argmin(Delta).item())
    stable_indices = torch.tensor([k_star], dtype=torch.long)
    print("WARNING: stable set empty -> fallback to argmin Delta =", k_star)


# =============================================================================
# Step4: Full-data path + penalized objective selection within stable set
# =============================================================================
print("\n=== Step4: full-data penalized objective selection (within stable set) ===")

runner_full, q_theta_full, p_phi_full, theta_opt_full, phi_opt_full = build_bilevel_runner(
    missing_data,
    mask_tensor,
    dim,
    l1_reg_init=l1_regs[0].item(),
    theta_lr=0.1,
    phi_lr=0.0038,
    n_phi_step=10,
    do_iw=False,
    ncopies=10,
    inner_loss="fisher",
    batch_size=128,
    max_norm=0.5,
)

full_stored_vals = {"Losses": [], "q_State_dicts": []}

for j, l1_reg in enumerate(l1_regs):
    theta_opt_full.param_groups[1]["l1_reg"] = float(l1_reg.item())

    try:
        runner_full.train(
            epochs=training_args["epochs"],
            niters=int(niters[j].item()),
            snapshot_freq=training_args["snapshot_freq"],
            loss_avg_length=training_args["loss_avg_length"],
            min_loss_val=training_args["min_loss_val"],
            true_loss=training_args["true_loss"],
            verbose=training_args["verbose"],
        )
    except (NaNModel, IndexError) as e:
        raise RuntimeError(f"FULL path failed at lambda {j}: {repr(e)}")

    runner_full.stored_vals.pop("p_State_dicts", None)

    for key, val in runner_full.stored_vals.items():
        if key in full_stored_vals:
            full_stored_vals[key] += val

if len(full_stored_vals["q_State_dicts"]) < max_cp:
    raise RuntimeError(f"FULL path has insufficient snapshots: {len(full_stored_vals['q_State_dicts'])} < {max_cp}")

q_theta_params = convert_state_dicts(full_stored_vals["q_State_dicts"])
full_precs_all = torch.stack(q_theta_params["Precision"])  # [T, dim, dim]
full_losses_all = torch.tensor(full_stored_vals["Losses"], dtype=torch.float32)  # [T]

if full_precs_all.shape[0] < max_cp:
    raise RuntimeError(f"FULL precision snapshots insufficient: {full_precs_all.shape[0]} < {max_cp}")

best_obj_per_lambda = torch.full((n_lambda,), float("inf"))
best_snap_per_lambda = torch.full((n_lambda,), -1, dtype=torch.long)

for k in range(n_lambda):
    start = 0 if k == 0 else int(change_points[k - 1].item())
    end = int(change_points[k].item())

    prec_block = full_precs_all[start:end]
    loss_block = full_losses_all[start:end]

    off_block = prec_block[:, lower[0], lower[1]]
    l1_off_block = torch.abs(off_block).sum(dim=1)

    obj_block = loss_block + float(l1_regs[k].item()) * l1_off_block

    finite = torch.isfinite(obj_block)
    if finite.any():
        obj_block2 = obj_block.clone()
        obj_block2[~finite] = float("inf")
        snap_local = int(torch.argmin(obj_block2).item())
        best_obj_per_lambda[k] = float(obj_block2[snap_local].item())
        best_snap_per_lambda[k] = start + snap_local

stable_obj = best_obj_per_lambda[stable_indices]
k_in_stable = int(torch.argmin(stable_obj).item())
k_best = int(stable_indices[k_in_stable].item())
t_best = int(best_snap_per_lambda[k_best].item())

print(
    "Chosen k_best =", k_best,
    "| l1_best =", float(l1_regs[k_best].item()),
    "| best_obj =", float(best_obj_per_lambda[k_best].item()),
    "| best_snapshot_index =", t_best,
)

best_state = full_stored_vals["q_State_dicts"][t_best]
q_theta_full.load_state_dict(best_state)
K_best = q_theta_full.Precision.detach().clone()

K_off = K_best * (1.0 - eye)
A_best = (torch.abs(K_off) > tau_abs)
A_best = A_best | A_best.T
A_best = A_best & (~torch.eye(dim, dtype=torch.bool))

num_edges = int(A_best[lower[0], lower[1]].sum().item())
print("Final ABS edges =", num_edges)


# =============================================================================
# Save results
# =============================================================================
out_file = os.path.join(
    save_path,
    f"insurance_StARS_penalized_fixedq_variational_B={B}_Bsucc={B_success}_beta={beta:.2f}_q={abs_q:.4f}"
    f"_frac={subsample_frac:.2f}_seed={seed}.pt"
)

result = {
    "data_path": data_path,
    "save_path": save_path,
    "n_all": n_all,
    "n_kept": n,
    "dim": dim,
    "lob_names": lob_names,
    "seed": seed,
    "B_target": B,
    "B_success": B_success,
    "beta": beta,
    "subsample_frac": subsample_frac,
    "min_obs_dims": min_obs_dims,
    "abs_q": abs_q,
    "thr_nonabs": thr,
    "tau_abs": tau_abs,
    "l1_start": l1_start,
    "l1_end": l1_end,
    "l1_regs": l1_regs,
    "pi_hat_abs": pi_hat_abs,
    "Delta": Delta,
    "stable_indices": stable_indices,
    "best_obj_per_lambda": best_obj_per_lambda,
    "best_snap_per_lambda": best_snap_per_lambda,
    "k_best": k_best,
    "l1_best": float(l1_regs[k_best].item()),
    "t_best": t_best,
    "K_best": K_best,
    "A_best_abs": A_best,
    "num_edges_abs": num_edges,
}

torch.save(result, out_file)
print("\nSaved:", os.path.abspath(out_file))


# =============================================================================
# Print top edges (按 k_best 对应的 pi_hat_abs 看概率最高的边)
# =============================================================================
pi_show = pi_hat_abs[k_best][lower[0], lower[1]]
topk = torch.topk(pi_show, k=min(15, pi_show.numel()))

print("\nTop stable edges at k_best (ABS pi_hat):")
for r in range(topk.values.numel()):
    e = int(topk.indices[r].item())
    i = int(lower[0][e].item())
    j = int(lower[1][e].item())
    p = float(topk.values[r].item())
    if lob_names is None:
        print(f"  ({i},{j})  pi={p:.3f}")
    else:
        print(f"  ({i},{j})  {lob_names[i]} -- {lob_names[j]}   pi={p:.3f}")


# =============================================================================
# ADDITIONAL OUTPUT: Detailed Edge Interpretation (English Version)
# =============================================================================
print("\n" + "=" * 85)
print("FINAL SPARSE MODEL INTERPRETATION (Structure Learning Results)")
print(f"Identified {num_edges} significant edges using Absolute Threshold (tau_abs) = {tau_abs:.4f}")
print("=" * 85)

if num_edges > 0:
    print(f"{'No.':<4} | {'Line of Business A':<22} | {'Line of Business B':<22} | {'P.Corr':<8} | {'Nature'}")
    print("-" * 85)

    edge_idx = 0
    for i in range(dim):
        for j in range(i):
            if A_best[i, j]:
                edge_idx += 1
                name_i = lob_names[i] if lob_names else f"LOB_{i}"
                name_j = lob_names[j] if lob_names else f"LOB_{j}"

                k_ij = K_best[i, j].item()
                k_ii = K_best[i, i].item()
                k_jj = K_best[j, j].item()
                p_corr = -k_ij / np.sqrt(max(k_ii * k_jj, 1e-12))

                rel_type = "Positive (+)" if p_corr > 0 else "Negative (-)"
                print(f"{edge_idx:<4} | {name_j:<22} | {name_i:<22} | {p_corr:>8.4f} | {rel_type}")
else:
    print("NOTICE: No edges exceeded the specified significance threshold.")

print("=" * 85)
print("Note: Partial Correlation represents the direct dependency between two lines")
print("      after controlling for the influence of all other variables in the model.")
print("=" * 85 + "\n")


# =============================================================================
# FINAL ACADEMIC VISUALIZATION: Extra Large Nodes for Full Text Coverage
# =============================================================================
import matplotlib.pyplot as plt
import networkx as nx

print("Generating final academic PDF plot with extra large nodes...")

name_map = {
    "PP_Auto": "Private Passenger\nAuto",
    "CommercialAuto": "Commercial\nAuto",
    "WorkersComp": "Workers'\nCompensation",
    "MedMal": "Medical\nMalpractice",
    "ProductLiab": "Product\nLiability",
    "OtherLiab": "Other\nLiability",
}

G = nx.Graph()
full_names = [name_map.get(name, name) for name in (lob_names if lob_names else [f"LOB_{i}" for i in range(dim)])]
G.add_nodes_from(full_names)

edges = []
weights = []
for i in range(dim):
    for j in range(i):
        if A_best[i, j]:
            k_ij, k_ii, k_jj = K_best[i, j].item(), K_best[i, i].item(), K_best[j, j].item()
            p_corr = -k_ij / np.sqrt(max(k_ii * k_jj, 1e-12))
            u, v = full_names[j], full_names[i]
            G.add_edge(u, v, weight=p_corr)
            edges.append((u, v))
            weights.append(p_corr)

plt.figure(figsize=(15, 11), facecolor="white")
plt.rcParams["font.family"] = "Times New Roman"

pos = nx.spring_layout(G, k=1.2, seed=seed)

COLOR_NODE_BG = "#FDFEFE"
COLOR_NODE_BRDR = "#2C3E50"
COLOR_EDGE = "#5D6D7E"
COLOR_VAL = "#2E86C1"

nx.draw_networkx_nodes(
    G,
    pos,
    node_size=18000,
    node_color=COLOR_NODE_BG,
    edgecolors=COLOR_NODE_BRDR,
    linewidths=2.5,
)

nx.draw_networkx_labels(
    G,
    pos,
    font_size=13,
    font_family="Times New Roman",
    font_weight="bold",
    font_color=COLOR_NODE_BRDR,
)

max_abs_w = max([abs(w) for w in weights]) if weights else 1.0

for (u, v, d) in G.edges(data=True):
    w = d["weight"]
    norm_w = abs(w) / max_abs_w
    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=[(u, v)],
        width=3.0 + norm_w * 9.0,
        edge_color=COLOR_EDGE,
        alpha=0.5 + norm_w * 0.4,
        arrows=True,
        arrowsize=0,
        connectionstyle="arc3,rad=0.15",
    )

edge_labels = {(u, v): f"{G[u][v]['weight']:.2f}" for u, v in G.edges()}
nx.draw_networkx_edge_labels(
    G,
    pos,
    edge_labels=edge_labels,
    font_size=16,
    font_family="Times New Roman",
    font_color=COLOR_VAL,
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=3),
)

plt.title(
    "Interdependency Structure of Insurance Lines of Business",
    fontsize=24,
    pad=50,
    fontweight="bold",
    fontfamily="Times New Roman",
)

plt.margins(0.20)
plt.gca().set_axis_off()

plot_filename_pdf = out_file.replace(".pt", "_xl_final_academic.pdf")
plt.savefig(plot_filename_pdf, bbox_inches="tight", format="pdf")
print(f"Extra Large Node PDF saved to: {plot_filename_pdf}")
