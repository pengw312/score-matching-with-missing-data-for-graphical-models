# -*- coding: utf-8 -*-

# =============================================================================
# InsuranceLoss（已缺失）+ MSM(IWScoreMatchingRunner)
# 固定分位数 abs_q（默认 0.01）来确定阈值 tau_abs
# StARS：subsampling -> pi_hat(λ) -> Delta(λ) -> stable set
# Penalized objective：在 stable set 内选 obj = loss + λ * ||K_off||_1 最小的 λ，
# 并在该 λ 的所有 snapshots 里再选 obj 最小的 snapshot 作为最终模型
# =============================================================================

# # Imports and data ####################################################################
import torch
import numpy as np
from tqdm import tqdm
import sys
import os

# 把项目根目录加入 sys.path，这样能 import MSM 包（和你贴的脚本一致）
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from MSM.models import sqr_density_models as models  # noqa: E402
from MSM.models import variational_models as var_models  # noqa: E402
import MSM.runners as runners  # noqa: E402
from MSM.utils import NaNModel, Prox_SGD, convert_state_dicts, reg_gridsearch  # noqa: E402


# =============================================================================
# Paths
# =============================================================================
data_path = os.path.join(
    os.pardir, os.pardir, "real_world_experiments", "InsuranceLossData", "sqrt_lr_lag10_tensor.pt"
)

save_path = os.path.join(
    os.pardir, os.pardir, "real_world_experiments", "Results", "insurance_loss", "StARS_Penalized_fixedq"
)
os.makedirs(save_path, exist_ok=True)


# =============================================================================
# Command line args（保持你喜欢的 sys.argv 风格）
#
# 用法示例：
#   python insurance_stars_penalized_fixedq.py 50 0 0.01 0.2 0.5
#
# 解释：
#   50   -> B：subsampling 次数（StARS 重复次数）
#   0    -> seed
#   0.01 -> abs_q：固定分位数（默认 1% 分位）
#   0.2  -> beta：StARS instability 阈值（默认 0.2）
#   0.5  -> subsample_frac：每次抽样比例（经典 0.5）
# =============================================================================
B = int(sys.argv[1]) if len(sys.argv) > 1 else 50
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
abs_q = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
beta = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
subsample_frac = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5

# 保险：abs_q 必须在 [0,1]
abs_q = max(0.0, min(abs_q, 1.0))

# 行过滤：每行至少观测到多少个维度（避免全缺行）
min_obs_dims = 1

# 随机性
torch.manual_seed(seed)
np.random.seed(seed)


# =============================================================================
# Load your pt (dict: data + mask + meta)
# =============================================================================
# 你这个 pt 里有 list(str)/note 等，所以 weights_only=False
obj = torch.load(data_path, weights_only=False, map_location="cpu")

data_tensor = obj["data"].float()          # [N,6]，缺失已填 0
mask_tensor = obj["mask"].float()          # [N,6]，观测=1 缺失=0
lob_names = obj.get("lob_names", None)     # list[str] or None

# 保持 MSM 习惯写法：missing_data = data * mask
missing_data = data_tensor * mask_tensor   # [N,6]

n_all, dim = missing_data.shape

# 行过滤：观测维度 >= min_obs_dims
obs_per_row = mask_tensor.sum(dim=1)
keep = obs_per_row >= min_obs_dims
missing_data = missing_data[keep]
mask_tensor = mask_tensor[keep]
n, dim = missing_data.shape

print("Loaded:", data_path)
print("Original N =", n_all, "Kept N =", n, "dim =", dim)
print("Observed rate =", float(mask_tensor.mean().item()))

# 常用 index
eye = torch.eye(dim)
lower = torch.tril_indices(dim, dim, offset=-1)  # 用于 sum_{i<j} |K_ij|


# =============================================================================
# Training hyperparams（你可以按需要调大/调小）
# =============================================================================
training_args = {"nepochs": 4000, "snapshot_freq": 1, "min_loss_val": -1e6}

# 正则路径：第一个 λ 多跑，后面每个 λ 少跑（和你贴的脚本一致）
grid_steps = 60
niters = torch.tensor([200] + [10] * grid_steps).int()  # 长度 = grid_steps+1
change_points = (torch.cumsum(niters, 0) / training_args["snapshot_freq"]).int()  # 每个 λ 结束的 snapshot 位置
max_cp = int(change_points.max().item())  # 需要至少这么多 snapshots


# =============================================================================
# Step2: Threshold calibration（固定分位数 abs_q -> tau_abs）
# =============================================================================
print("\n=== Step2: threshold calibration (fixed quantile) ===")

q_theta = models.SQRSymDensity(dim=dim, mean=torch.zeros(dim), Precision=torch.eye(dim))
fixed_phi = var_models.VariationalPositiveTruncatedConstantNormal(dim=dim, mean=torch.zeros(dim), std=3 * torch.ones(dim))
theta_optimizer = torch.optim.SGD(q_theta.parameters(), lr=0.0038)

temp_runner = runners.IWScoreMatchingRunner(q_theta, fixed_phi, theta_optimizer, ncopies=10)
temp_runner.init_dataset(missing_data, mask_tensor, batch_size=128, drop_last=True)
temp_runner.set_grad_opts(control_method="clip", max_norm=2, norm_type=2)

# 校准训练：只为拿到一个 reasonable 的 Precision 分布
temp_runner.train(1000, 1000, snapshot_freq=10)

lower_diag = q_theta.Precision[lower[0], lower[1]].detach()  # 下三角（不含对角）

# non-abs 阈值：尽量在正值里取 abs_q 分位数；如果没有正值，用 abs 的分位数兜底
pos_vals = lower_diag[lower_diag > 0]
if pos_vals.numel() == 0:
    thr = torch.quantile(torch.abs(lower_diag), torch.tensor(abs_q)).item()
else:
    thr = torch.quantile(pos_vals, torch.tensor(abs_q)).item()

# abs 阈值：取 |lower_diag| 的 abs_q 分位数
tau_abs = torch.quantile(torch.abs(lower_diag), torch.tensor(abs_q)).item()

print("Fixed abs_q =", abs_q)
print("  thr (non-abs, used for reg_gridsearch density control) =", thr)
print("  tau_abs (abs threshold for adjacency) =", tau_abs)


# =============================================================================
# Step3: StARS (subsampling -> pi_hat(λ) -> Delta(λ) -> stable set)
# =============================================================================
print("\n=== Step3: StARS subsampling ===")

# 先用 reg_gridsearch 找一段合适的 l1_reg 范围（只做一次，全程共用）
q_theta = models.SQRSymDensity(dim=dim, mean=torch.zeros(dim), Precision=torch.eye(dim))
fixed_phi = var_models.VariationalPositiveTruncatedConstantNormal(dim=dim, mean=torch.zeros(dim), std=0.1 * torch.ones(dim))

theta_optimizer = Prox_SGD(
    [{"params": [q_theta.prec_diag], "l1_reg": 0.0},
     {"params": [q_theta.prec_off], "l1_reg": 1e-1}],
    lr=0.1,
)

iw_runner = runners.IWScoreMatchingRunner(q_theta, fixed_phi, theta_optimizer, ncopies=10)
iw_runner.init_dataset(missing_data, mask_tensor, batch_size=128, drop_last=True)
iw_runner.set_grad_opts(control_method="clip", max_norm=0.5, norm_type=2)

iw_levels = reg_gridsearch(
    iw_runner,
    density_range=(0.0, 0.3),
    abs_density_range=(0.0, 0.4),
    start_range=(1e-5, 1e-1),
    steps=80,
    threshold=thr,
    abs_threshold=tau_abs,
    max_recur=5,
    log=True,
)

l1_low, l1_high = float(iw_levels[0]), float(iw_levels[1])
l1_regs = torch.logspace(np.log10(max(l1_low, 1e-3)), np.log10(max(l1_high, 1e-5)), grid_steps + 1)
n_lambda = len(l1_regs)

print("l1 range:", l1_low, "to", l1_high, "| n_lambda =", n_lambda)

# counts_abs[k,i,j]：第 k 个 λ 下，这条边在 subsampling 里出现次数
counts_abs = torch.zeros(n_lambda, dim, dim)

# subsampling 随机数
rng = np.random.default_rng(seed)

# 有时某个 subsample 会训练失败，为了不把“失败的全零”算进去，我们只用成功的次数做平均
B_success = 0

for b in tqdm(range(B)):
    m = int(np.floor(subsample_frac * n))
    idx = rng.choice(n, size=m, replace=False)

    md_sub = missing_data[idx]
    mk_sub = mask_tensor[idx]

    # 每个 subsample 都重新初始化模型
    q_theta = models.SQRSymDensity(dim=dim, mean=torch.zeros(dim), Precision=torch.eye(dim))
    fixed_phi = var_models.VariationalPositiveTruncatedConstantNormal(dim=dim, mean=torch.zeros(dim), std=0.1 * torch.ones(dim))

    theta_optimizer = Prox_SGD(
        [{"params": [q_theta.prec_diag], "l1_reg": 0.0},
         {"params": [q_theta.prec_off], "l1_reg": l1_regs[0].item()}],
        lr=0.1,
    )

    iw_runner = runners.IWScoreMatchingRunner(q_theta, fixed_phi, theta_optimizer, ncopies=10)
    iw_runner.init_dataset(md_sub, mk_sub, batch_size=128, drop_last=True)
    iw_runner.set_grad_opts(control_method="clip", max_norm=0.5, norm_type=2)

    # 这个 subsample 的轨迹容器
    iw_stored_vals = {"Losses": [], "q_State_dicts": []}

    subsample_ok = True

    # 依次跑每个 λ
    for j, l1_reg in enumerate(l1_regs):
        theta_optimizer.param_groups[1]["l1_reg"] = float(l1_reg.item())
        training_args["niters"] = int(niters[j].item())

        try:
            iw_runner.train(**training_args)
        except (NaNModel, IndexError) as e:
            print("\nSubsample", b, "failed at lambda", j, "->", repr(e))
            subsample_ok = False
            break

        for key, val in iw_runner.stored_vals.items():
            iw_stored_vals[key] += val

    if not subsample_ok:
        continue

    if len(iw_stored_vals["q_State_dicts"]) < max_cp:
        print("\nSubsample", b, "has insufficient snapshots:", len(iw_stored_vals["q_State_dicts"]), "<", max_cp)
        continue

    # 把 state_dicts 还原成 Precision 轨迹
    q_theta_params = convert_state_dicts(iw_stored_vals["q_State_dicts"])
    iw_precs_all = torch.stack(q_theta_params["Precision"])  # [T, dim, dim]

    if iw_precs_all.shape[0] < max_cp:
        print("\nSubsample", b, "precision snapshots insufficient:", iw_precs_all.shape[0], "<", max_cp)
        continue

    # 每个 λ 结束时的 Precision
    iw_precs_end = iw_precs_all[change_points - 1]  # [n_lambda, dim, dim]

    # 阈值化并累计 counts_abs
    for k in range(n_lambda):
        prec = iw_precs_end[k]
        prec_off = prec * (1.0 - eye)                 # 去掉对角线
        A = (torch.abs(prec_off) > tau_abs)           # abs adjacency
        A = A | A.T                                   # 强制对称
        counts_abs[k] += A.float()

    B_success += 1

if B_success == 0:
    raise RuntimeError("All subsamples failed. Try reducing nepochs/niters or adjusting lr / thresholds.")

if B_success < B:
    print("\nWARNING: only", B_success, "successful subsamples out of", B, "-> pi_hat uses B_success.")

# pi_hat(λ)
pi_hat_abs = counts_abs / float(B_success)  # [n_lambda, dim, dim]

# StARS instability Delta(λ)：
# Delta(λ) = (4/(p(p-1))) * sum_{i<j} pi_ij(1-pi_ij)
pi_lower = pi_hat_abs[:, lower[0], lower[1]]  # [n_lambda, #edges]
Delta = (4.0 / (dim * (dim - 1))) * torch.sum(pi_lower * (1.0 - pi_lower), dim=1)  # [n_lambda]

stable_mask = Delta <= beta
stable_indices = torch.where(stable_mask)[0]

print("\nDelta(λ) =", Delta.detach().cpu().numpy())
print("beta =", beta)
print("stable_indices =", stable_indices.detach().cpu().numpy())

# stable set 为空：兜底选 Delta 最小的那个 λ
if stable_indices.numel() == 0:
    k_star = int(torch.argmin(Delta).item())
    stable_indices = torch.tensor([k_star], dtype=torch.long)
    print("WARNING: stable set empty -> fallback to argmin Delta =", k_star)


# =============================================================================
# Step4: Full-data path + penalized objective selection within stable set
# =============================================================================
print("\n=== Step4: full-data penalized objective selection (within stable set) ===")

# full data 跑一条完整路径（这里不建议“失败就 continue”，因为会导致 snapshot 索引错位）
q_theta = models.SQRSymDensity(dim=dim, mean=torch.zeros(dim), Precision=torch.eye(dim))
fixed_phi = var_models.VariationalPositiveTruncatedConstantNormal(dim=dim, mean=torch.zeros(dim), std=0.1 * torch.ones(dim))

theta_optimizer = Prox_SGD(
    [{"params": [q_theta.prec_diag], "l1_reg": 0.0},
     {"params": [q_theta.prec_off], "l1_reg": l1_regs[0].item()}],
    lr=0.1,
)

iw_runner = runners.IWScoreMatchingRunner(q_theta, fixed_phi, theta_optimizer, ncopies=10)
iw_runner.init_dataset(missing_data, mask_tensor, batch_size=128, drop_last=True)
iw_runner.set_grad_opts(control_method="clip", max_norm=0.5, norm_type=2)

full_stored_vals = {"Losses": [], "q_State_dicts": []}

for j, l1_reg in enumerate(l1_regs):
    theta_optimizer.param_groups[1]["l1_reg"] = float(l1_reg.item())
    training_args["niters"] = int(niters[j].item())

    try:
        iw_runner.train(**training_args)
    except (NaNModel, IndexError) as e:
        raise RuntimeError(f"FULL path failed at lambda {j}: {repr(e)}")

    for key, val in iw_runner.stored_vals.items():
        full_stored_vals[key] += val

if len(full_stored_vals["q_State_dicts"]) < max_cp:
    raise RuntimeError(f"FULL path has insufficient snapshots: {len(full_stored_vals['q_State_dicts'])} < {max_cp}")

q_theta_params = convert_state_dicts(full_stored_vals["q_State_dicts"])
full_precs_all = torch.stack(q_theta_params["Precision"])  # [T, dim, dim]
full_losses_all = torch.tensor(full_stored_vals["Losses"], dtype=torch.float32)  # [T]

if full_precs_all.shape[0] < max_cp:
    raise RuntimeError(f"FULL precision snapshots insufficient: {full_precs_all.shape[0]} < {max_cp}")

# 对每个 λ，在它自己的 snapshot 区间里，选 penalized objective 最小的 snapshot
best_obj_per_lambda = torch.full((n_lambda,), float("inf"))
best_snap_per_lambda = torch.full((n_lambda,), -1, dtype=torch.long)

for k in range(n_lambda):
    start = 0 if k == 0 else int(change_points[k - 1].item())
    end = int(change_points[k].item())

    prec_block = full_precs_all[start:end]   # [T_k, dim, dim]
    loss_block = full_losses_all[start:end]  # [T_k]

    # ||K_off||_1 = sum_{i<j} |K_ij|（只算下三角避免双计数）
    off_block = prec_block[:, lower[0], lower[1]]        # [T_k, #edges]
    l1_off_block = torch.abs(off_block).sum(dim=1)       # [T_k]

    # penalized objective
    obj_block = loss_block + float(l1_regs[k].item()) * l1_off_block

    # 过滤 nan/inf
    finite = torch.isfinite(obj_block)
    if finite.any():
        obj_block2 = obj_block.clone()
        obj_block2[~finite] = float("inf")
        snap_local = int(torch.argmin(obj_block2).item())
        best_obj_per_lambda[k] = float(obj_block2[snap_local].item())
        best_snap_per_lambda[k] = start + snap_local

# 只在 stable set 内选 obj 最小的 λ
stable_obj = best_obj_per_lambda[stable_indices]
k_in_stable = int(torch.argmin(stable_obj).item())
k_best = int(stable_indices[k_in_stable].item())
k_best_sparse = int(stable_indices[0].item())
t_best = int(best_snap_per_lambda[k_best_sparse].item())

print("Chosen k_best =", k_best,
      "| l1_best =", float(l1_regs[k_best].item()),
      "| best_obj =", float(best_obj_per_lambda[k_best].item()),
      "| best_snapshot_index =", t_best)

# 恢复到 best snapshot 的模型参数
best_state = full_stored_vals["q_State_dicts"][t_best]
q_theta.load_state_dict(best_state)
K_best = q_theta.Precision.detach().clone()

# 最终图：用 tau_abs 阈值化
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
    f"insurance_StARS_penalized_fixedq_B={B}_Bsucc={B_success}_beta={beta:.2f}_q={abs_q:.4f}"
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

    "l1_low": l1_low,
    "l1_high": l1_high,
    "l1_regs": l1_regs,

    # StARS outputs
    "pi_hat_abs": pi_hat_abs,
    "Delta": Delta,
    "stable_indices": stable_indices,

    # Step4 outputs
    "best_obj_per_lambda": best_obj_per_lambda,
    "best_snap_per_lambda": best_snap_per_lambda,
    "k_best": k_best,
    "l1_best": float(l1_regs[k_best].item()),
    "t_best": t_best,

    # Final model outputs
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
print(f"FINAL SPARSE MODEL INTERPRETATION (Structure Learning Results)")
print(f"Identified {num_edges} significant edges using Absolute Threshold (tau_abs) = {tau_abs:.4f}")
print("=" * 85)

if num_edges > 0:
    # Table Header
    print(f"{'No.':<4} | {'Line of Business A':<22} | {'Line of Business B':<22} | {'P.Corr':<8} | {'Nature'}")
    print("-" * 85)

    edge_idx = 0
    # Iterate through the lower triangle of the Adjacency Matrix
    for i in range(dim):
        for j in range(i):
            if A_best[i, j]:
                edge_idx += 1
                # Retrieve Line of Business (LOB) names
                name_i = lob_names[i] if lob_names else f"LOB_{i}"
                name_j = lob_names[j] if lob_names else f"LOB_{j}"

                # Calculate Partial Correlation: rho_ij = -K_ij / sqrt(K_ii * K_jj)
                k_ij = K_best[i, j].item()
                k_ii = K_best[i, i].item()
                k_jj = K_best[j, j].item()
                p_corr = -k_ij / np.sqrt(k_ii * k_jj)

                # Determine the nature of the relationship
                # Positive partial correlation implies co-movement of losses
                rel_type = "Positive (+)" if p_corr > 0 else "Negative (-)"

                print(f"{edge_idx:<4} | {name_j:<22} | {name_i:<22} | {p_corr:>8.4f} | {rel_type}")
else:
    print("NOTICE: No edges exceeded the specified significance threshold.")

print("=" * 85)
print("Note: Partial Correlation represents the direct dependency between two lines ")
print("      after controlling for the influence of all other variables in the model.")
print("=" * 85 + "\n")

# =============================================================================
# FINAL ACADEMIC VISUALIZATION: Extra Large Nodes for Full Text Coverage
# =============================================================================
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

print("Generating final academic PDF plot with extra large nodes...")

# 1. Full Name Mapping with Line Breaks (\n) to fit inside circles
# Updated Name Map with Academic Corrections and Balanced Line Breaks
name_map = {
    "PP_Auto": "Private Passenger\nAuto",
    "CommercialAuto": "Commercial\nAuto",
    "WorkersComp": "Workers'\nCompensation",  # Use full academic term
    "MedMal": "Medical\nMalpractice",
    "ProductLiab": "Product\nLiability",
    "OtherLiab": "Other\nLiability"
}

# 2. Initialize Graph
G = nx.Graph()
full_names = [name_map.get(name, name) for name in (lob_names if lob_names else [f"LOB_{i}" for i in range(dim)])]
G.add_nodes_from(full_names)

edges = []
weights = []
for i in range(dim):
    for j in range(i):
        if A_best[i, j]:
            k_ij, k_ii, k_jj = K_best[i,j].item(), K_best[i,i].item(), K_best[j,j].item()
            p_corr = -k_ij / np.sqrt(k_ii * k_jj)
            u, v = full_names[j], full_names[i]
            G.add_edge(u, v, weight=p_corr)
            edges.append((u, v))
            weights.append(p_corr)

# 3. Figure Setup
plt.figure(figsize=(15, 11), facecolor='white')
plt.rcParams["font.family"] = "Times New Roman"

# 4. Layout Optimization (Shorten Edges even more)
# k=0.5 makes nodes very compact
pos = nx.spring_layout(G, k=0.5, seed=seed)

# Academic Color Palette
COLOR_NODE_BG = '#FDFEFE'
COLOR_NODE_BRDR = '#2C3E50'
COLOR_EDGE = '#5D6D7E'
COLOR_VAL = '#2E86C1'

# 5. Draw Extra Large Nodes (Increased to 18000 to enclose text)
nx.draw_networkx_nodes(
    G, pos,
    node_size=18000,
    node_color=COLOR_NODE_BG,
    edgecolors=COLOR_NODE_BRDR,
    linewidths=2.5
)

# 6. Draw Centered Labels with adjusted Font Size
nx.draw_networkx_labels(
    G, pos,
    font_size=13,           # Balanced font to ensure it stays within the circle
    font_family='Times New Roman',
    font_weight='bold',
    font_color=COLOR_NODE_BRDR
)

# 7. Draw Thick & Curved Edges
max_abs_w = max([abs(w) for w in weights]) if weights else 1

for (u, v, d) in G.edges(data=True):
    w = d['weight']
    norm_w = abs(w) / max_abs_w
    nx.draw_networkx_edges(
        G, pos,
        edgelist=[(u, v)],
        width=3.0 + norm_w * 9.0,   # Even bolder for PDF clarity
        edge_color=COLOR_EDGE,
        alpha=0.5 + norm_w * 0.4,
        arrows=True,
        arrowsize=0,
        connectionstyle='arc3,rad=0.15'
    )

# 8. Draw Edge Labels (P.Corr Values)
edge_labels = {(u, v): f"{G[u][v]['weight']:.2f}" for u, v in G.edges()}
nx.draw_networkx_edge_labels(
    G, pos,
    edge_labels=edge_labels,
    font_size=16,
    font_family='Times New Roman',
    font_color=COLOR_VAL,
    bbox=dict(facecolor='white', edgecolor='none', alpha=0.9, pad=3)
)

# 9. Title
plt.title("Interdependency Structure of Insurance Lines of Business",
          fontsize=24,
          pad=50,
          fontweight='bold',
          fontfamily='Times New Roman')

plt.margins(0.20)
plt.gca().set_axis_off()

# 10. Save as PDF
plot_filename_pdf = out_file.replace(".pt", "_xl_final_academic.pdf")
plt.savefig(plot_filename_pdf, bbox_inches='tight', format='pdf')
print(f"Extra Large Node PDF saved to: {plot_filename_pdf}")