import os
import sys
import math
import json
import random
import argparse
from copy import deepcopy
from pathlib import Path
from typing import Dict, Any, List, Tuple

import torch
import pandas as pd
from tqdm import tqdm

# -------------------------
# 环境配置 (Environment Setup)
# -------------------------
# 保持原始 sys.path 逻辑
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

try:
    from experiment_utils import my_g_weights, sqr_sample_x
    from MSM.models import sqr_density_models as models  # noqa: E402
    from MSM.models import variational_models as var_models  # noqa: E402
    from MSM import runners  # noqa: E402
    from MSM.utils import NaNModel  # noqa: E402
    from MSM.utils import data as utils  # noqa: E402
except ImportError as e:
    print(f"Import Error: {e}. Please ensure the MSM package is in your PYTHONPATH.")
    sys.exit(1)


# -------------------------
# 辅助函数 (Helpers)
# -------------------------
def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def symmetrize(M: torch.Tensor) -> torch.Tensor:
    """对称化矩阵 (Symmetrize matrix)"""
    return 0.5 * (M + M.T)


def log_uniform(lo: float, hi: float) -> float:
    """对数均匀分布采样 (Log-uniform sampling)"""
    a, b = math.log(lo), math.log(hi)
    return math.exp(random.uniform(a, b))


def make_true_params(dim: int, device: str, seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """生成真实参数 (Generate ground truth parameters)"""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    temp_mean = torch.zeros(dim, device=device) + 0.5
    sub_dim = dim - 1
    orthonormal = torch.linalg.qr(torch.randn(sub_dim, sub_dim, generator=g, device=device))[0]
    sub_cov = orthonormal @ torch.diag(torch.rand(sub_dim, generator=g, device=device) + 0.5) @ orthonormal.T
    sub_cov2 = torch.zeros((dim, dim), device=device)
    sub_cov2[:sub_dim, :sub_dim] = sub_cov
    sub_cov2[sub_dim, sub_dim] = sub_cov[0, 0]
    A = torch.eye(dim, device=device)
    A[sub_dim, 0] = 0.5
    A[sub_dim, sub_dim] = 0.5
    temp_cov = A @ sub_cov2 @ A.T
    true_prec = temp_cov
    return temp_mean, temp_cov, true_prec


def build_truncation(dim: int, dims_to_trunc: int, temp_mean: torch.Tensor, g_weight: float):
    """构建截断函数 (Build truncation functions)"""
    trunc_boundary = torch.stack([
        torch.zeros_like(temp_mean),
        torch.full_like(temp_mean, float("inf")),
    ], dim=0)
    trunc_boundary = trunc_boundary[..., :dims_to_trunc]

    def boundary_func(x: torch.Tensor):
        return utils.my_all(x[..., :dims_to_trunc] > trunc_boundary[0], dim=-1)

    def truncfunc(x: torch.Tensor):
        distances = x[..., :dims_to_trunc] - trunc_boundary[0]
        capped_distances = my_g_weights(distances, g_weight)
        return torch.cat(
            (capped_distances, torch.ones((*x.shape[:-1], dim - dims_to_trunc), device=x.device)),
            dim=-1,
        )

    def truncfunc_masked(x: torch.Tensor, mask: torch.Tensor):
        return truncfunc(x) * mask

    return boundary_func, truncfunc_masked


# -------------------------
# 训练与评估逻辑 (Core Logic)
# -------------------------
def train_with_restarts(
        cfg: Dict[str, Any],
        training_args: Dict[str, Any],
        dim: int,
        boundary_func,
        truncfunc_masked,
        X_corrupted: torch.Tensor,
        mask: torch.Tensor,
        true_prec: torch.Tensor,
        device: str,
) -> Dict[str, Any]:
    """带重启机制的训练 (Train with restart mechanism)"""
    max_attempts = int(cfg["max_attempts"])

    for attempt in range(max_attempts):
        try:
            # 初始化
            start_mean = torch.randn(dim, device=device)
            start_cov_sqrt = torch.randn(dim, dim, device=device)
            # 添加 epsilon 提高求逆稳定性
            eps = torch.eye(dim, device=device) * 1e-4
            start_prec = symmetrize(torch.linalg.inv(start_cov_sqrt.T @ start_cov_sqrt + eps))

            q_theta = models.SQRDensity(mean=start_mean, Precision=start_prec, boundary_func=boundary_func)

            theta_opt = torch.optim.Adam(
                q_theta.parameters(),
                lr=float(cfg["lr"]),
                weight_decay=float(cfg.get("weight_decay", 1e-4)),
            )

            # Scheduler: ReduceLROnPlateau
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                theta_opt,
                mode="min",
                factor=float(cfg["factor"]),
                patience=int(cfg["patience"]),
            )

            fixed_phi = var_models.VariationalPositiveTruncatedConstantNormal(
                dim=dim,
                mean=torch.full((dim,), float(cfg["phi_mean"]), device=device),
                std=torch.full((dim,), float(cfg["phi_std"]), device=device),
            )

            runner = runners.TruncatedIWScoreMatchingRunner(
                q_theta,
                fixed_phi,
                theta_opt,
                trunc_func=truncfunc_masked,
                elementwise_trunc=True,
                ncopies=int(cfg["ncopies"]),
            )

            runner.optimizer_scheduler = scheduler
            runner.init_dataset(X_corrupted, mask, batch_size=int(cfg["batch_size"]))
            runner.set_grad_opts(control_method="clip", max_norm=float(cfg["max_norm"]), norm_type=2)

            runner.train(**training_args)

            final_loss = float(runner.stored_vals["Losses"][-1])
            if math.isnan(final_loss) or final_loss > 1e4:
                raise NaNModel

            est_prec = q_theta.Precision.detach()
            prec_fro = float(torch.linalg.norm(est_prec - true_prec, ord="fro").item())
            prec_rel = prec_fro / float(torch.linalg.norm(true_prec, ord="fro").item())

            return {
                "ok": True,
                "final_loss": final_loss,
                "prec_fro": prec_fro,
                "prec_rel": prec_rel,
                "attempt_used": attempt + 1,
            }

        except (NaNModel, RuntimeError, ValueError):
            continue

    return {"ok": False}


def eval_cfg_under_budget(
        base_cfg: Dict[str, Any],
        budget: Dict[str, int],
        dim: int,
        dims_to_trunc: int,
        missing_prob: float,
        sample_size: int,
        training_args_base: Dict[str, Any],
        device: str,
        base_seed: int,
) -> Dict[str, Any]:
    """在特定预算下评估配置 (Evaluate config under budget)"""
    cfg = deepcopy(base_cfg)
    cfg["nepochs"] = int(budget["nepochs"])
    cfg["niters"] = int(budget["niters"])
    nrep = int(budget["nrep"])

    outs = []
    for r in range(nrep):
        rep_seed = base_seed + r
        # --- 数据生成逻辑 ---
        temp_mean, temp_cov, true_prec = make_true_params(dim, device, rep_seed)
        b_func, t_func = build_truncation(dim, dims_to_trunc, temp_mean, float(cfg["g_weight"]))

        X_untrunc = sqr_sample_x(K=temp_cov, n_samples=sample_size * 15, eta=temp_mean).to(device)
        X = X_untrunc[b_func(X_untrunc)][:sample_size]

        mask = torch.bernoulli(torch.ones_like(X) - float(missing_prob))
        X_corr = X * mask

        training_args = dict(training_args_base)
        training_args.update({"nepochs": cfg["nepochs"], "niters": cfg["niters"]})

        outs.append(train_with_restarts(cfg, training_args, dim, b_func, t_func, X_corr, mask, true_prec, device))

    oks = [o for o in outs if o.get("ok")]
    if not oks:
        return {"nrep": nrep, "n_ok": 0, "success_rate": 0.0, "mean_precision_rel": float("inf")}

    return {
        "nrep": nrep,
        "n_ok": len(oks),
        "success_rate": len(oks) / nrep,
        "mean_precision_fro": sum(o["prec_fro"] for o in oks) / len(oks),
        "mean_precision_rel": sum(o["prec_rel"] for o in oks) / len(oks),
        "mean_final_loss": sum(o["final_loss"] for o in oks) / len(oks),
        "mean_attempt_used": sum(o["attempt_used"] for o in oks) / len(oks),
    }


def sample_candidate_cfg() -> Dict[str, Any]:
    """随机搜索采样空间 (Search Space)"""
    return {
        "lr": log_uniform(1e-4, 2e-2),
        "ncopies": random.choice([20, 50, 100]),
        "batch_size": random.choice([25, 50, 100]),
        "max_norm": random.choice([0.5, 2.0, 5.0, 10.0]),
        "g_weight": random.choice([0.02, 0.05, 0.1, 0.3]),
        "phi_mean": random.choice([0.0, 0.5, 1.0]),
        "phi_std": random.choice([1.5, 2.0, 3.0]),
        "max_attempts": 1000,
        "factor": random.choice([0.2, 0.5, 0.8]),
        "patience": random.choice([5, 10, 15, 20]),
        "weight_decay": 1e-4,
    }


# -------------------------
# 主循环 (Main Execution)
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iter", type=int, default=0)
    parser.add_argument("--n_candidates", type=int, default=60)
    parser.add_argument("--eta", type=int, default=3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--min_success_rate", type=float, default=0.0)
    args = parser.parse_args()

    # 固定参数
    dim = 3
    missing_prob = 0.2
    dims_to_trunc = 3
    sample_size = 200
    device = "cuda" if torch.cuda.is_available() else "cpu"

    training_args_base = {"snapshot_freq": 10, "min_loss_val": -1e3, "max_loss_val": 1e3, "true_loss": False}
    budgets = [
        {"nepochs": 400, "niters": 60, "nrep": 1},
        {"nepochs": 1500, "niters": 120, "nrep": 2},
        {"nepochs": 5000, "niters": 200, "nrep": 5},
    ]

    # 输出路径
    out_root = Path("./results/SQR/random_halving_scheduler")
    ensure_dir(out_root)
    file_prefix = f"halving_iter={args.iter}_n={sample_size}_Ncand={args.n_candidates}"
    out_csv = out_root / f"{file_prefix}.csv"

    random.seed(args.seed)
    alive = [dict(sample_candidate_cfg(), cfg_id=i) for i in range(args.n_candidates)]
    all_rows = []

    for rung, budget in enumerate(budgets):
        rows_this_rung = []
        for cfg in tqdm(alive, desc=f"Rung {rung}"):
            res = eval_cfg_under_budget(cfg, budget, dim, dims_to_trunc, missing_prob, sample_size, training_args_base,
                                        device, args.seed + cfg["cfg_id"] * 100)

            row = {**cfg, **res, "rung": rung}
            rows_this_rung.append(row)
            all_rows.append(row)

        pd.DataFrame(all_rows).to_csv(out_csv, index=False)

        # 筛选并晋级
        rows_filtered = [r for r in rows_this_rung if r["success_rate"] >= args.min_success_rate]
        if not rows_filtered: break

        rows_filtered.sort(key=lambda r: r["mean_precision_rel"])
        if rung < len(budgets) - 1:
            keep = max(1, len(rows_filtered) // args.eta)
            keep_ids = {r["cfg_id"] for r in rows_filtered[:keep]}
            alive = [c for c in alive if c["cfg_id"] in keep_ids]

    # 保存 Meta 信息 (确保这里和采样函数是对齐的)
    meta = {
        "budgets": budgets,
        "search_space_summary": "Random choice from lists in sample_candidate_cfg",
        "final_status": "Success" if alive else "Failed (No candidates left)"
    }
    (out_root / f"{file_prefix}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[DONE] Results saved to {out_root}")


if __name__ == "__main__":
    main()