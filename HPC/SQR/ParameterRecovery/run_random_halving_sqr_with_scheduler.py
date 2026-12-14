
# Random Search (1) + Successive Halving (2) for SQR Parameter Recovery
# Main metric: precision Frobenius distance (and relative Frobenius)
#
# NEW (per your updated code):
#   - dim = 3
#   - optimizer = Adam(lr, weight_decay=1e-4)
#   - scheduler = ReduceLROnPlateau(..., factor=cfg["factor"], patience=cfg["patience"])
#   - runner.optimizer_scheduler = scheduler
#   - Add two new hyperparameters to search: factor, patience
#
# Usage:
#   python run_random_halving_sqr_with_scheduler.py --nrep 5 --iter 0 --n_candidates 60
#   python run_random_halving_sqr_with_scheduler.py --nrep 3 --iter 0 --n_candidates 90 --eta 3 --seed 123
#
# Output:
#   - CSV with all rung results
#   - CSV with final rung results sorted by mean_precision_rel
#   - JSON meta file recording budgets and search space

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

from experiment_utils import my_g_weights, sqr_sample_x

# Keep your original sys.path logic
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from MSM.models import sqr_density_models as models  # noqa: E402
from MSM.models import variational_models as var_models  # noqa: E402
from MSM import runners  # noqa: E402
from MSM.utils import NaNModel  # noqa: E402
from MSM.utils import data as utils  # noqa: E402


# -------------------------
# Small helpers
# -------------------------
def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def symmetrize(M: torch.Tensor) -> torch.Tensor:
    return 0.5 * (M + M.T)


def log_uniform(lo: float, hi: float) -> float:
    """Sample from [lo, hi] in log space."""
    if lo <= 0 or hi <= 0:
        raise ValueError("log_uniform bounds must be positive.")
    a, b = math.log(lo), math.log(hi)
    return math.exp(random.uniform(a, b))


# -------------------------
# True parameter generator (same structure as your code)
# -------------------------
def make_true_params(dim: int, device: str, seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    true_prec = symmetrize(torch.linalg.inv(temp_cov))
    return temp_mean, temp_cov, true_prec


# -------------------------
# Truncation functions (g_weight is a hyperparameter)
# -------------------------
def build_truncation(dim: int, dims_to_trunc: int, temp_mean: torch.Tensor, g_weight: float):
    trunc_boundary = torch.stack([
        torch.zeros_like(temp_mean),                   # lower=0
        torch.full_like(temp_mean, float("inf")),      # upper=+inf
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
# Train with restart loop (max_attempts is a hyperparameter)
# Now includes ReduceLROnPlateau scheduler with factor/patience hyperparameters.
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
    max_attempts = int(cfg["max_attempts"])

    for attempt in range(max_attempts):
        # random init (same as your code)
        start_mean = torch.randn(dim, device=device)
        start_cov_sqrt = torch.randn(dim, dim, device=device)
        start_prec = torch.inverse(start_cov_sqrt.T @ start_cov_sqrt)

        q_theta = models.SQRDensity(mean=start_mean, Precision=start_prec, boundary_func=boundary_func)

        # optimizer: keep your weight_decay fixed at 1e-4 (can also be searched if you want)
        theta_opt = torch.optim.Adam(
            q_theta.parameters(),
            lr=float(cfg["lr"]),
            weight_decay=float(cfg.get("weight_decay", 1e-4)),
        )

        # scheduler hyperparameters (NEW): factor, patience
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            theta_opt,
            mode="min",
            factor=float(cfg["factor"]),
            patience=int(cfg["patience"]),
        )

        # proposal fixed_phi (kept as in your earlier idea; can be searched too)
        phi_mean = float(cfg.get("phi_mean", 0.0))
        phi_std = float(cfg.get("phi_std", 2.0))
        fixed_phi = var_models.VariationalPositiveTruncatedConstantNormal(
            dim=dim,
            mean=torch.full((dim,), phi_mean, device=device),
            std=torch.full((dim,), phi_std, device=device),
        )

        runner = runners.TruncatedIWScoreMatchingRunner(
            q_theta,
            fixed_phi,
            theta_opt,
            trunc_func=truncfunc_masked,
            elementwise_trunc=True,
            ncopies=int(cfg["ncopies"]),
        )

        # attach scheduler (as in your code)
        runner.optimizer_scheduler = scheduler

        runner.init_dataset(X_corrupted, mask, batch_size=int(cfg["batch_size"]))
        runner.set_grad_opts(control_method="clip", max_norm=float(cfg["max_norm"]), norm_type=2)

        try:
            runner.train(**training_args)

            final_loss = float(runner.stored_vals["Losses"][-1])
            if final_loss > 1e2:
                raise NaNModel

            est_prec = symmetrize(q_theta.Precision.detach())
            prec_fro = float(torch.linalg.norm(est_prec - true_prec, ord="fro").item())
            prec_rel = prec_fro / float(torch.linalg.norm(true_prec, ord="fro").item())

            return {
                "ok": True,
                "final_loss": final_loss,
                "prec_fro": prec_fro,
                "prec_rel": prec_rel,
                "attempt_used": attempt + 1,
            }

        except NaNModel:
            continue

    return {"ok": False}


# -------------------------
# One rep: true params -> sample -> missing -> train -> metric
# -------------------------
def one_rep(
    cfg: Dict[str, Any],
    dim: int,
    dims_to_trunc: int,
    missing_prob: float,
    sample_size: int,
    training_args_base: Dict[str, Any],
    device: str,
    seed: int,
) -> Dict[str, Any]:
    # 1) true params
    temp_mean, temp_cov, true_prec = make_true_params(dim=dim, device=device, seed=seed)

    # 2) truncation funcs
    boundary_func, truncfunc_masked = build_truncation(
        dim=dim,
        dims_to_trunc=dims_to_trunc,
        temp_mean=temp_mean,
        g_weight=float(cfg["g_weight"]),
    )

    # 3) sampling + missing (same as your code)
    X_untrunc = sqr_sample_x(K=temp_cov, n_samples=sample_size * 10, eta=temp_mean)
    X_untrunc = X_untrunc.to(device)

    X = X_untrunc[boundary_func(X_untrunc)][:sample_size]
    mask = torch.bernoulli(torch.ones_like(X) - float(missing_prob))
    X_corrupted = X * mask

    # 4) training args for this rung budget
    training_args = dict(training_args_base)
    training_args["nepochs"] = int(cfg["nepochs"])
    training_args["niters"] = int(cfg["niters"])

    # 5) train with restarts
    return train_with_restarts(
        cfg=cfg,
        training_args=training_args,
        dim=dim,
        boundary_func=boundary_func,
        truncfunc_masked=truncfunc_masked,
        X_corrupted=X_corrupted,
        mask=mask,
        true_prec=true_prec,
        device=device,
    )


# -------------------------
# Evaluate one config under a rung budget with nrep repetitions
# -------------------------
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
    cfg = deepcopy(base_cfg)
    cfg["nepochs"] = int(budget["nepochs"])
    cfg["niters"] = int(budget["niters"])
    nrep = int(budget["nrep"])

    outs = []
    for r in range(nrep):
        outs.append(
            one_rep(
                cfg=cfg,
                dim=dim,
                dims_to_trunc=dims_to_trunc,
                missing_prob=missing_prob,
                sample_size=sample_size,
                training_args_base=training_args_base,
                device=device,
                seed=base_seed + r,
            )
        )

    oks = [o for o in outs if o.get("ok")]
    if len(oks) == 0:
        return {
            "nrep": nrep,
            "n_ok": 0,
            "success_rate": 0.0,
            "mean_precision_fro": float("inf"),
            "mean_precision_rel": float("inf"),
            "mean_final_loss": float("inf"),
            "mean_attempt_used": float("inf"),
        }

    mean_fro = float(sum(o["prec_fro"] for o in oks) / len(oks))
    mean_rel = float(sum(o["prec_rel"] for o in oks) / len(oks))
    mean_loss = float(sum(o["final_loss"] for o in oks) / len(oks))
    mean_attempt = float(sum(o["attempt_used"] for o in oks) / len(oks))

    return {
        "nrep": nrep,
        "n_ok": len(oks),
        "success_rate": len(oks) / nrep,
        "mean_precision_fro": mean_fro,
        "mean_precision_rel": mean_rel,
        "mean_final_loss": mean_loss,
        "mean_attempt_used": mean_attempt,
    }


# -------------------------
# Random candidate sampler (THIS is the "1" part)
# Add new hyperparams: factor, patience
# -------------------------
def sample_candidate_cfg() -> Dict[str, Any]:
    cfg: Dict[str, Any] = {}

    # key training + stability knobs
    cfg["lr"] = log_uniform(1e-4, 2e-2)
    cfg["ncopies"] = random.choice([20, 50, 100])
    cfg["batch_size"] = random.choice([25, 50, 100])
    cfg["max_norm"] = random.choice([0.5, 2.0, 5.0, 10.0])

    # truncation weight
    cfg["g_weight"] = random.choice([0.02, 0.05, 0.1,0.3])

    # proposal hyperparams (optional but included)
    cfg["phi_mean"] = random.choice([0.0, 0.5,1])
    cfg["phi_std"] = random.choice([1, 2.0, 3.0])

    # restart budget
    cfg["max_attempts"] = random.choice([1000])

    # NEW scheduler hyperparams
    cfg["factor"] = random.choice([0.2, 0.5, 0.8])     # ReduceLROnPlateau factor
    cfg["patience"] = random.choice([5, 10,15,20])        # ReduceLROnPlateau patience

    # keep your weight_decay fixed (but leave here if you ever want to search it)
    cfg["weight_decay"] = 1e-4

    return cfg


# -------------------------
# Successive Halving (THIS is the "2" part)
# -------------------------
def random_plus_successive_halving(
    n_candidates: int,
    eta: int,
    budgets: List[Dict[str, int]],
    dim: int,
    dims_to_trunc: int,
    missing_prob: float,
    sample_size: int,
    training_args_base: Dict[str, Any],
    device: str,
    seed: int,
    min_success_rate: float,
    out_csv: Path,
) -> pd.DataFrame:
    random.seed(seed)

    # Generate random candidates
    alive = []
    for i in range(n_candidates):
        cfg = sample_candidate_cfg()
        cfg["cfg_id"] = i
        alive.append(cfg)

    all_rows: List[Dict[str, Any]] = []

    for rung, budget in enumerate(budgets):
        rows_this_rung: List[Dict[str, Any]] = []

        for cfg in tqdm(alive, desc=f"Rung {rung} (alive={len(alive)})"):
            base_seed = 10_000_000 * cfg["cfg_id"] + 100_000 * rung + seed

            res = eval_cfg_under_budget(
                base_cfg=cfg,
                budget=budget,
                dim=dim,
                dims_to_trunc=dims_to_trunc,
                missing_prob=missing_prob,
                sample_size=sample_size,
                training_args_base=training_args_base,
                device=device,
                base_seed=base_seed,
            )

            row = {
                "rung": rung,
                "sample_size": sample_size,
                "cfg_id": cfg["cfg_id"],

                # Hyperparameters (columns)
                "lr": cfg["lr"],
                "weight_decay": cfg["weight_decay"],
                "ncopies": cfg["ncopies"],
                "batch_size": cfg["batch_size"],
                "max_norm": cfg["max_norm"],
                "g_weight": cfg["g_weight"],
                "phi_mean": cfg["phi_mean"],
                "phi_std": cfg["phi_std"],
                "max_attempts": cfg["max_attempts"],
                "factor": cfg["factor"],            # NEW
                "patience": cfg["patience"],        # NEW

                # Budget
                "nepochs": budget["nepochs"],
                "niters": budget["niters"],
                "nrep": res["nrep"],

                # Results
                "n_ok": res["n_ok"],
                "success_rate": res["success_rate"],
                "mean_precision_fro": res["mean_precision_fro"],
                "mean_precision_rel": res["mean_precision_rel"],
                "mean_final_loss": res["mean_final_loss"],
                "mean_attempt_used": res["mean_attempt_used"],
            }

            rows_this_rung.append(row)
            all_rows.append(row)

        # Save progress after each rung
        pd.DataFrame(all_rows).to_csv(out_csv, index=False)

        # Filter by success rate (optional)
        rows_filtered = [r for r in rows_this_rung if r["success_rate"] >= min_success_rate]
        if len(rows_filtered) == 0:
            print(f"[WARN] No configs passed min_success_rate={min_success_rate} at rung {rung}. Stop.")
            break

        # Rank by main metric (relative precision Frobenius; smaller is better)
        rows_filtered.sort(key=lambda r: r["mean_precision_rel"])

        # Final rung: stop after evaluation
        if rung == len(budgets) - 1:
            print(f"[rung {rung}] final rung evaluated={len(rows_this_rung)}")
            break

        # Keep top 1/eta
        keep = max(1, len(rows_filtered) // eta)
        keep_ids = set(r["cfg_id"] for r in rows_filtered[:keep])
        alive = [cfg for cfg in alive if cfg["cfg_id"] in keep_ids]

        print(f"[rung {rung}] evaluated={len(rows_this_rung)} kept={len(alive)} best_rel={rows_filtered[0]['mean_precision_rel']:.4g}")

    return pd.DataFrame(all_rows)


# -------------------------
# Main entry
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nrep", type=int, default=20, help="(used in budgets below) default per-rung repetitions are defined in budgets")
    parser.add_argument("--iter", type=int, default=0, help="index into sample_sizes: 0..4")
    parser.add_argument("--n_candidates", type=int, default=900, help="number of random candidates in rung0")
    parser.add_argument("--eta", type=int, default=3, help="keep top 1/eta each rung")
    parser.add_argument("--seed", type=int, default=123, help="random seed for candidate sampling")
    parser.add_argument("--min_success_rate", type=float, default=0.0, help="filter configs by success_rate per rung (e.g., 0.5)")
    args = parser.parse_args()

    # ---- Fixed experiment settings from your new code ----
    dim = 3
    missing_prob = 0.2
    dims_to_trunc = 3  # equals dim here


    sample_size = int(200)
    print("[INFO] sample_size =", sample_size)

    # ---- Base training args (your code) ----
    training_args_base = {
        "snapshot_freq": 10,
        "min_loss_val": -1e3,
        "max_loss_val": 1e3,
        "true_loss": False,
    }

    # ---- Successive Halving budgets ----
    # You can tune these. The idea is: small -> medium -> full.
    budgets = [
        {"nepochs": 5000,  "niters": 100,  "nrep": 10},   # coarse
        {"nepochs": 5000, "niters": 300, "nrep": 20},   # mid
        {"nepochs": 5000, "niters": 500, "nrep": 50},   # full (matches your training_args)
    ]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[INFO] device =", device)

    # ---- Output paths ----
    out_root = Path(os.path.pardir) / os.path.pardir / os.path.pardir / "simulated_data" / "SQR" / "ParameterRecovery" / "random_halving_scheduler"
    ensure_dir(out_root)

    out_csv = out_root / f"halving_iter={args.iter}_n={sample_size}_Ncand={args.n_candidates}.csv"
    out_csv_final = out_root / f"halving_FINAL_iter={args.iter}_n={sample_size}_Ncand={args.n_candidates}.csv"
    out_meta = out_root / f"halving_iter={args.iter}_n={sample_size}_Ncand={args.n_candidates}.meta.json"

    df = random_plus_successive_halving(
        n_candidates=args.n_candidates,
        eta=args.eta,
        budgets=budgets,
        dim=dim,
        dims_to_trunc=dims_to_trunc,
        missing_prob=missing_prob,
        sample_size=sample_size,
        training_args_base=training_args_base,
        device=device,
        seed=args.seed,
        min_success_rate=args.min_success_rate,
        out_csv=out_csv,
    )

    # Final rung table for convenience
    if len(df) > 0:
        final_rung = int(df["rung"].max())
        df_final = df[df["rung"] == final_rung].sort_values("mean_precision_rel", ascending=True)
        df_final.to_csv(out_csv_final, index=False)

    # Meta info
    meta = {
        "dim": dim,
        "missing_prob": missing_prob,
        "dims_to_trunc": dims_to_trunc,
        "sample_sizes": [200],
        "iter": args.iter,
        "sample_size": sample_size,
        "n_candidates": args.n_candidates,
        "eta": args.eta,
        "seed": args.seed,
        "min_success_rate": args.min_success_rate,
        "budgets": budgets,
        "search_space": {
            "lr": "log-uniform in [1e-4, 2e-2]",
            "ncopies": [20, 50, 100],
            "batch_size": [20, 50, 100],
            "max_norm": [0.5, 2.0, 5.0, 10.0],
            "g_weight": [0.02, 0.05, 0.1,0.3],
            "phi_mean": [0.0, 0.5,1.0],
            "phi_std": [1.5, 2.0, 3.0],
            "max_attempts": [1000],
            "factor": [0.2, 0.5, 0.8],
            "patience": [5, 10, 15,20],
            "weight_decay": 1e-4,
        },
        "ranking_metric": "mean_precision_rel (smaller is better)",
    }
    out_meta.write_text(json.dumps(meta, indent=2))

    print("[DONE] saved:")
    print("  all rung csv :", out_csv)
    print("  final rung   :", out_csv_final)
    print("  meta json    :", out_meta)


if __name__ == "__main__":
    main()
