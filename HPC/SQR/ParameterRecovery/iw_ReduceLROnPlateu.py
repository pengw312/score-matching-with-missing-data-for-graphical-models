#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Optuna (TPE) + Multi-fidelity Pruning (Hyperband/SuccessiveHalving)
SQR Parameter Recovery (Truncated IW Score Matching)

Pruning / objective metric (as requested):
    score = (1/nrep) * sum_{rep=1..nrep}  || Precision_hat - Cov_true ||_F

IMPORTANT:
- We DO NOT invert anything.
- We compare q_theta.Precision to the TRUE COVARIANCE (yes, dimensionally odd, but per your request).
- Multi-fidelity pruning is implemented by chunked training:
    call runner.train(epochs=seg, ...) repeatedly, report intermediate metric, prune early.
- In this repo, runner.train() continues updating model/optimizer state, but resets stored_vals; that's fine here.
- ReduceLROnPlateau needs step(metric), but repo runner calls scheduler.step() without metric, so we step it manually.

Run examples:
  python run_optuna_sqr_pruned_prec_vs_cov.py --n_trials 50 --nrep 3 --sample_size 200
  python run_optuna_sqr_pruned_prec_vs_cov.py --n_trials 120 --nrep 5 --sample_size 800 --max_epochs 5000
"""

import os
import sys
import json
import time
import argparse
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Callable

import torch
import optuna

# -------------------------
# Repo imports
# -------------------------
from experiment_utils import my_g_weights, sqr_sample_x

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# same style as your scripts: add repo root-ish path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(THIS_DIR))))

from MSM.models import sqr_density_models as models  # noqa: E402
from MSM.models import variational_models as var_models  # noqa: E402
from MSM import runners  # noqa: E402
from MSM.utils import NaNModel  # noqa: E402
from MSM.utils import data as utils  # noqa: E402


# -------------------------
# Helpers
# -------------------------
def set_global_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def frob_norm(x: torch.Tensor) -> float:
    return float(torch.norm(x, p="fro").detach().cpu())


@dataclass
class RepData:
    X_corrupted: torch.Tensor
    mask: torch.Tensor
    true_mean: torch.Tensor
    true_cov: torch.Tensor


def make_problem_and_data(
    seed: int,
    dim: int,
    sample_size: int,
    missing_prob: float,
    dims_to_trunc: int = 3,
) -> Tuple[RepData, Callable, Callable]:
    """
    Generates one rep:
    - Random true mean/cov (your construction)
    - Samples truncated data X, applies missingness mask
    - Returns RepData and functions needed by the runner: boundary_func, truncfunc_masked
    """
    set_global_seed(seed)

    # True params (match your code)
    temp_mean = torch.zeros(dim) + 0.5
    sub_dim = dim - 1

    orthonormal = torch.linalg.qr(torch.randn(sub_dim, sub_dim))[0]
    sub_cov = orthonormal @ torch.diag(torch.rand(sub_dim) + 0.5) @ orthonormal.T

    sub_cov2 = torch.zeros((dim, dim))
    sub_cov2[:sub_dim, :][:, :sub_dim] = sub_cov
    sub_cov2[sub_dim, sub_dim] = sub_cov[0, 0]

    A = torch.eye(dim)
    A[sub_dim, 0] = 0.5
    A[sub_dim, sub_dim] = 0.5
    temp_cov = A @ sub_cov2 @ A.T

    # Truncation: R+^dims_to_trunc
    trunc_boundary = torch.stack(
        [
            torch.zeros_like(temp_mean),
            torch.full_like(temp_mean, float("inf")),
        ],
        dim=0,
    )
    trunc_boundary = trunc_boundary[..., :dims_to_trunc]

    def boundary_func(x: torch.Tensor):
        logics = utils.my_all(x[..., :dims_to_trunc] > trunc_boundary[0], dim=-1)
        return logics

    def truncfunc(x: torch.Tensor):
        distances = x[..., :dims_to_trunc] - trunc_boundary[0]
        capped_distances = my_g_weights(distances, 0.02)
        return torch.cat(
            (capped_distances, torch.ones((*x.shape[:-1], dim - dims_to_trunc))),
            dim=-1,
        )

    def truncfunc_masked(x: torch.Tensor, mask: torch.Tensor):
        return truncfunc(x) * mask

    # Sample then truncate (same logic as you do)
    X_untrunc = sqr_sample_x(K=temp_cov, n_samples=sample_size * 10, eta=temp_mean)
    X = X_untrunc[boundary_func(X_untrunc)][:sample_size]

    mask = torch.bernoulli(torch.ones_like(X) - missing_prob)
    X_corrupted = X * mask

    rep = RepData(
        X_corrupted=X_corrupted,
        mask=mask,
        true_mean=temp_mean,
        true_cov=temp_cov,
    )
    return rep, boundary_func, truncfunc_masked


def precision_minus_truecov_frob(q_theta, rep: RepData) -> float:
    """
    Metric: || Precision_hat - Cov_true ||_F
    (Per user request, we do NOT invert anything.)
    """
    P_hat = q_theta.Precision.detach()
    C_true = rep.true_cov.detach()

    # Optional symmetrize P_hat to reduce numerical asymmetry
    P_hat = 0.5 * (P_hat + P_hat.T)

    return frob_norm(P_hat - C_true)


def build_model_optimizer_phi_runner(
    dim: int,
    boundary_func,
    truncfunc_masked,
    cfg: Dict[str, Any],
    rep: RepData,
):
    """
    Constructs q_theta, optimizer, plateau scheduler (manual step), fixed_phi, runner.
    """
    start_mean = torch.randn(dim)
    start_cov_sqrt = torch.randn(dim, dim)
    start_prec = torch.inverse(start_cov_sqrt.T @ start_cov_sqrt)

    q_theta = models.SQRDensity(mean=start_mean, Precision=start_prec, boundary_func=boundary_func)

    optimizer = torch.optim.Adam(
        q_theta.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )

    # ReduceLROnPlateau must be stepped with a metric -> we do plateau.step(metric) manually
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg["factor"],
        patience=cfg["patience"],
    )

    fixed_phi = var_models.VariationalPositiveTruncatedConstantNormal(
        dim=dim,
        mean=cfg["phi_mean"] * torch.ones(dim),
        std=cfg["phi_std"] * torch.ones(dim),
    )

    runner = runners.TruncatedIWScoreMatchingRunner(
        q_theta,
        fixed_phi,
        optimizer,
        trunc_func=truncfunc_masked,
        elementwise_trunc=True,
        ncopies=cfg["ncopies"],
    )

    runner.init_dataset(rep.X_corrupted, rep.mask, batch_size=cfg["batch_size"])
    runner.set_grad_opts(control_method="clip", max_norm=cfg["max_norm"], norm_type=2)

    return q_theta, runner, plateau


# -------------------------
# Optuna objective
# -------------------------
def objective_factory(args, save_dir: str, rep_seeds: List[int]):

    def objective(trial: optuna.Trial) -> float:
        # ---- Suggest hyperparameters
        cfg = {
            # continuous
            "lr": trial.suggest_float("lr", 1e-4, 5e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-8, 1e-2, log=True),
            "phi_mean": trial.suggest_float("phi_mean", 0.0, 1.0),
            "phi_std": trial.suggest_float("phi_std", 0.5, 6.0),
            "max_norm": trial.suggest_float("max_norm", 0.05, 5.0, log=True),
            "factor": trial.suggest_float("factor", 0.1, 0.8),
            # discrete / int
            "batch_size": trial.suggest_categorical("batch_size", [16, 25, 32, 50, 64, 100]),
            "ncopies": trial.suggest_categorical("ncopies", [5, 10, 20, 30, 40]),
            "patience": trial.suggest_int("patience", 3, 30),
        }

        niters = trial.suggest_int("niters", 50, args.niters_max)
        max_epochs = args.max_epochs

        # Save trial config
        trial_dir = os.path.join(save_dir, f"trial_{trial.number:05d}")
        os.makedirs(trial_dir, exist_ok=True)
        with open(os.path.join(trial_dir, "cfg.json"), "w") as f:
            json.dump({**cfg, "niters": niters, "max_epochs": max_epochs}, f, indent=2)

        per_rep_best: List[float] = []  # best metric over restarts per rep
        per_rep_attempts: List[int] = []
        t0 = time.time()

        # Fixed reps (common random numbers)
        for rep_idx, seed in enumerate(rep_seeds[: args.nrep]):
            rep, boundary_func, truncfunc_masked = make_problem_and_data(
                seed=seed,
                dim=args.dim,
                sample_size=args.sample_size,
                missing_prob=args.missing_prob,
                dims_to_trunc=args.dims_to_trunc,
            )

            best_score = None
            used_attempt = 0

            for attempt in range(args.nattempts):
                used_attempt = attempt + 1

                q_theta, runner, plateau = build_model_optimizer_phi_runner(
                    dim=args.dim,
                    boundary_func=boundary_func,
                    truncfunc_masked=truncfunc_masked,
                    cfg=cfg,
                    rep=rep,
                )

                current_epochs = 0
                chunk = args.chunk_epochs

                try:
                    while current_epochs < max_epochs:
                        seg = min(chunk, max_epochs - current_epochs)

                        training_args = {
                            "epochs": seg,                # repo uses 'epochs'
                            "niters": niters,
                            "snapshot_freq": args.snapshot_freq,
                            "min_loss_val": args.min_loss_val,
                            "max_loss_val": args.max_loss_val,
                            "true_loss": False,
                            "verbose": False,
                        }

                        runner.train(**training_args)
                        current_epochs += seg

                        # Intermediate metric: ||Precision_hat - TrueCov||_F
                        inter = precision_minus_truecov_frob(q_theta, rep)

                        # manual plateau step
                        plateau.step(inter)

                        # report to Optuna (step must be comparable across trials)
                        step = rep_idx * (max_epochs + 1) + current_epochs
                        trial.report(inter, step=step)

                        if trial.should_prune():
                            raise optuna.TrialPruned(
                                f"Pruned at rep={rep_idx}, epochs={current_epochs}, frob={inter:.6f}"
                            )

                    final_score = precision_minus_truecov_frob(q_theta, rep)

                    if best_score is None or final_score < best_score:
                        best_score = final_score

                    if args.early_stop_rep is not None and best_score <= args.early_stop_rep:
                        break

                except NaNModel:
                    continue
                except RuntimeError as e:
                    s = str(e).lower()
                    if "nan" in s or "inf" in s:
                        continue
                    raise

            if best_score is None:
                trial.set_user_attr("failed_rep", rep_idx)
                return 1e6

            per_rep_best.append(best_score)
            per_rep_attempts.append(used_attempt)

            # Optional aggregated pruning every k reps using current average (sum/n_done)
            if (rep_idx + 1) % args.report_reps_every == 0:
                agg = float(sum(per_rep_best) / len(per_rep_best))
                step2 = (rep_idx + 1) * (max_epochs + 1)
                trial.report(agg, step=step2)
                if trial.should_prune():
                    raise optuna.TrialPruned(f"Pruned on aggregated avg frob={agg:.6f}")

        # FINAL objective: average over nrep (sum/nrep)
        final = float(sum(per_rep_best) / args.nrep)

        out = {
            "trial": trial.number,
            "score_avg_over_nrep": final,
            "per_rep_best_scores": per_rep_best,
            "per_rep_attempts": per_rep_attempts,
            "seconds": time.time() - t0,
            "cfg": {**cfg, "niters": niters, "max_epochs": max_epochs},
            "metric_definition": "avg_{rep}( ||Precision_hat - TrueCov||_F )",
        }
        with open(os.path.join(trial_dir, "result.json"), "w") as f:
            json.dump(out, f, indent=2)
        torch.save(out, os.path.join(trial_dir, "result.pt"))

        return final

    return objective


def main():
    p = argparse.ArgumentParser()

    # problem
    p.add_argument("--dim", type=int, default=3)
    p.add_argument("--dims_to_trunc", type=int, default=3)
    p.add_argument("--sample_size", type=int, default=200)
    p.add_argument("--missing_prob", type=float, default=0.2)

    # tuning
    p.add_argument("--n_trials", type=int, default=60)
    p.add_argument("--nrep", type=int, default=3)
    p.add_argument("--rep_seed0", type=int, default=1234)
    p.add_argument("--nattempts", type=int, default=3)
    p.add_argument("--niters_max", type=int, default=400)

    # budget / pruning
    p.add_argument("--max_epochs", type=int, default=5000)
    p.add_argument("--chunk_epochs", type=int, default=250)
    p.add_argument("--report_reps_every", type=int, default=1)
    p.add_argument("--pruner", type=str, default="hyperband", choices=["hyperband", "sha", "none"])
    p.add_argument("--snapshot_freq", type=int, default=10)

    # loss bounds
    p.add_argument("--min_loss_val", type=float, default=-1e3)
    p.add_argument("--max_loss_val", type=float, default=1e3)

    # optional early stop for restarts within a rep
    p.add_argument("--early_stop_rep", type=float, default=None)

    # output
    p.add_argument("--save_root", type=str, default=None)
    p.add_argument("--study_name", type=str, default="sqr_optuna_pruned_prec_minus_cov_frob")
    p.add_argument("--storage", type=str, default=None)  # e.g. sqlite:///study.db
    p.add_argument("--seed", type=int, default=2026)

    args = p.parse_args()

    # Save path
    if args.save_root is None:
        save_root = os.path.join(
            os.path.pardir, os.path.pardir, os.path.pardir,
            "simulated_data", "SQR", "ParameterRecovery", "3dim",
            "optuna_pruned_prec_minus_cov_frob",
            f"n{args.sample_size}_miss{args.missing_prob}",
        )
    else:
        save_root = args.save_root
    os.makedirs(save_root, exist_ok=True)

    # Fixed rep seeds (common random numbers)
    g = torch.Generator().manual_seed(args.rep_seed0)
    rep_seeds = torch.randint(0, 10_000_000, (max(args.nrep, 50),), generator=g).tolist()

    sampler = optuna.samplers.TPESampler(seed=args.seed, multivariate=True, group=True)

    if args.pruner == "hyperband":
        pruner = optuna.pruners.HyperbandPruner(
            min_resource=max(1, args.chunk_epochs),
            max_resource=args.max_epochs,
            reduction_factor=3,
        )
    elif args.pruner == "sha":
        pruner = optuna.pruners.SuccessiveHalvingPruner(
            min_resource=max(1, args.chunk_epochs),
            reduction_factor=3,
            min_early_stopping_rate=0,
        )
    else:
        pruner = optuna.pruners.NopPruner()

    study = optuna.create_study(
        direction="minimize",
        study_name=args.study_name,
        sampler=sampler,
        pruner=pruner,
        storage=args.storage,
        load_if_exists=True,
    )

    meta = {
        "args": vars(args),
        "save_root": os.path.abspath(save_root),
        "rep_seeds_used_first_nrep": rep_seeds[: args.nrep],
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metric_definition": "avg_{rep}( ||Precision_hat - TrueCov||_F )",
    }
    with open(os.path.join(save_root, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[INFO] save_root = {os.path.abspath(save_root)}")
    print(f"[INFO] study_name = {study.study_name}")
    print(f"[INFO] pruner = {args.pruner}, max_epochs = {args.max_epochs}, chunk_epochs = {args.chunk_epochs}")
    print(f"[INFO] n_trials = {args.n_trials}, nrep = {args.nrep}")
    print(f"[INFO] metric = avg_rep ||Precision_hat - TrueCov||_F (NO inverse)")

    objective = objective_factory(args=args, save_dir=save_root, rep_seeds=rep_seeds)

    try:
        study.optimize(objective, n_trials=args.n_trials, gc_after_trial=True)
    finally:
        best = study.best_trial
        best_out = {
            "best_value": best.value,
            "best_params": best.params,
            "best_number": best.number,
            "datetime": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(os.path.join(save_root, "best.json"), "w") as f:
            json.dump(best_out, f, indent=2)

        all_trials = []
        for t in study.trials:
            all_trials.append(
                {"number": t.number, "state": str(t.state), "value": t.value, "params": t.params}
            )
        with open(os.path.join(save_root, "trials.json"), "w") as f:
            json.dump(all_trials, f, indent=2)

        print("[INFO] Best value:", best.value)
        print("[INFO] Best params:", best.params)
        print("[INFO] Saved:", os.path.join(save_root, "best.json"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
