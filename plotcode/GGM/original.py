import os
import math
import torch
import numpy as np
from matplotlib import pyplot as plt


# -----------------------------
# 0) 配置：改这里就行
# -----------------------------
SAVE_PATH = os.path.join(
    "..", "..",
    "simulated_data", "GGM", "50Dim_StarPrec", "VaryMiss"
)

METHODS = ["iw", "variational", "missdiff", "em"]
LABELS  = ["Marg-IW (Ours)", "Marg-Var (Ours)", "Zeroed", "EM"]
COLORS  = ["C2", "C3", "C0", "C1"]

MISS_PROBS = torch.arange(0.1, 0.91, 0.1)  # 0.1..0.9
MAX_LEN = 120                               # 和你 notebook 一样的对齐长度

# 用 abs 版本（你现在更需要这个）
TPR_KEY = "TPR"
FPR_KEY = "FPR"

# 画 ROC 时：画前几个重复实验
N_ROC_CURVES_TO_PLOT = 4
ROC_MISSPROB = 0.5

# 固定某个 FPR，取 ROC 上最接近该 FPR 的点，画 TPR@FPR vs missprob
TARGET_FPR = 0.10

OUT_DIR = os.path.join("..","..","plots","GGM","Original")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams["figure.dpi"] = 140
plt.rc("pdf", fonttype=42)
plt.rc("ps", fonttype=42)


# -----------------------------
# 1) 小工具函数
# -----------------------------
def pad_to_len(x: torch.Tensor, L: int, pad_value: float = 1.0) -> torch.Tensor:
    """把 1D tensor 补到长度 L（尾部补 pad_value）。"""
    x = x.flatten()
    if x.numel() >= L:
        return x[:L]
    pad = torch.full((L - x.numel(),), float(pad_value), dtype=x.dtype, device=x.device)
    return torch.cat([x, pad], dim=0)

def stack_curves(stored_vals: dict, tpr_key: str, fpr_key: str, L: int = 120):
    """
    从 stored_vals 里取出 list[tensor] 的 TPR/FPR，补齐长度，前后加 (0,0) 和 (1,1)。
    返回：
      sub_tprs: (nrep, L+2)
      sub_fprs: (nrep, L+2)
    """
    tprs_list = stored_vals[tpr_key]
    fprs_list = stored_vals[fpr_key]

    sub_tprs = torch.stack([pad_to_len(t, L, pad_value=1.0) for t in tprs_list], dim=0)
    sub_fprs = torch.stack([pad_to_len(f, L, pad_value=1.0) for f in fprs_list], dim=0)

    # 拼上 (0,0) 与 (1,1)
    sub_tprs = torch.cat([torch.zeros(sub_tprs.shape[0], 1), sub_tprs, torch.ones(sub_tprs.shape[0], 1)], dim=1)
    sub_fprs = torch.cat([torch.zeros(sub_fprs.shape[0], 1), sub_fprs, torch.ones(sub_fprs.shape[0], 1)], dim=1)

    return sub_tprs, sub_fprs

def auc_trapz(tprs: torch.Tensor, fprs: torch.Tensor) -> torch.Tensor:
    """AUC = ∫ TPR dFPR，用梯形积分。返回 shape: (nrep,)"""
    return torch.trapz(tprs, fprs, dim=-1)

def mean_ci95(x: torch.Tensor):
    """
    返回 (mean, ci_low, ci_high)，用正态近似：mean ± 1.96*std/sqrt(n)
    （论文图足够用了；想更严谨可换 bootstrap / t 分布）
    """
    x = x.detach().cpu().float()
    n = x.numel()
    mu = x.mean().item()
    if n <= 1:
        return mu, mu, mu
    se = x.std(unbiased=True).item() / math.sqrt(n)
    half = 1.96 * se
    return mu, mu - half, mu + half

def tpr_at_target_fpr(tprs: torch.Tensor, fprs: torch.Tensor, target_fpr: float) -> torch.Tensor:
    """
    对每条 ROC（每个 rep），找 fpr 最接近 target_fpr 的点，取对应 tpr。
    输入 tprs/fprs shape: (nrep, T)
    输出 shape: (nrep,)
    """
    target = torch.tensor(target_fpr, dtype=fprs.dtype, device=fprs.device)
    idx = torch.argmin((fprs - target).abs(), dim=1)
    return tprs[torch.arange(tprs.shape[0]), idx]


# -----------------------------
# 2) 画 AUC vs missingness
# -----------------------------
def plot_auc_vs_missingness():
    fig, ax = plt.subplots(figsize=(4.4, 3.0))

    for method, label, color in zip(METHODS, LABELS, COLORS):
        means, lows, highs = [], [], []

        for mp in MISS_PROBS:
            fpath = os.path.join(SAVE_PATH, f"{method}_fullauc_repeat_missprob_{mp:.1f}.pth")
            if not os.path.exists(fpath):
                print(f"[WARN] missing file: {fpath}")
                means.append(np.nan); lows.append(np.nan); highs.append(np.nan)
                continue

            stored_vals = torch.load(fpath, weights_only=True)
            sub_tprs, sub_fprs = stack_curves(stored_vals, TPR_KEY, FPR_KEY, L=MAX_LEN)
            aucs = auc_trapz(sub_tprs, sub_fprs)  # (nrep,)

            mu, lo, hi = mean_ci95(aucs)
            means.append(mu); lows.append(lo); highs.append(hi)

        means = np.array(means)
        lows  = np.array(lows)
        highs = np.array(highs)
        yerr = highs - means

        ax.errorbar(MISS_PROBS.numpy(), means, yerr=yerr, fmt="o-",
                    markersize=3, label=label, color=color)

    ax.set_xlabel("Missingness Probability", fontsize=12)
    ax.set_ylabel("AUC", fontsize=12)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "AUC_vs_missingness.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "AUC_vs_missingness.png"), bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# 3) 画某个 missprob 下的 ROC（画前 K 条rep）
# -----------------------------
def plot_roc_curves_for_one_missprob(missprob=0.5, k=4):
    fig, ax = plt.subplots(figsize=(5.2, 3.8))

    for method, label, color in zip(METHODS, LABELS, COLORS):
        fpath = os.path.join(SAVE_PATH, f"{method}_fullauc_repeat_missprob_{missprob:.1f}.pth")
        if not os.path.exists(fpath):
            print(f"[WARN] missing file: {fpath}")
            continue

        stored_vals = torch.load(fpath, weights_only=True)
        sub_tprs, sub_fprs = stack_curves(stored_vals, TPR_KEY, FPR_KEY, L=MAX_LEN)

        nrep = sub_tprs.shape[0]
        kk = min(k, nrep)

        # 把前 kk 条 rep 的 ROC 叠在一起（同色）
        for i in range(kk):
            ax.plot(sub_fprs[i].numpy(), sub_tprs[i].numpy(),
                    color=color, alpha=0.35, linewidth=1.0)

        # 再画一条均值曲线（更醒目）
        mean_tpr = sub_tprs.mean(dim=0)
        mean_fpr = sub_fprs.mean(dim=0)
        ax.plot(mean_fpr.numpy(), mean_tpr.numpy(),
                color=color, linewidth=2.0, label=f"{label} (mean)")

    ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1.0)
    ax.set_xlabel("FPR", fontsize=12)
    ax.set_ylabel("TPR", fontsize=12)
    ax.set_title(f"ROC curves @ missprob={missprob:.1f}  (using {TPR_KEY}/{FPR_KEY})", fontsize=11)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"ROC_missprob_{missprob:.1f}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, f"ROC_missprob_{missprob:.1f}.png"), bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# 4) 固定 FPR=target_fpr，画 TPR vs missingness（更可比）
# -----------------------------
def plot_tpr_at_fixed_fpr(target_fpr=0.1):
    fig, ax = plt.subplots(figsize=(4.4, 3.0))

    for method, label, color in zip(METHODS, LABELS, COLORS):
        means, lows, highs = [], [], []

        for mp in MISS_PROBS:
            fpath = os.path.join(SAVE_PATH, f"{method}_fullauc_repeat_missprob_{mp:.1f}.pth")
            if not os.path.exists(fpath):
                print(f"[WARN] missing file: {fpath}")
                means.append(np.nan); lows.append(np.nan); highs.append(np.nan)
                continue

            stored_vals = torch.load(fpath, weights_only=True)
            sub_tprs, sub_fprs = stack_curves(stored_vals, TPR_KEY, FPR_KEY, L=MAX_LEN)

            tprs_at = tpr_at_target_fpr(sub_tprs, sub_fprs, target_fpr)  # (nrep,)
            mu, lo, hi = mean_ci95(tprs_at)
            means.append(mu); lows.append(lo); highs.append(hi)

        means = np.array(means)
        highs = np.array(highs)
        yerr = highs - means

        ax.errorbar(MISS_PROBS.numpy(), means, yerr=yerr, fmt="o-",
                    markersize=3, label=label, color=color)

    ax.set_xlabel("Missingness Probability", fontsize=12)
    ax.set_ylabel(f"TPR @ FPR≈{target_fpr:.2f}", fontsize=12)
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"TPR_at_FPR_{target_fpr:.2f}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, f"TPR_at_FPR_{target_fpr:.2f}.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    print("[INFO] SAVE_PATH =", os.path.abspath(SAVE_PATH))
    plot_auc_vs_missingness()
    plot_roc_curves_for_one_missprob(missprob=ROC_MISSPROB, k=N_ROC_CURVES_TO_PLOT)
    plot_tpr_at_fixed_fpr(target_fpr=TARGET_FPR)
    print("[DONE] plots saved to:", os.path.abspath(OUT_DIR))
