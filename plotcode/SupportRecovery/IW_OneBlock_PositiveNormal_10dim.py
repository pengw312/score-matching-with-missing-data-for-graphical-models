import os, math
from pathlib import Path
import torch
import matplotlib.pyplot as plt

def ci95(x: torch.Tensor) -> torch.Tensor:
    """return [mean, low, high]"""
    x = x[~torch.isnan(x)]
    n = x.numel()
    mean = x.mean()
    std = x.std(unbiased=True) if n > 1 else torch.tensor(0.0)
    se = std / math.sqrt(max(n, 1))
    half = 1.96 * se
    return torch.stack([mean, mean - half, mean + half])

def nanmax_compat(a: torch.Tensor) -> torch.Tensor:
    """兼容旧版 torch：返回忽略 NaN 的最大值；如果全是 NaN，返回 NaN"""
    a = torch.as_tensor(a, dtype=torch.float32)
    mask = ~torch.isnan(a)
    if mask.any():
        return a[mask].max()
    else:
        return torch.tensor(float("nan"), dtype=a.dtype)

def get_best_auc_per_rep(stored_vals: dict, prefer_abs: bool = True) -> torch.Tensor:
    """
    返回 shape=(nrep,) 的 best AUC（对每条轨迹取 max）
    优先用 AUC_abs（如果你保存了），否则退回用 AUC
    """
    if prefer_abs and "AUC_abs" in stored_vals:
        key = "AUC_abs"
    elif "AUC" in stored_vals:
        key = "AUC"
    else:
        raise KeyError(f"stored_vals 里找不到 AUC_abs 或 AUC，已有 keys={list(stored_vals.keys())}")

    auc_list = stored_vals[key]  # list，长度=nrep；每个元素是一条 1D tensor（轨迹）
    bests = []
    for a in auc_list:
        bests.append(nanmax_compat(a))   # ✅ 用兼容版 nanmax
    return torch.stack(bests)           # (nrep,)


def plot_auc_vs_missingness_best_to_pdf(
    save_path: Path,
    methods,
    labels,
    missprobs: torch.Tensor,
    out_pdf: Path,
    colors=None,
    prefer_abs: bool = True,
):
    if colors is None:
        colors = [f"C{i}" for i in range(len(methods))]

    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams["figure.dpi"] = 140
    fig, ax = plt.subplots(figsize=(4.6, 3.0))

    for i, method in enumerate(methods):
        means, lows, highs = [], [], []

        for mp in missprobs:
            pth = save_path / f"{method}_fullauc_repeat_missprob_{mp:.1f}.pth"
            if not pth.exists():
                existing = sorted([p.name for p in save_path.glob("*.pth")])[:10]
                raise FileNotFoundError(
                    f"找不到文件: {pth}\n"
                    f"当前 save_path: {save_path}\n"
                    f"该目录下前10个 .pth: {existing}"
                )

            stored_vals = torch.load(pth, map_location="cpu")
            bests = get_best_auc_per_rep(stored_vals, prefer_abs=prefer_abs)  # (nrep,)
            m, lo, hi = ci95(bests)

            means.append(m.item()); lows.append(lo.item()); highs.append(hi.item())

        means = torch.tensor(means)
        lows  = torch.tensor(lows)
        highs = torch.tensor(highs)
        yerr = torch.stack([means - lows, highs - means], dim=0).numpy()

        ax.errorbar(
            missprobs.numpy(), means.numpy(),
            yerr=yerr,
            fmt="o-",
            markersize=3,
            label=labels[i],
            color=colors[i],
            zorder=10 - i,
        )

    ax.set_xlabel("Missingness Probability")
    ax.set_ylabel("Best AUC (over trajectory)")
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"✅ Saved PDF to: {out_pdf}")

if __name__ == "__main__":
    ROOT = os.path.dirname(os.path.abspath(__file__))
    UP = os.path.abspath(os.path.join(ROOT, os.path.pardir, os.path.pardir))

    save_path = Path(UP) / "simulated_data" / "SQR" / "SupportRecovery" / "IW" / "OneBlockPositiveNormal" / "10dim"
    out_pdf   = Path(UP) / "plots" / "SQR" / "SupportRecovery" / "IW" / "OneBlockPositiveNormal" / "10dim" / "AUC_vs_Missingness_best.pdf"

    print("save_path =", save_path)
    print("found pth files (first 10) =", [p.name for p in sorted(save_path.glob("*.pth"))[:10]])

    methods = ["iw"]
    labels  = ["IW (best AUC)"]
    colors  = ["C2"]
    missprobs = torch.arange(0.1, 0.7, 0.1)

    # prefer_abs=True：优先找 stored_vals["AUC_abs"]，没有就退回用 "AUC"
    plot_auc_vs_missingness_best_to_pdf(
        save_path=save_path,
        methods=methods,
        labels=labels,
        missprobs=missprobs,
        out_pdf=out_pdf,
        colors=colors,
        prefer_abs=True,
    )
