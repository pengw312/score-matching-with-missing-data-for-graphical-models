import os, math
from pathlib import Path
import torch
import matplotlib.pyplot as plt

# -----------------------
# stats
# -----------------------
def ci95(x: torch.Tensor) -> torch.Tensor:
    """return [mean, low, high] with normal approx"""
    x = x[~torch.isnan(x)]
    n = x.numel()
    if n == 0:
        return torch.tensor([float("nan")] * 3)
    mean = x.mean()
    std = x.std(unbiased=True) if n > 1 else torch.tensor(0.0)
    se = std / math.sqrt(max(n, 1))
    half = 1.96 * se
    return torch.stack([mean, mean - half, mean + half])

# -----------------------
# compat helpers (no torch.nanmin/nanargmin needed)
# -----------------------
def nanargmin_compat(a: torch.Tensor):
    """argmin ignoring NaN; return int index or None if all NaN"""
    a = torch.as_tensor(a, dtype=torch.float32)
    mask = ~torch.isnan(a)
    if not mask.any():
        return None
    vals = a[mask]
    idx_in_vals = int(torch.argmin(vals).item())
    return int(torch.where(mask)[0][idx_in_vals].item())

def nanargmin_abs_compat(a: torch.Tensor):
    """argmin of abs(a) ignoring NaN; return int index or None if all NaN"""
    a = torch.as_tensor(a, dtype=torch.float32)
    mask = ~torch.isnan(a)
    if not mask.any():
        return None
    vals = torch.abs(a[mask])
    idx_in_vals = int(torch.argmin(vals).item())
    return int(torch.where(mask)[0][idx_in_vals].item())


def get_auc_selected_by_loss_min(stored_vals: dict, prefer_abs: bool = True) -> torch.Tensor:
    # choose auc key
    if prefer_abs and "AUC_abs" in stored_vals:
        auc_key = "AUC_abs"
    elif "AUC" in stored_vals:
        auc_key = "AUC"
    else:
        raise KeyError(f"stored_vals has no AUC/AUC_abs. keys={list(stored_vals.keys())}")

    if "Losses" not in stored_vals:
        raise KeyError(f"stored_vals has no Losses. keys={list(stored_vals.keys())}")

    auc_list = stored_vals[auc_key]
    loss_list = stored_vals["Losses"]

    nrep = min(len(auc_list), len(loss_list))
    out = []

    for r in range(nrep):
        auc_traj = torch.as_tensor(auc_list[r], dtype=torch.float32)
        loss_traj = torch.as_tensor(loss_list[r], dtype=torch.float32)

        L = min(auc_traj.numel(), loss_traj.numel())
        auc_traj = auc_traj[:L]
        loss_traj = loss_traj[:L]


        idx = nanargmin_abs_compat(loss_traj)

        if idx is None:
            out.append(torch.tensor(float("nan")))
        else:
            out.append(auc_traj[idx])

    return torch.stack(out)


# -----------------------
# plotting
# -----------------------
def plot_auc_vs_missingness_loss_select_to_pdf(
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
    fig, ax = plt.subplots(figsize=(4.8, 3.2))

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

            # 每个 repeat 选 loss 最小的 snapshot，再取该点的 AUC
            auc_sel = get_auc_selected_by_loss_min(stored_vals, prefer_abs=prefer_abs)  # (nrep,)

            m, lo, hi = ci95(auc_sel)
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
    ax.set_ylabel("AUC (loss-selected)")
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"✅ Saved PDF to: {out_pdf}")

# -----------------------
# run
# -----------------------
if __name__ == "__main__":
    ROOT = os.path.dirname(os.path.abspath(__file__))
    UP = os.path.abspath(os.path.join(ROOT, os.path.pardir, os.path.pardir))

    # ✅ 关键：save_path 要指向“这些 .pth 文件实际所在的目录”
    # 你截图里这些文件看起来在 SupportRecovery/OneBlockVariational 里（不是 IW/OneBlockPositiveNormal/10dim）
    save_path = Path(UP) / "simulated_data" / "SQR" / "SupportRecovery"

    out_pdf   = Path(UP) / "plots" / "SQR" / "SupportRecovery" / "AUC_vs_Missingness_loss_selected_4lines.pdf"

    print("save_path =", save_path)
    print("pth files (first 30) =", [p.name for p in sorted(save_path.glob("*.pth"))[:30]])

    # ✅ 四条线：对应你目录里的四种前缀
    methods = [
        "iwOneBlock",
        "iwStarPrec",
        "variationalOneBlock",
        "variationalStarPrec",
    ]
    labels = [
        "IW OneBlock (loss-selected)",
        "IW StARS-Prec (loss-selected)",
        "Variational OneBlock (loss-selected)",
        "Variational StARS-Prec (loss-selected)",
    ]
    colors = ["C0", "C1", "C2", "C3"]

    # ✅ 你有 0.1 ... 0.9
    missprobs = torch.arange(0.1, 1.0, 0.1)  # includes 0.9

    plot_auc_vs_missingness_loss_select_to_pdf(
        save_path=save_path,
        methods=methods,
        labels=labels,
        missprobs=missprobs,
        out_pdf=out_pdf,
        colors=colors,
        prefer_abs=True,  # 若 pth 里有 AUC_abs 则用它，否则用 AUC
    )
