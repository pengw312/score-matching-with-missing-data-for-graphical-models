import os
import sys
import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

# ---------------------------------------------------------------------
# 让 Python 能找到 MSM 这个包（假设本文件在 MSM 项目根目录或其子目录）
# ---------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT)

from MSM.utils import data as utils
from MSM.utils import exact_KL, exact_score_loss
from MSM.utils.data import get_ci


# =========================
# 0) 统一的论文风格绘图配置
# =========================
def set_pub_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "serif",          # 论文风格；如果你更喜欢无衬线可改成 "sans-serif"
        "mathtext.fontset": "stix",
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def safe_torch_load(path: str):
    """
    兼容不同 torch 版本：
    - 新版本支持 weights_only=True
    - 旧版本不支持时自动回退
    """
    try:
        return torch.load(path, weights_only=True)
    except TypeError:
        return torch.load(path)


def extract_ci(ci: torch.Tensor):
    """
    兼容 get_ci 输出格式：
    - 若为 [mean, lower] -> 返回 (mean, lower, None)
    - 若为 [mean, lower, upper] -> 返回 (mean, lower, upper)
    """
    ci = ci.detach().flatten()
    if ci.numel() >= 3:
        return ci[0], ci[1], ci[2]
    if ci.numel() == 2:
        return ci[0], ci[1], None
    raise ValueError(f"Unexpected CI shape from get_ci: {ci.shape}")


# ---------------------------------------------------------------------
# 全局路径
# ---------------------------------------------------------------------
UP = os.path.abspath(os.path.join(ROOT, os.path.pardir, os.path.pardir))
save_path = os.path.join(
    UP,
    "simulated_data",
    "NormalEstimation",
    "10DimStrongConnectionTruncated",
    "VarySampleSize",
)


# ---------------------------------------------------------------------
# 1) 截断高斯实验：读取误差
# ---------------------------------------------------------------------
def load_errors_trunc():
    sample_sizes = [200, 400, 600, 800, 1000]

    # Reproduce vs Original（四条线）
    methods = ["iw", "iw0", "variational", "variational0"]
    names = [
        "Marg-IW (Reproduce)", "Marg-IW (Original)",
        "Marg-Var (Reproduce)", "Marg-Var (Original)"
    ]
    name_dict = dict(zip(methods, names))

    mean_dists = {method: [] for method in methods}
    prec_dists = {method: [] for method in methods}
    score_losses = {method: [] for method in methods}
    kl_losses = {method: [] for method in methods}
    losses = {method: [] for method in methods}

    for method in methods:
        for n in sample_sizes:
            path = os.path.join(save_path, f"{method}_varyn_n={n}.pt")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing file: {path}")

            data = safe_torch_load(path)

            temp_mean = utils.recursive_tensorize(data["Means"])          # [R, d]
            temp_prec = utils.recursive_tensorize(data["Precisions"])     # [R, d, d]
            temp_true_mean = utils.recursive_tensorize(data["True Mean"]) # [d]
            temp_true_cov = utils.recursive_tensorize(data["True Covariance"])  # [d, d]

            # mean distance
            mean_dists[method].append(torch.linalg.norm(temp_mean - temp_true_mean, dim=-1))

            # precision distance
            true_prec = torch.linalg.inv(temp_true_cov)
            prec_dists[method].append(torch.linalg.matrix_norm(temp_prec - true_prec, dim=(1, 2)))

            # fisher divergence
            score_losses[method].append(
                exact_score_loss(temp_true_mean, temp_mean, temp_true_cov, temp_prec, give_prec=True)
            )

            # KL divergence
            kl_losses[method].append(
                exact_KL(temp_true_mean, temp_mean, temp_true_cov, temp_prec, give_prec=True)
            )

            # training losses
            losses[method].append(utils.recursive_tensorize(data["Losses"]))

        print(f"Loaded truncated results for method: {method}")

    errors = [mean_dists, prec_dists, score_losses, kl_losses, losses]
    ylabs = [
        "Mean Distance (L2)",
        "Precision Distance (Frobenius)",
        "Fisher Divergence",
        "KL Divergence",
        "Losses",
    ]
    errors_dict = dict(zip(ylabs, errors))

    return sample_sizes, errors_dict, name_dict


# ---------------------------------------------------------------------
# 2) 截断高斯：论文风格绘图
#     - 线条：IW/Var 用不同颜色
#     - reproduce vs original：线型/marker 区分
#     - 透明带：✅ 做法2（Original 统一灰色带；Reproduce 用方法颜色带）
# ---------------------------------------------------------------------
def plot_errors_trunc(sample_sizes, errors_dict, name_dict, clip_val=20.0):
    set_pub_style()

    plot_errors = [
        "Mean Distance (L2)",
        "Precision Distance (Frobenius)",
        "Fisher Divergence",
        "KL Divergence",
    ]

    plot_methods = ["iw", "iw0", "variational", "variational0"]

    # 线条颜色：IW 一种色，Var 一种色
    base_color = {
        "iw": "C2", "iw0": "C2",
        "variational": "C0", "variational0": "C0",
    }

    # reproduce: 实线 + 空心点；original: 虚线 + 实心点
    style = {
        "iw": dict(ls="-", marker="o", filled=False),
        "iw0": dict(ls="--", marker="o", filled=True),
        "variational": dict(ls="-", marker="s", filled=False),
        "variational0": dict(ls="--", marker="s", filled=True),
    }

    out_dir = os.path.join(UP, "plots", "NormalEstimation", "TruncatedCompare")
    os.makedirs(out_dir, exist_ok=True)

    for err_name in plot_errors:
        fig, ax = plt.subplots(figsize=(4.8, 3.1), constrained_layout=True)

        for method in plot_methods:
            means, lowers, uppers = [], [], []

            for j, n in enumerate(sample_sizes):
                data = errors_dict[err_name][method][j]
                if clip_val is not None:
                    data = data[data < clip_val]

                ci = get_ci(data, dim=-1)
                m, lo, up = extract_ci(ci)
                means.append(m)
                lowers.append(lo)
                uppers.append(up if up is not None else m)

            means = torch.stack(means).cpu().numpy()
            lowers = torch.stack(lowers).cpu().numpy()
            uppers = torch.stack(uppers).cpu().numpy()

            c = base_color[method]
            st = style[method]
            mfc = c if st["filled"] else "white"

            # ====== 透明带：做法2 ======
            # Original 的带子统一灰色；Reproduce 的带子跟线条颜色一致
            is_original = method.endswith("0")  # iw0 / variational0
            band_color = "0.5" if is_original else c   # 灰色可改 "0.7" 更浅
            band_alpha = 0.5 if is_original else 0.5
            band_zorder = 0 if is_original else 1      # 灰带更底层，避免盖住彩带

            ax.fill_between(
                sample_sizes, lowers, uppers,
                color=band_color, alpha=band_alpha,
                linewidth=0, zorder=band_zorder
            )

            # 线条永远在最上层
            ax.plot(
                sample_sizes, means,
                label=name_dict[method],
                linestyle=st["ls"],
                marker=st["marker"],
                markersize=4,
                linewidth=1.7,
                color=c,
                markerfacecolor=mfc,
                markeredgecolor=c,
                markeredgewidth=1.0,
                zorder=3,
            )

        ax.grid(True, which="major", axis="y", alpha=0.25)
        ax.set_axisbelow(True)

        ax.set_xlabel("Sample Size")
        ax.set_ylabel(err_name)

        ax.set_xticks(sample_sizes)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        ax.legend(frameon=False, loc="best")

        out_path = os.path.join(out_dir, f"{err_name}_trunc10dim_pub.pdf")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved truncated plot: {out_path}")


# ---------------------------------------------------------------------
# 3) main
# ---------------------------------------------------------------------
if __name__ == "__main__":
    sample_sizes_tr, errors_dict_tr, name_dict_tr = load_errors_trunc()
    plot_errors_trunc(sample_sizes_tr, errors_dict_tr, name_dict_tr, clip_val=20.0)

