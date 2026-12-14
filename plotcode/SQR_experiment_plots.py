import os
import sys
import numpy as np
import torch
from matplotlib import pyplot as plt

# ---------------------------------------------------------------------
# 让 Python 能找到 MSM 这个包（假设本文件在 MSM 项目根目录或其子目录）
# ---------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT)

from MSM.utils import data as utils
from MSM.utils import exact_KL, exact_score_loss
from MSM.utils.data import get_ci


# ---------------------- 一些全局画图设置 ------------------------------
plt.rc("font", **{"family": "sans-serif"})
plt.rc("pdf", fonttype=42)
plt.rc("ps", fonttype=42)
plt.rcParams["figure.dpi"] = 140


# ---------------------------------------------------------------------
# 1. 读取 Normal Estimation 实验结果，并计算误差
# ---------------------------------------------------------------------
def load_errors_normal():
    """
    返回:
        sample_sizes: list[int]
        errors_dict:  dict[str -> dict[method -> list[Tensor]]]
            key 可能是：
            "Mean Distance (L2)"
            "Precision Distance (Frobenius)"
            "Fisher Divergence"
            "KL Divergence"
            "Losses"
    """
    sample_sizes = [200, 400, 600, 800, 1000]
    UP = os.path.abspath(os.path.join(ROOT, os.path.pardir))
    save_path = os.path.join(
        UP,
        "simulated_data",
        "NormalEstimation",
        "10DimStrongConnection",
        "VarySampleSize",
    )

    methods = ["iw", "em", "variational", "missdiff", "variationaltrunc"]
    names = [
        "Marg-IW (Ours)",
        "EM",
        "Marg-Var (Ours)",
        "Zeroed",
        "Marg-Var (Ours)",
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
            data = torch.load(path, weights_only=True)

            temp_mean = utils.recursive_tensorize(data["Means"])          # [R, d]
            temp_prec = utils.recursive_tensorize(data["Precisions"])     # [R, d, d]
            temp_true_mean = utils.recursive_tensorize(data["True Mean"]) # [d]
            temp_true_cov = utils.recursive_tensorize(data["True Covariance"])  # [d, d]

            # mean distance: || mu_hat - mu_true ||_2
            mean_dists[method].append(
                torch.linalg.norm(temp_mean - temp_true_mean, dim=-1)     # [R]
            )

            # precision distance: || K_hat - K_true ||_F
            true_prec = torch.linalg.inv(temp_true_cov)
            prec_dists[method].append(
                torch.linalg.matrix_norm(temp_prec - true_prec, dim=(1, 2))  # [R]
            )

            # Fisher divergence (exact score loss, Gaussian closed form)
            score_losses[method].append(
                exact_score_loss(
                    temp_true_mean, temp_mean, temp_true_cov, temp_prec, give_prec=True
                )  # [R]
            )

            # KL divergence (Gaussian closed form)
            kl_losses[method].append(
                exact_KL(
                    temp_true_mean, temp_mean, temp_true_cov, temp_prec, give_prec=True
                )  # [R]
            )

            # training losses (没用来画图，但保留)
            losses[method].append(utils.recursive_tensorize(data["Losses"]))

        print(f"Loaded normal results for method: {method}")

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
# 2. 用 errorbar 画 Normal Estimation 的图
# ---------------------------------------------------------------------
def plot_errors_normal(sample_sizes, errors_dict, name_dict):
    plot_errors = [
        "Mean Distance (L2)",
        "Precision Distance (Frobenius)",
        "Fisher Divergence",
        "KL Divergence",
    ]
    # 顺序和论文一致
    plot_methods = ["iw", "variationaltrunc", "missdiff", "em"]
    colours = ["C2", "C3", "C0", "C1"]

    out_dir = os.path.join(ROOT, "plots", "NormalEstimation")
    os.makedirs(out_dir, exist_ok=True)

    for err_name in plot_errors:
        fig, ax = plt.subplots(figsize=(4, 2.6))

        for i, method in enumerate(plot_methods):
            temp_list = []
            for j, n in enumerate(sample_sizes):
                data = errors_dict[err_name][method][j]

                data = data[data < 20]

                ci = get_ci(data, dim=-1).detach()
                temp_list.append(ci.clone())


            dist_cis = torch.stack(temp_list, dim=-1)
            means = dist_cis[0]
            lowers = dist_cis[1]

            yerr = (means - lowers).numpy()

            ax.errorbar(
                sample_sizes,
                means.numpy(),
                yerr=yerr,
                label=name_dict[method],
                fmt="-o",
                alpha=1,
                markersize=3,
                color=colours[i],
                zorder=5 - i,
            )

        ax.legend(fontsize=11)
        ax.axhline(0, color="red", linestyle="--")
        ax.set_xlabel("Sample Size", fontsize=14)
        ax.set_ylabel(err_name, fontsize=14)

        out_path = os.path.join(out_dir, f"{err_name}_10dim_randomcov.pdf")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved normal plot: {out_path}")


# ---------------------------------------------------------------------
# 3. 截断高斯实验：读取 + 画图（结构和上面几乎一样）
# ---------------------------------------------------------------------
def load_errors_trunc():
    #sample_sizes = [200, 400, 600, 800, 1000]
    sample_sizes = [200, 400, 600]
    UP = os.path.abspath(os.path.join(ROOT, os.path.pardir))
    save_path = os.path.join(
        UP,
        "simulated_data",
        "SQR",
        "10DimStrongConnectionTruncated",
        "VarySampleSize",
    )

    #methods = ["iw", "em", "variational", "missdiff"]
    methods = ["iw","variationaltrunc"]
    #names = ["Marg-IW (Ours)", "EM", "Marg-Var (Ours)", "Zeroed"]
    names = ["Marg-IW (Ours)", "Marg-Var (Ours)"]
    name_dict = dict(zip(methods, names))

    mean_dists = {method: [] for method in methods}
    prec_dists = {method: [] for method in methods}
    score_losses = {method: [] for method in methods}
    kl_losses = {method: [] for method in methods}
    losses = {method: [] for method in methods}

    for method in methods:
        for n in sample_sizes:
            path = os.path.join(save_path, f"{method}_varyn_n={n}.pt")
            data = torch.load(path, weights_only=True)

            temp_mean = utils.recursive_tensorize(data["Means"])
            temp_prec = utils.recursive_tensorize(data["Precisions"])
            temp_true_mean = utils.recursive_tensorize(data["True Mean"])
            temp_true_cov = utils.recursive_tensorize(data["True Covariance"])

            mean_dists[method].append(
                torch.linalg.norm(temp_mean - temp_true_mean, dim=-1)
            )

            true_prec = torch.linalg.inv(temp_true_cov)
            prec_dists[method].append(
                torch.linalg.matrix_norm(temp_prec - true_prec, dim=(1, 2))
            )

            score_losses[method].append(
                exact_score_loss(
                    temp_true_mean, temp_mean, temp_true_cov, temp_prec, give_prec=True
                )
            )

            kl_losses[method].append(
                exact_KL(
                    temp_true_mean, temp_mean, temp_true_cov, temp_prec, give_prec=True
                )
            )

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


def plot_errors_trunc(sample_sizes, errors_dict, name_dict):
    plot_errors = [
        "Mean Distance (L2)",
        "Precision Distance (Frobenius)",
        "Fisher Divergence",
        "KL Divergence",
    ]
    #plot_methods = ["iw", "variational", "missdiff", "em"]
    plot_methods = ["iw", "variationaltrunc"]
    colours = ["C2", "C3"]
    #colours = ["C2", "C3", "C0", "C1"]

    out_dir = os.path.join(ROOT, "plots", "SQR")
    os.makedirs(out_dir, exist_ok=True)

    for err_name in plot_errors:
        fig, ax = plt.subplots(figsize=(4, 2.6))
        for i, method in enumerate(plot_methods):
            temp_list = []
            for j, n in enumerate(sample_sizes):
                data = errors_dict[err_name][method][j]
                data = data[data < 20]
                ci = get_ci(data, dim=-1).detach()
                temp_list.append(ci.clone())
            dist_cis = torch.stack(temp_list, dim=-1)
            means = dist_cis[0]
            lowers = dist_cis[1]
            yerr = (means - lowers).numpy()

            ax.errorbar(
                sample_sizes,
                means.numpy(),
                yerr=yerr,
                label=name_dict[method],
                fmt="-o",
                alpha=1,
                markersize=3,
                color=colours[i],
                zorder=5 - i,
            )

        ax.legend(fontsize=11)
        ax.axhline(0, color="red", linestyle="--")
        ax.set_xlabel("Sample Size", fontsize=14)
        ax.set_ylabel(err_name, fontsize=14)

        out_path = os.path.join(out_dir, f"{err_name}_trunc10dim_randomcov.pdf")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved truncated plot: {out_path}")


# ---------------------------------------------------------------------
# 4. main：一次性生成所有图
# ---------------------------------------------------------------------
if __name__ == "__main__":
    # 普通高斯
    #sample_sizes, errors_dict, name_dict = load_errors_normal()
    #plot_errors_normal(sample_sizes, errors_dict, name_dict)

    # 截断高斯
    sample_sizes_tr, errors_dict_tr, name_dict_tr = load_errors_trunc()
    plot_errors_trunc(sample_sizes_tr, errors_dict_tr, name_dict_tr)










