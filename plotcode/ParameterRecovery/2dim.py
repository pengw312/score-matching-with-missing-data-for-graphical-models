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

UP = os.path.abspath(os.path.join(ROOT, os.path.pardir, os.path.pardir))
save_path = os.path.join(
        UP,
        "simulated_data",
        "SQR",
        "ParameterRecovery",
    )


def load_errors_trunc():
    #sample_sizes = [200, 400, 600, 800, 1000]
    sample_sizes = [200, 400, 600, 800, 1000]


    #methods = ["iw", "em", "variational", "missdiff"]
    methods = ["iwLogNormal","iwSquare","iwTruncatedNormal","variationaltrunc"]
    #names = ["Marg-IW (Ours)", "EM", "Marg-Var (Ours)", "Zeroed"]
    names = ["Marg-IW (LogNormal)","Marg-IW(SquareNormal)","Marg-IW(TruncatedNormal)","Marg-Var"]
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
        "Bias Vector Distance (L2)",
        "Precision Distance (Frobenius)",
        "Fisher Divergence",
        "KL Divergence",
        "Losses",
    ]
    errors_dict = dict(zip(ylabs, errors))

    return sample_sizes, errors_dict, name_dict


def plot_errors_trunc(sample_sizes, errors_dict, name_dict):
    plot_errors = [
        "Bias Vector Distance (L2)",
        "Precision Distance (Frobenius)",
        "Fisher Divergence",
        "KL Divergence",
    ]
    plot_methods = ["iwLogNormal", "iwSquare", "iwTruncatedNormal", "variationaltrunc"]
    colours = ["#2ecc71", "#e74c3c", "#3498db", "#f1c40f"]  # 使用更现代的配色

    # 创建 2x2 的画布
    # figsize (宽, 高) 设置大一些以保证清晰度
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    axes = axes.flatten()  # 将 2x2 矩阵展平为一维，方便循环遍历

    out_dir = os.path.join(UP, "plots", "SQR", "ParameterRecovery", "2dim")
    os.makedirs(out_dir, exist_ok=True)

    for idx, err_name in enumerate(plot_errors):
        ax = axes[idx]
        for i, method in enumerate(plot_methods):
            temp_list = []
            for j, n in enumerate(sample_sizes):
                data = errors_dict[err_name][method][j]
                # 剔除离群值 (Outliers) 以免拉伸坐标轴
                data = data[data < 20]
                ci = get_ci(data, dim=-1).detach()
                temp_list.append(ci.clone())

            dist_cis = torch.stack(temp_list, dim=-1)
            means = dist_cis[0].numpy()
            lowers = dist_cis[1].numpy()
            yerr = means - lowers

            ax.errorbar(
                sample_sizes,
                means,
                yerr=yerr,
                label=name_dict[method],
                fmt="-o",
                capsize=3,  # 误差棒末端短横线
                capthick=1,
                markersize=4,
                linewidth=1.5,
                color=colours[i],
                zorder=5 - i,
            )

        # 细节美化
        ax.set_title(err_name, fontsize=14, fontweight='bold')
        ax.set_xlabel("Sample Size", fontsize=12)
        ax.set_ylabel("Error Value", fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.6)  # 添加网格线 (Grid)
        ax.axhline(0, color="black", linestyle="-", alpha=0.3)  # 零线改为浅黑色更自然

    # 处理图例 (Legend)
    # 2x2 布局通常在底部放置一个统一的图例
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.05),
               ncol=4, fontsize=12, frameon=False)

    # 保存整张大图
    out_path = os.path.join(out_dir, "combined_2x2_results.pdf")
    # bbox_inches="tight" 确保保存时标签不被裁掉
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.show()
    print(f"Saved combined 2x2 plot: {out_path}")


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










