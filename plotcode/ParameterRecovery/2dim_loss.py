import os
import sys
import numpy as np
import torch
from matplotlib import pyplot as plt

# ---------------------------------------------------------------------
# 环境配置
# ---------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT)

from MSM.utils import data as utils
from MSM.utils import exact_KL, exact_score_loss

# ---------------------- 全局画图设置 ------------------------------
plt.rc("font", **{"family": "sans-serif"})
plt.rc("pdf", fonttype=42)
plt.rc("ps", fonttype=42)
plt.rcParams["figure.dpi"] = 140

UP = os.path.abspath(os.path.join(ROOT, os.path.pardir, os.path.pardir))
save_path = os.path.join(UP, "simulated_data", "SQR", "ParameterRecovery")


def load_errors_trunc():
    sample_sizes = [200, 400, 600, 800, 1000]
    methods = ["iwLogNormal", "iwSquare", "iwTruncatedNormal", "variationaltrunc"]
    names = ["Marg-IW (LogNormal)", "Marg-IW(SquareNormal)", "Marg-IW(TruncatedNormal)", "Marg-Var"]
    name_dict = dict(zip(methods, names))

    err_names = [
        "Bias Vector Distance (L2)",
        "Precision Distance (Frobenius)",
        "Fisher Divergence",
        "KL Divergence",
        "Losses"
    ]
    errors_dict = {name: {method: [] for method in methods} for name in err_names}

    for method in methods:
        for n in sample_sizes:
            path = os.path.join(save_path, f"{method}_varyn_n={n}.pt")
            if not os.path.exists(path):
                continue

            data = torch.load(path, weights_only=True)

            # 1. 提取并清洗 Losses
            all_losses = utils.recursive_tensorize(data["Losses"]).flatten()
            # 找到 Loss 最小的索引
            best_idx = torch.argmin(all_losses)

            # 2. 提取对应的 Mean 和 Precision (确保是一组参数)
            # 使用 [best_idx] 提取后，temp_mean 应为 (dim,), temp_prec 应为 (dim, dim)
            temp_mean = utils.recursive_tensorize(data["Means"])[best_idx]
            temp_prec = utils.recursive_tensorize(data["Precisions"])[best_idx]

            # 3. 提取真值 (重点修复：确保真值只有一份)
            # 即使真值被保存了 200 次，我们也只取第 1 次的值
            temp_true_mean = utils.recursive_tensorize(data["True Mean"])
            if temp_true_mean.ndim > 1: temp_true_mean = temp_true_mean[0]

            temp_true_cov = utils.recursive_tensorize(data["True Covariance"])
            if temp_true_cov.ndim > 2: temp_true_cov = temp_true_cov[0]

            true_prec = torch.linalg.inv(temp_true_cov)

            # --- 计算指标 ---
            # 确保计算前后的维度是单一的标量

            # L2 距离
            l2_dist = torch.linalg.norm(temp_mean - temp_true_mean)
            errors_dict["Bias Vector Distance (L2)"][method].append(l2_dist.item())

            # 精度矩阵距离
            prec_dist = torch.linalg.matrix_norm(temp_prec - true_prec)
            errors_dict["Precision Distance (Frobenius)"][method].append(prec_dist.item())

            # 费雪散度 (确保传入的是单个样本)
            f_div = exact_score_loss(
                temp_true_mean.unsqueeze(0), temp_mean.unsqueeze(0),
                temp_true_cov.unsqueeze(0), temp_prec.unsqueeze(0),
                give_prec=True
            )
            errors_dict["Fisher Divergence"][method].append(f_div.item())

            # KL 散度
            kl_div = exact_KL(
                temp_true_mean.unsqueeze(0), temp_mean.unsqueeze(0),
                temp_true_cov.unsqueeze(0), temp_prec.unsqueeze(0),
                give_prec=True
            )
            errors_dict["KL Divergence"][method].append(kl_div.item())

            # 记录最优 Loss
            errors_dict["Losses"][method].append(all_losses[best_idx].item())

        print(f"Loaded best results for {method}")

    return sample_sizes, errors_dict, name_dict


def plot_errors_trunc(sample_sizes, errors_dict, name_dict):
    plot_errors = [
        "Bias Vector Distance (L2)",
        "Precision Distance (Frobenius)",
        "Fisher Divergence",
        "KL Divergence",
    ]
    plot_methods = ["iwLogNormal", "iwSquare", "iwTruncatedNormal", "variationaltrunc"]
    colours = ["#2ecc71", "#e74c3c", "#3498db", "#f1c40f"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    axes = axes.flatten()

    out_dir = os.path.join(UP, "plots", "SQR", "ParameterRecovery", "2dim")
    os.makedirs(out_dir, exist_ok=True)

    for idx, err_name in enumerate(plot_errors):
        ax = axes[idx]
        for i, method in enumerate(plot_methods):
            y_values = errors_dict[err_name][method]
            if not y_values: continue

            ax.plot(
                sample_sizes[:len(y_values)],
                y_values,
                label=name_dict[method],
                marker='o',
                markersize=5,
                linewidth=1.8,
                color=colours[i],
                zorder=10 - i
            )

        ax.set_title(f"Min Loss: {err_name}", fontsize=12, fontweight='bold')
        ax.set_xlabel("Sample Size", fontsize=10)
        ax.set_ylabel("Error Value", fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.set_yscale('log')  # 参数恢复通常用对数坐标查看收敛

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.05),
               ncol=4, fontsize=11, frameon=False)

    out_path = os.path.join(out_dir, "best_loss_recovery.pdf")
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.show()
    print(f"Plot saved to: {out_path}")


if __name__ == "__main__":
    sample_sizes_tr, errors_dict_tr, name_dict_tr = load_errors_trunc()
    plot_errors_trunc(sample_sizes_tr, errors_dict_tr, name_dict_tr)