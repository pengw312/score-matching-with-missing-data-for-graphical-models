# %%
from experiment_utils import my_g_weights, sqr_sample_x
import os
import torch
from torch import distributions as dists
from torch.optim import lr_scheduler  # noqa: F401
from tqdm import tqdm
import sys
# Add parent directory of this file to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from MSM.models import density_models as models  # noqa: E402
from MSM.models import variational_models as var_models  # noqa: E402
from MSM import runners  # noqa: E402
from MSM.utils import NaNModel  # noqa: E402
from MSM.utils import data as utils  # noqa: E402
# %%

save_path = os.path.join(
    os.path.pardir,
    os.path.pardir,
    "simulated_data",
    "SQR",
    "10DimStrongConnectionTruncated",
    "VarySampleSize",
)
os.makedirs(save_path, exist_ok=True)

iter = int(sys.argv[2])
# ####### Experiment 1 #########
dim = 3 #数据维度
sub_dim = dim - 1 #数据子维度
missing_prob = 0.2 #设置数据20%的数据缺失
nrep = int(sys.argv[1]) #从命令行参数重获取实验的重复次数
# Create additional covariance
A = torch.tensor([[1., 0.], [0.5, 0.5]])
nattempts = 10
sample_sizes = torch.tensor([20, 40, 60, 80, 100]) #设定不同的样本大小
sample_size = sample_sizes[iter] #选择对应iter的样本大小
print(sample_size)


training_args = {
    "nepochs": 10, #训练的总轮数
    "niters": 3, #每轮训练的迭代次数
    "snapshot_freq": 1, #每隔多少次保存一次模型快照
    "min_loss_val": -1e3, #损失值下限
    "max_loss_val": 1e3, #损失值上限
    "true_loss": False, #设置是否使用真实损失值
}
# Construct lists to store results
Means = [] #模型学习到的均值
Precisions = [] #模型学习到的精度
Losses = [] #模型损失
True_Means = [] #真实的均值
True_Covs = [] #真实的协方差

for i in tqdm(range(nrep)):
    temp_mean = torch.zeros(dim)+0.5 #创建一个维度为dim的均值向量，初始化为0.5
    sub_dim = dim - 1 #数据子维度为dim-1
    # Create sub covariance
    orthonormal = torch.linalg.qr(torch.randn(sub_dim, sub_dim))[0]
    #torch.randn(sub_dim, sub_dim) 生成一个sub_dim*sub_dim的随机矩阵，元素来自于标准正态分布
    #torch.linalg.qr对随机矩阵进行QR分解，返回两个矩阵Q和R，其中Q是正交矩阵，R是上三角矩阵。我们只取第一个输出。

    sub_cov = orthonormal @ torch.diag(torch.rand(sub_dim) + 0.5) @ orthonormal.T
    #torch.rand(sub_dim) + 0.5 生成一个长度为sub_dim的随机向量，元素在[0,1]范围内，并加上0.5,范围在[0.5,1.5]
    #torch.diag 将其生成对角矩阵
    #通过矩阵乘法生成协方差矩阵
    # Create additional covariance
    sub_cov2 = torch.zeros((dim, dim))
    #生成一个dim*dim的零矩阵，用于储存完整的协方差矩阵

    sub_cov2[:sub_dim, :][:, :sub_dim] = sub_cov
    #将sub_cov填充到sub_cov2的坐上部分
    sub_cov2[sub_dim, sub_dim] = sub_cov[0, 0]
    #将sub_cov的(0,0)元素放到sub_cov2对角线元素
    # Create relationship matrix
    A = torch.eye(dim)
    #创建一个dim*dim的单位矩阵A，对角线上元素为1
    A[sub_dim, 0] = 0.5
    A[sub_dim, sub_dim] = 0.5
    #将A中的(sub_dim,0),(sub_dim,sub_dim)两个元素设置成0.5
    # Construct full covariance
    temp_cov = A @ sub_cov2 @ A.T



    True_Means.append(temp_mean)
    True_Covs.append(temp_cov)

    # Set-up Truncation
    trunc_boundary = torch.stack([temp_mean - 1.65*torch.sqrt(torch.diag(temp_cov)),
                                  temp_mean + 1.65*torch.sqrt(torch.diag(temp_cov))], dim=0)
    #在行方向上进行堆叠，形成一个2*dim的张量，每个维度的截断边界是90%的数据范围
    dims_to_trunc = 3
    #只在前dims_to_trunc个维度上进行截断
    trunc_boundary_inf = trunc_boundary.clone()
    trunc_boundary_inf[0, dims_to_trunc:] = -torch.inf*torch.ones(dim-dims_to_trunc)
    # 将截断边界的后面部分设置为负无穷，确保在哪些被截断的维度上，数据不能超出定义的范围
    trunc_boundary = trunc_boundary[..., :dims_to_trunc]
    #将trunc_boundary调整为只包含前dims_to_trunc个维度的边界

    def truncfunc(x: torch.Tensor):
        distances = x[..., :dims_to_trunc]-trunc_boundary[0]
        capped_distances = my_g_weights(
            distances, 0.5)

        return torch.cat((capped_distances, torch.ones((*x.shape[:-1], dim-dims_to_trunc))), dim=-1)

    def truncfunc_masked(x: torch.Tensor, mask: torch.Tensor):
        return truncfunc(x)*(mask)

    def boundary_func(x: torch.Tensor):
        logics = utils.my_all(x[..., :dims_to_trunc] > trunc_boundary[0], dim=-1)
        return logics
#返回一个bool张量，表示每个数据点是否满足截断下限条件
    # Generate corrupted data
    X_untrunc = sqr_sample_x(K=temp_cov, n_samples=int(sample_size)*10, seed=123, eta=temp_mean)
    X = X_untrunc[boundary_func(X_untrunc)][:sample_size]
    mask = torch.bernoulli(torch.ones_like(X)-missing_prob)
    X_corrupted = X*mask

    # Run MLMC with random start. If model errors randomly choose new starting point
    for attempt in range(1000):
        start_mean = torch.randn(10)
        start_cov_sqrt = torch.randn(10, 10)
        start_prec = torch.inverse(start_cov_sqrt.T @ start_cov_sqrt)
        q_theta = models.SQRDensity(
            mean=start_mean, Precision=start_prec, boundary_func=boundary_func)
        p_phi = var_models.VariationalMLPTruncConstVarNormal(
            dim,  boundary_func=boundary_func, separate_boundary=False,
            std_lb=0.1, std_increase=0.1, hidden_dims=[20, 20])

        phi_optimizer = torch.optim.Adam(p_phi.parameters(), lr=0.01)
        theta_optimizer = torch.optim.Adam(q_theta.parameters(), lr=0.01)

        runner = runners.BiLevelMarginalTrunc(
            q_theta, p_phi, theta_optimizer, phi_optimizer, trunc_func=truncfunc_masked,
            elementwise_trunc=True, n_phi_step=2, do_iw=False, ncopies=10)

        runner.init_dataset(X_corrupted, mask, batch_size=100)
        runner.set_grad_opts(control_method="clip", max_norm=0.5, norm_type=2)
        try:
            runner.train(**training_args)
            # If loss too large run again
            if runner.stored_vals['Losses'][-1] > 1e2:
                raise NaNModel
            # Store results in lists
            Means.append(q_theta.mean.detach().clone())
            Precisions.append(q_theta.Precision.detach().clone())
            Losses.append(runner.stored_vals['Losses'][-1])
            break
        except NaNModel:
                print("NaNModel")
        except IndexError:
                print("IndexError")

    # Save results using torch.save
    torch.save({'Means': Means, 'Precisions': Precisions, 'Losses': Losses,
                'Sample sizes': sample_sizes, 'True Mean': True_Means, "True Covariance": True_Covs},
               os.path.join(save_path, f'variational_varyn_n={sample_size}.pt'))
