import os
from pathlib import Path
import pandas as pd
import numpy as np
import torch

# =========================
# 0) 路径与文件配置
# =========================
DATA_DIR = Path(os.path.join(
    os.path.pardir,
    os.path.pardir,
    "real_world_experiments",
    "InsuranceLossData"
))

LOB_FILES = {
    "PP_Auto": "ppauto_pos.csv",
    "WorkersComp": "wkcomp_pos.csv",
    "CommercialAuto": "comauto_pos.csv",
    "MedMal": "medmal_pos.csv",
    "ProductLiab": "prodliab_pos.csv",
    "OtherLiab": "othliab_pos.csv",
}

# 你提供的真实列名映射：每个文件对应的 IncurLoss / EarnedPremNet 列
COLMAP = {
    "CommercialAuto": {"incur": "IncurLoss_C",  "prem": "EarnedPremNet_C"},
    "PP_Auto":        {"incur": "IncurLoss_B",  "prem": "EarnedPremNet_B"},
    "WorkersComp":    {"incur": "IncurLoss_D",  "prem": "EarnedPremNet_D"},
    "OtherLiab":      {"incur": "IncurLoss_h1", "prem": "EarnedPremNet_h1"},
    "ProductLiab":    {"incur": "IncurLoss_R1", "prem": "EarnedPremNet_R1"},
    "MedMal":         {"incur": "IncurLoss_F2", "prem": "EarnedPremNet_F2"},
}

LOB_PATHS = {lob: (DATA_DIR / fname) for lob, fname in LOB_FILES.items()}
ALL_LOBS = list(LOB_FILES.keys())

print("DATA_DIR:", DATA_DIR.resolve())

# =========================
# 1) 读入6个CSV -> 过滤 EP<=0 -> 只取 lag=10 -> 计算 X=sqrt(max(0, LR))
# =========================
all_long = []

for lob, path in LOB_PATHS.items():
    incur_col = COLMAP[lob]["incur"]
    prem_col  = COLMAP[lob]["prem"]

    df = pd.read_csv(path, usecols=[
        "GRCODE", "AccidentYear", "DevelopmentLag", incur_col, prem_col
    ])
    df["LOB"] = lob

    # 数值化
    for c in ["GRCODE", "AccidentYear", "DevelopmentLag", incur_col, prem_col]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["GRCODE", "AccidentYear", "DevelopmentLag", incur_col, prem_col])

    # 统一评估时点：lag==10
    df = df[df["DevelopmentLag"] == 10].copy()

    # 过滤无效暴露：EP<=0 直接丢弃（让 pivot 产生 NaN）
    df = df[df[prem_col] > 0].copy()

    # 计算损失率 + 截断负损失率 + sqrt
    lr = df[incur_col].to_numpy() / df[prem_col].to_numpy()
    lr = np.maximum(lr, 0.0)
    df["X"] = np.sqrt(lr)

    df["GRCODE"] = df["GRCODE"].astype(int)
    df["AccidentYear"] = df["AccidentYear"].astype(int)

    all_long.append(df[["GRCODE", "AccidentYear", "LOB", "X"]])

    print(f"{lob:15s} | kept_rows(lag10 & EP>0)={len(df):7d}")

long_df = pd.concat(all_long, ignore_index=True)

print("\n=== Long format preview ===")
print(long_df.head(10).to_string(index=False))
print("Long rows:", len(long_df))

# =========================
# 2) Pivot：公司+年度为行，险种为列，填 X；缺失保持 NaN
#    同一 (GRCODE, AccidentYear, LOB) 多行时，用 mean 聚合
# =========================
wide_df = (
    long_df
    .pivot_table(index=["GRCODE", "AccidentYear"], columns="LOB", values="X", aggfunc="mean")
    .reindex(columns=ALL_LOBS)  # 固定列顺序
    .reset_index()
)

print("\n=== Wide format preview ===")
print(wide_df.head(10).to_string(index=False))
print("Wide shape:", wide_df.shape)
print("\n=== NaN count per LOB column ===")
print(wide_df[ALL_LOBS].isna().sum().to_string())

# =========================
# 3) 输出 CSV
# =========================
out_csv = DATA_DIR / "sqrt_lr_final.csv"
wide_df.to_csv(out_csv, index=False)
print("\nSaved:", out_csv.resolve())

# =========================
# 4) 输出 pt
# =========================
X_np = wide_df[ALL_LOBS].to_numpy(dtype=np.float32)
mask_np = (~np.isnan(X_np)).astype(np.float32)
X_filled = np.nan_to_num(X_np,nan=0.0).astype(np.float32)
data_tensor = torch.from_numpy(X_filled)
mask_tensor = torch.from_numpy(mask_np)
grcode_tensor = torch.from_numpy(wide_df["GRCODE"].to_numpy(np.int64))
ay_tensor = torch.from_numpy(wide_df["AccidentYear"].to_numpy(np.int64))
out_pt = DATA_DIR / "sqrt_lr_lag10_tensor.pt"
torch.save(
    {
        "data": data_tensor,
        "mask": mask_tensor,
        "grcode": grcode_tensor,
        "accident_year": ay_tensor,
        "lob_names": ALL_LOBS,
        "note": "X = sqrt(max(0, IncurLoss/EarnedPremNet)) at DevelopmentLag==10; missing filled with 0; use mask to distinguish."
    },
    out_pt
)
print("\nSaved:", out_pt.resolve())
print("Tensor shapes:",
      "data", tuple(data_tensor.shape),
      "mask", tuple(mask_tensor.shape),
      "grcode", tuple(grcode_tensor.shape))
print("Observed rate:", mask_tensor.mean().item())
