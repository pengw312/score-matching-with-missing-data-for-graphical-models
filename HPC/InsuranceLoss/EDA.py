import os
from pathlib import Path
import pandas as pd
import numpy as np

# =========================
# 0) 你的路径配置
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

LOB_PATHS = {lob: (DATA_DIR / fname) for lob, fname in LOB_FILES.items()}

print("DATA_DIR:", DATA_DIR.resolve())

# =========================
# 1) 读入每个险种的 GRCODE 集合
# =========================
group_sets = {}
group_counts = {}

for lob, p in LOB_PATHS.items():
    df = pd.read_csv(p, usecols=["GRCODE"])
    df["GRCODE"] = pd.to_numeric(df["GRCODE"], errors="coerce")
    s = set(df["GRCODE"].dropna().astype(int).unique().tolist())
    group_sets[lob] = s
    group_counts[lob] = len(s)

print("\n=== #Groups (unique GRCODE) per LOB ===")
for lob in group_sets.keys():
    print(f"{lob:15s}: {group_counts[lob]:6d}")

# =========================
# 2) 全部交集 / 全部并集
# =========================
all_lobs = list(group_sets.keys())

union_all = set()
for lob in all_lobs:
    union_all |= group_sets[lob]

inter_all = None
for lob in all_lobs:
    inter_all = group_sets[lob] if inter_all is None else inter_all.intersection(group_sets[lob])

print("\n=== Union / Intersection across ALL 6 LOBs ===")
print("Union size:", len(union_all))
print("Intersection size:", len(inter_all) if inter_all is not None else 0)

# =========================
# 3) 两两重叠矩阵：交集数量 + Jaccard
# =========================
pair_inter = pd.DataFrame(index=all_lobs, columns=all_lobs, dtype=int)
pair_jacc = pd.DataFrame(index=all_lobs, columns=all_lobs, dtype=float)

for a in all_lobs:
    for b in all_lobs:
        ia = group_sets[a].intersection(group_sets[b])
        ua = group_sets[a].union(group_sets[b])
        pair_inter.loc[a, b] = len(ia)
        pair_jacc.loc[a, b] = (len(ia) / len(ua)) if len(ua) else np.nan

print("\n=== Pairwise intersection counts (#common GRCODEs) ===")
print(pair_inter.to_string())

print("\n=== Pairwise Jaccard similarity (|A∩B| / |A∪B|) ===")
print(pair_jacc.round(4).to_string())

# =========================
# 4) 每个险种“独有”的公司：只出现在该险种，不出现在其他任何险种
# =========================
print("\n=== Unique groups per LOB (present only in that LOB) ===")
for lob in all_lobs:
    others_union = set()
    for other in all_lobs:
        if other != lob:
            others_union |= group_sets[other]
    unique_only = group_sets[lob] - others_union
    print(f"{lob:15s}: unique_only={len(unique_only):4d}")
    # 打印前 30 个示例
    if len(unique_only) > 0:
        ex = sorted(list(unique_only))[:30]
        print("  examples:", ex)

# =========================
# 5) 公司出现次数：出现于多少个险种（1..6）
# =========================
# 构建“公司 -> 出现在哪些险种”的映射
company_to_lobs = {}
for lob in all_lobs:
    for g in group_sets[lob]:
        company_to_lobs.setdefault(g, set()).add(lob)

counts = pd.Series([len(v) for v in company_to_lobs.values()])
print("\n=== Distribution: a company appears in k LOBs ===")
print(counts.value_counts().sort_index().to_string())

# =========================
# 6) 列出“缺哪几个险种”的公司（最实用）
#    例如：只缺 MedMal 的公司、只缺 WorkersComp 的公司等
# =========================
print("\n=== Companies missing exactly one LOB (present in 5 of 6) ===")
missing_one = []
for g, lobs_present in company_to_lobs.items():
    if len(lobs_present) == 5:
        missing = [lob for lob in all_lobs if lob not in lobs_present]
        missing_one.append((g, missing[0]))
missing_one_df = pd.DataFrame(missing_one, columns=["GRCODE", "MissingLOB"]).sort_values(["MissingLOB", "GRCODE"])

print("Count:", len(missing_one_df))
if len(missing_one_df) > 0:
    print(missing_one_df["MissingLOB"].value_counts().to_string())
    print("\nFirst 50 rows:")
    print(missing_one_df.head(50).to_string(index=False))

print("\n=== Companies present in ALL 6 LOBs (intersection) ===")
if inter_all is None:
    print("0")
else:
    print("Count:", len(inter_all))
    print("Examples:", sorted(list(inter_all))[:50])
# =========================
# 7) 你要的 3 个交集：直接算、直接 print（不写函数、不存文件）
# =========================

# 1) 除去 OtherLiab，剩下五个险种的交集
lobs_wo_oth = [lob for lob in all_lobs if lob != "OtherLiab"]
inter_wo_oth = group_sets[lobs_wo_oth[0]].copy()
for lob in lobs_wo_oth[1:]:
    inter_wo_oth &= group_sets[lob]

print("\n=== (1) Intersection of 5 LOBs excluding OtherLiab ===")
print("Kept LOBs:", lobs_wo_oth)
print("Count:", len(inter_wo_oth))
print("GRCODEs:", sorted(inter_wo_oth))


# 2) 除去 MedMal，剩下五个险种的交集
lobs_wo_med = [lob for lob in all_lobs if lob != "MedMal"]
inter_wo_med = group_sets[lobs_wo_med[0]].copy()
for lob in lobs_wo_med[1:]:
    inter_wo_med &= group_sets[lob]

print("\n=== (2) Intersection of 5 LOBs excluding MedMal ===")
print("Kept LOBs:", lobs_wo_med)
print("Count:", len(inter_wo_med))
print("GRCODEs:", sorted(inter_wo_med))


# 3) 除去 OtherLiab + MedMal，剩下四个险种的交集
lobs_wo_oth_med = [lob for lob in all_lobs if lob not in ["OtherLiab", "MedMal"]]
inter_wo_oth_med = group_sets[lobs_wo_oth_med[0]].copy()
for lob in lobs_wo_oth_med[1:]:
    inter_wo_oth_med &= group_sets[lob]

print("\n=== (3) Intersection of 4 LOBs excluding OtherLiab and MedMal ===")
print("Kept LOBs:", lobs_wo_oth_med)
print("Count:", len(inter_wo_oth_med))
print("GRCODEs:", sorted(inter_wo_oth_med))

# =========================
# 7) 只保留 DevelopmentLag == 10，并分别输出 6 个 xlsx（保存在同一个文件夹）
# =========================
import pandas as pd

for lob, csv_path in LOB_PATHS.items():
    df = pd.read_csv(csv_path)

    # 数值化 + 筛选 lag==10
    df["DevelopmentLag"] = pd.to_numeric(df["DevelopmentLag"], errors="coerce")
    df_lag10 = df[df["DevelopmentLag"] == 10].copy()

    # 输出路径：和原 csv 同目录
    out_xlsx = DATA_DIR / f"{lob}_lag10.xlsx"

    # 写出
    df_lag10.to_excel(out_xlsx, index=False, engine="openpyxl")

    print(f"{lob:15s} | rows_total={len(df):7d} | rows_lag10={len(df_lag10):7d} | saved={out_xlsx.resolve()}")
