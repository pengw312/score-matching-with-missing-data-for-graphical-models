import pandas as pd
import numpy as np
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import plotly.colors as pc
import plotly.graph_objects as go
full_path = Path("../../simulated_data/SQR/ParameterRecovery/random_halving_scheduler/halving_iter=0_n=200_Ncand=900.csv")
df=pd.read_csv(full_path)

# Rung labels
rungs_sorted=sorted(df["rung"].unique().tolist())
rung_labels=[f"rung{int(r)}" if float(r).is_integer() else f"rung{r}" for r in rungs_sorted]
rung_map=dict(zip(rungs_sorted, rung_labels))
df["rung_label"]=df["rung"].map(rung_map)
df["rung_label"]=pd.Categorical(df["rung_label"], categories=rung_labels, ordered=True)

# Hyperparameters
discrete_hps = [c for c in ["ncopies","batch_size","max_norm","g_weight","phi_mean","phi_std","factor","patience"] if c in df.columns]

# ---------- Theme helpers ----------
BASE_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Inter, Arial, sans-serif", size=14),

)

def make_hover_text(row):
    parts = [
        f"<b>cfg_id</b>: {row.get('cfg_id')}",
        f"<b>rung</b>: {row.get('rung_label')}",
        f"<b>mean_precision_fro</b>: {row.get('mean_precision_fro'):.6g}" if pd.notna(row.get('mean_precision_fro')) else "<b>mean_precision_fro</b>: NA",
        f"<b>mean_precision_rel</b>: {row.get('mean_precision_rel'):.6g}" if pd.notna(row.get('mean_precision_rel')) else "<b>mean_precision_rel</b>: NA",
        f"<b>lr</b>: {row.get('lr'):.6g}" if pd.notna(row.get('lr')) else "<b>lr</b>: NA",
    ]
    if "mean_final_loss" in row.index:
        parts.append(f"<b>mean_final_loss</b>: {row.get('mean_final_loss'):.6g}" if pd.notna(row.get('mean_final_loss')) else "<b>mean_final_loss</b>: NA")
    for hp in discrete_hps:
        if hp in row.index:
            parts.append(f"<b>{hp}</b>: {row.get(hp)}")
    return "<br>".join(parts)

# -------------------------------------------------------------------
# 1) Pretty heatmap dashboard: 2x4 subplots (frequency)
# -------------------------------------------------------------------
# Prepare all pivots and global zmax for consistent colorscale
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# -------------------------------------------------------------------
# 1) Heatmap dashboard: 2x4 subplots (Relative Frequency)
# -------------------------------------------------------------------
heat_data = {}

for hp in discrete_hps:
    # 计算频数 (Calculate count)
    tmp = df.groupby(["rung_label", hp])["cfg_id"].nunique().reset_index(name="count")

    # y轴排序逻辑 (Y-axis ordering logic)
    vals = tmp[hp].dropna().unique()
    try:
        vals_sorted = sorted(vals.astype(float))
        y_order = [str(v) for v in vals_sorted]
        tmp["_val"] = tmp[hp].astype(float).map(lambda x: str(x))
    except Exception:
        y_order = sorted([str(v) for v in vals])
        tmp["_val"] = tmp[hp].astype(str)

    # 转换为透视表 (Convert to pivot table)
    pivot = tmp.pivot(index="_val", columns="rung_label", values="count").fillna(0)
    pivot = pivot.reindex(index=y_order)
    pivot = pivot.reindex(columns=rung_labels)

    # --- 核心修改：计算频率 (Calculate Relative Frequency) ---
    # 按列求和并相除，得到百分比 (Divide by column sum)
    pivot_freq = pivot.divide(pivot.sum(axis=0), axis=1).fillna(0)

    z = pivot_freq.values
    heat_data[hp] = dict(
        x=list(pivot_freq.columns.astype(str)),
        y=list(pivot_freq.index.astype(str)),
        z=z
    )

rows, cols = 2, 4
fig_heat = make_subplots(
    rows=rows, cols=cols,
    subplot_titles=[hp for hp in discrete_hps],
    horizontal_spacing=0.08, vertical_spacing=0.12
)

colorscale = "Blues"
i = 0
for r in range(1, rows + 1):
    for c in range(1, cols + 1):
        if i >= len(discrete_hps):
            break
        hp = discrete_hps[i]
        d = heat_data[hp]

        fig_heat.add_trace(
            go.Heatmap(
                x=d["x"], y=d["y"], z=d["z"],
                zmin=0, zmax=1.0,  # 频率范围固定为 0-1
                colorscale="Blues",
                zsmooth=False,
                xgap=2,
                ygap=2,
                showscale=(i == 0),
                colorbar=dict(
                    title="Freq",
                    tickformat=".0%",  # 颜色条显示百分比 (Percentage format)
                    len=0.85
                ) if i == 0 else None,
            ),
            row=r, col=c
        )

        fig_heat.update_yaxes(type='category',autorange="reversed", row=r, col=c, ticks="outside")
        fig_heat.update_xaxes(row=r, col=c, ticks="outside")
        i += 1

fig_heat.update_layout(
    **BASE_LAYOUT,
    title="Discrete Hyperparameters — Relative Frequency by Rung",
    height=880,
    width=1200,  # 设置宽度以适应 PDF 布局 (Set width for PDF layout)
)

heat_dashboard_pdf = "../../plots/SQR/ParameterRecovery/random_halving_scheduler/heatmap_dashboard.pdf"
fig_heat.write_image(heat_dashboard_pdf)


# -------------------------------------------------------------------
# 2) LR Distribution: Fixed Violin Plot (Log/Linear support)
# -------------------------------------------------------------------
import plotly.graph_objects as go

fig_lr = go.Figure()

# 颜色配置：学术蓝 (Science Blue)
main_blue = 'rgba(70, 130, 180, 0.8)'  # 边缘线颜色
fill_blue = 'rgba(173, 216, 230, 0.4)'  # 填充颜色，更浅更清爽

for label in rung_labels:
    df_sub = df[df["rung_label"] == label]

    fig_lr.add_trace(go.Violin(
        x=df_sub["rung_label"],
        y=df_sub["lr"],
        name=label,
        # --- 核心美化设置 ---
        box_visible=True,
        meanline_visible=True,
        points="all",
        pointpos=-1.5,  # 把散点移到左侧，不要叠在中间 (Shift points to side)
        jitter=0.2,  # 减小抖动，让点更聚拢
        marker=dict(size=3, opacity=0.3, color='grey'),  # 散点改用灰色，不抢主图视觉
        line_color=main_blue,  # 细线条颜色
        fillcolor=fill_blue,  # 浅色填充
        width=0.8,  # 调整宽度
        opacity=1,
        spanmode='hard',
    ))

fig_lr.update_layout(
    **BASE_LAYOUT,
    title=dict(text="Learning Rate Selection Trend", x=0.5, font=dict(size=20)),
    yaxis=dict(
        type="log",
        title="Learning Rate",
        gridcolor="rgba(200, 200, 200, 0.2)",  # 极其淡的网格线
        zeroline=False,
        dtick=1,  # 强制以 10 倍为单位显示刻度 (10^-4, 10^-3...)
    ),
    xaxis=dict(showgrid=False),
    plot_bgcolor='white',  # 纯白背景
    height=600,
    width=800,
    showlegend=False
)

# 保存 PDF
fig_lr.write_image("../../plots/SQR/ParameterRecovery/random_halving_scheduler/lr_violin_polished.pdf")

# -------------------------------------------------------------------
# 3) Pretty trajectories (improved): long figure + clearer spacing + filters
#    - background aggregated into ONE Scattergl trace (faster)
#    - TopK highlighted with hover
#    - dropdown filters: background subset + y-range (P95 zoom vs full)
# -------------------------------------------------------------------
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

final_rung = max(rungs_sorted)
df_final = df[df["rung"] == final_rung].copy()

# pick top K survivors by mean_precision_fro (lower better)
K = min(10, df_final["cfg_id"].nunique())
top_ids = (
    df_final.sort_values("mean_precision_fro")["cfg_id"]
    .drop_duplicates()
    .head(K)
    .astype(str)
    .tolist()
)

df["cfg_id_str"] = df["cfg_id"].astype(str)

# which cfg reaches which rung
cfg_max_rung = df.groupby("cfg_id_str")["rung"].max()
finalists_ids = set(cfg_max_rung[cfg_max_rung == final_rung].index.tolist())
if len(rungs_sorted) > 1:
    rung1 = rungs_sorted[1]
    promoted_ids = set(cfg_max_rung[cfg_max_rung >= rung1].index.tolist())
else:
    promoted_ids = set(cfg_max_rung.index.tolist())

all_ids = df["cfg_id_str"].unique().tolist()

def build_background_trace(cfg_ids, name):
    """Aggregate many trajectories into one Scattergl with None separators."""
    xs, ys = [], []
    for cfg in cfg_ids:
        sub = df[df["cfg_id_str"] == cfg].sort_values("rung_label")
        x = sub["rung_label"].astype(str).tolist()
        y = pd.to_numeric(sub["mean_precision_fro"], errors="coerce").tolist()
        # skip if empty / all nan
        if len(x) == 0 or all(pd.isna(yv) for yv in y):
            continue
        xs += x + [None]
        ys += y + [None]
    return go.Scattergl(
        x=xs, y=ys,
        mode="lines+markers",
        line=dict(color="rgba(0,0,0,0.10)", width=1),
        marker=dict(size=4, color="rgba(0,0,0,0.18)"),
        name=name,
        hoverinfo="skip",         # 背景不抢 hover
        showlegend=False,
        visible=True,
    )

# --- background subsets ---
bg_all = build_background_trace(all_ids, "bg_all")
bg_promoted = build_background_trace(list(promoted_ids), "bg_promoted")
bg_finalists = build_background_trace(list(finalists_ids), "bg_finalists")

# --- highlighted topK traces ---
palette = (
    px.colors.qualitative.Set2
    + px.colors.qualitative.Set3
    + px.colors.qualitative.Dark2
    + px.colors.qualitative.Bold
)

fig_traj = go.Figure()

# Add 3 background traces (only one visible at a time)
fig_traj.add_trace(bg_all)       # trace 0
fig_traj.add_trace(bg_promoted)  # trace 1
fig_traj.add_trace(bg_finalists) # trace 2
fig_traj.data[0].visible = True
fig_traj.data[1].visible = False
fig_traj.data[2].visible = False

# Add TopK traces (always visible)
for j, cfg in enumerate(top_ids):
    sub = df[df["cfg_id_str"] == cfg].sort_values("rung_label")
    x = sub["rung_label"].astype(str).tolist()
    y = pd.to_numeric(sub["mean_precision_fro"], errors="coerce").tolist()
    text = [make_hover_text(r) for _, r in sub.iterrows()]
    col = palette[j % len(palette)]

    fig_traj.add_trace(go.Scatter(
        x=x, y=y,
        mode="lines+markers",
        line=dict(color=col, width=3.2),
        marker=dict(size=9, color=col),
        text=text,
        hovertemplate="%{text}<extra></extra>",
        name=f"Top{K}: cfg {cfg}",
        showlegend=True,
        visible=True,
    ))

n_bg = 3
n_top = K
total_traces = n_bg + n_top

# -------- y-range presets (P95 zoom vs full) --------
y_all = pd.to_numeric(df["mean_precision_fro"], errors="coerce").dropna().values
if len(y_all) > 0:
    y_min = float(np.nanmin(y_all))
    y_p95 = float(np.nanpercentile(y_all, 95))
    y_max = float(np.nanmax(y_all))
else:
    y_min, y_p95, y_max = 0.0, 1.0, 1.0

# -------- dropdown 1: background subset --------
def vis_bg(idx_bg):
    # idx_bg: 0(all) / 1(promoted) / 2(finalists)
    vis = [False]*total_traces
    vis[idx_bg] = True
    for t in range(n_bg, total_traces):
        vis[t] = True  # TopK always on
    return vis

bg_buttons = [
    dict(
        label="Background: All cfgs",
        method="update",
        args=[{"visible": vis_bg(0)},
              {"title": f"mean_precision_fro trajectories — bg=All, highlight=Top{K}"}]
    ),
    dict(
        label="Background: Promoted to rung1+",
        method="update",
        args=[{"visible": vis_bg(1)},
              {"title": f"mean_precision_fro trajectories — bg=Promoted, highlight=Top{K}"}]
    ),
    dict(
        label="Background: Finalists (rung2)",
        method="update",
        args=[{"visible": vis_bg(2)},
              {"title": f"mean_precision_fro trajectories — bg=Finalists, highlight=Top{K}"}]
    ),
]

# -------- dropdown 2: y-range toggle --------
yrange_buttons = [
    dict(
        label="Y-range: Zoom (<= P95)",
        method="relayout",
        args=[{"yaxis.range": [y_min, y_p95]}]
    ),
    dict(
        label="Y-range: Full",
        method="relayout",
        args=[{"yaxis.range": [y_min, y_max]}]
    ),
]

# -------- layout: make it LONGER + more breathing room --------
fig_traj.update_layout(
    **BASE_LAYOUT,
    title=" ",
    width=1750,   # ✅ 拉长
    height=980,   # ✅ 拉高
    margin=dict(l=90, r=40, t=110, b=80),  # ✅ 更松
    xaxis=dict(
        title="rung",
        type="category",
        categoryorder="array",
        categoryarray=rung_labels,
        tickmode="array",
        tickvals=rung_labels,
        ticktext=rung_labels,
        tickfont=dict(size=14),
        showgrid=False,
    ),
    yaxis=dict(
        title="mean_precision_fro (lower=better)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.06)",
        zeroline=False,
        range=[y_min, y_p95],
        tickfont=dict(size=14),
    ),

    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0.0,
        font=dict(size=13),
    )

)

# ======= Save PDF only (no HTML / no index) =======
out_pdf = Path("../../plots/SQR/ParameterRecovery/random_halving_scheduler/trajectory_mean_precision_fro.pdf")
out_pdf.parent.mkdir(parents=True, exist_ok=True)

# 说明：PDF 是静态图，会导出“当前默认状态”（bg=All + y=Zoom<=P95）
fig_traj.write_image(
    str(out_pdf),
    width=1750,    # 拉长
    height=980,    # 拉高
    scale=2        # 更清晰（尤其文字/点）
)

print("Saved PDF:", out_pdf)
