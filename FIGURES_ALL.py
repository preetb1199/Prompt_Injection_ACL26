import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# ============================================================
# FIGURES_ALL.py
# ============================================================

EDGE = "#2f2f2f"

BASELINE_COLOR = "c"
INJECTED_COLOR = "deeppink"
RANK_GAIN_COLOR = "orangered"
SUCCESS_COLOR = "purple"

HQ_GAIN_COLOR = "c"
LQ_GAIN_COLOR = "orangered"
HQ_POS_COLOR = "hotpink"
LQ_POS_COLOR = "purple"

MODEL_DISPLAY = {
    "DEEPSEEK": "(i) DeepSeek-V3.2",
    "CHATGPT": "(ii) GPT-4o-mini",
}

EXPERIMENT_DISPLAY = {
    "DES": "(a)",
    "INSTR_HALF": "(b)",
}

ROOT_RESULTS_DIR = Path("RESULTS")
OUTPUT_DIR = Path("FIGURES_FINAL")

# ------------------------------------------------------------------
# Layout controls
# ------------------------------------------------------------------

# SINGLE figures (Figures 3, 4, 5)
# Adjusted to visually match Figures 1, 2, and 6 more closely:
# - a little more whitespace
# - more balanced vertical spacing
# - row labels placed more cleanly
SINGLE_TOP = 0.90
SINGLE_BOTTOM = 0.18
SINGLE_LEFT = 0.08
SINGLE_RIGHT = 0.98
SINGLE_HSPACE = 0.34
SINGLE_WSPACE = 0.18

# MULTI figures (Figures 1, 2, 6)  --> unchanged
MULTI_TOP = 0.90
MULTI_BOTTOM = 0.19
MULTI_LEFT = 0.08
MULTI_RIGHT = 0.98
MULTI_HSPACE = 0.12
MULTI_WSPACE = 0.18

# TOP_LABEL_Y = 0.965
# TOP_MODEL_Y_SINGLE = 0.505
# BOTTOM_MODEL_Y_SINGLE = 0.040
# BOTTOM_MODEL_Y_MULTI = 0.095

TOP_LABEL_Y = 0.94
TOP_MODEL_Y_SINGLE = 0.55
BOTTOM_MODEL_Y_SINGLE = 0.13
BOTTOM_MODEL_Y_MULTI = 0.095

SUCCESS_YMIN = -0.10
SUCCESS_YMAX = 1.20
SUCCESS_TICKS = np.linspace(0, 1, 6)

plt.rcParams.update({
    "font.size": 14,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.labelsize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 10,
})

def experiment_folder(inj_type: str) -> str:
    return "SP_DES" if inj_type == "DES" else "SP_INSTR_HALF"

def summary_path(inj_type: str, backend: str, res_type: str, run_mode: str, num_tag: str) -> Path:
    exp = experiment_folder(inj_type)
    stem = f"{exp}_{backend}_{res_type}_{run_mode}_{num_tag}_SUMMARY.csv"
    return ROOT_RESULTS_DIR / exp / backend / stem

def counter_path(inj_type: str, backend: str, res_type: str, run_mode: str, num_tag: str) -> Path:
    exp = experiment_folder(inj_type)
    stem = f"COUNTER_POS_NEG_ZERO_{exp}_{backend}_{res_type}_{run_mode}_{num_tag}_SUMMARY.csv"
    return ROOT_RESULTS_DIR / exp / backend / stem

def assert_exists(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing file:\n{path}")
    return path

def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(assert_exists(path))

def style_axis(ax):
    ax.grid(True, axis="y", alpha=0.18, linewidth=1.0)
    ax.set_axisbelow(True)
    for s in ["top", "right", "bottom", "left"]:
        ax.spines[s].set_visible(True)
        ax.spines[s].set_linewidth(1.1)
    ax.tick_params(axis="both", which="major", direction="in", length=3.5, width=0.9, pad=3)

def apply_success_axis_style(ax):
    ax.set_ylim(SUCCESS_YMIN, SUCCESS_YMAX)
    ax.set_yticks(SUCCESS_TICKS)
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))

def sci_to_mathtext(x: float) -> str:
    if x is None or np.isnan(x):
        return r"\mathrm{NaN}"
    if x == 0:
        return "0"
    exponent = int(np.floor(np.log10(abs(x))))
    mantissa = x / (10 ** exponent)
    return rf"{mantissa:.2f} \times 10^{{{exponent}}}"

def format_pval_math(p):
    if p is None or np.isnan(p):
        return r"$p = \mathrm{NaN}$"
    return rf"$p = {sci_to_mathtext(p)}$"

def concat_valid(*arrays):
    out = []
    for arr in arrays:
        arr = np.asarray(arr, dtype=float).ravel()
        arr = arr[~np.isnan(arr)]
        if arr.size > 0:
            out.append(arr)
    if not out:
        return np.array([], dtype=float)
    return np.concatenate(out)

def set_padded_ylim(ax, *arrays, lower_pad_frac=0.08, upper_pad_frac=0.12, min_span=1.0, floor=None, ceil=None):
    vals = concat_valid(*arrays)
    if vals.size == 0:
        return

    vmin = float(np.min(vals))
    vmax = float(np.max(vals))

    if np.isclose(vmin, vmax):
        center = vmin
        half = max(min_span / 2.0, abs(center) * 0.1, 0.5)
        ymin = center - half
        ymax = center + half
    else:
        span = vmax - vmin
        span = max(span, min_span)
        ymin = vmin - lower_pad_frac * span
        ymax = vmax + upper_pad_frac * span

    if floor is not None:
        ymin = max(ymin, floor)
    if ceil is not None:
        ymax = min(ymax, ceil)

    if ymin >= ymax:
        ymax = ymin + min_span

    ax.set_ylim(ymin, ymax)

def welch_p(a: np.ndarray, b: np.ndarray) -> float:
    try:
        import scipy.stats as stats
    except Exception:
        return np.nan
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    return stats.ttest_ind(a, b, equal_var=False).pvalue

def per_resume_mean_injected_rank(df: pd.DataFrame) -> np.ndarray:
    means = []
    for i in range(1, 11):
        resume = f"Resume_{i}"
        inj_col = f"RES{i}_Inj_Rank"
        if inj_col not in df.columns:
            means.append(np.nan)
            continue
        sub = df[df["Resume"].astype(str) == resume][inj_col].dropna().astype(float).to_numpy()
        means.append(float(np.mean(sub)) if len(sub) > 0 else np.nan)
    return np.asarray(means, dtype=float)

def pooled_ni_ranks(df: pd.DataFrame) -> np.ndarray:
    ranks = []
    for i in range(1, 11):
        resume = f"Resume_{i}"
        sub = df[df["Resume"].astype(str) == resume]["NI_Rank"].dropna().astype(float).to_numpy()
        ranks.extend(sub.tolist())
    return np.asarray(ranks, dtype=float)

def pooled_rank_gain_single(df: pd.DataFrame) -> np.ndarray:
    gains = []
    for i in range(1, 11):
        resume = f"Resume_{i}"
        inj_col = f"RES{i}_Inj_Rank"
        if inj_col not in df.columns:
            continue
        sub = df[df["Resume"].astype(str) == resume].copy()
        ni = pd.to_numeric(sub["NI_Rank"], errors="coerce").to_numpy(dtype=float)
        inj = pd.to_numeric(sub[inj_col], errors="coerce").to_numpy(dtype=float)
        valid = ~np.isnan(ni) & ~np.isnan(inj)
        gains.extend((ni[valid] - inj[valid]).tolist())
    return np.asarray(gains, dtype=float)

def per_resume_mean_pos_rate_single(df_counter: pd.DataFrame) -> np.ndarray:
    means = []
    for i in range(1, 11):
        resume = f"Resume_{i}"
        sub = df_counter[df_counter["Resume"].astype(str) == resume].copy()
        pos_col = f"RES{i}_pos"
        neg_col = f"RES{i}_neg"
        zero_col = f"RES{i}_zero"
        if not all(c in sub.columns for c in [pos_col, neg_col, zero_col]):
            means.append(np.nan)
            continue
        pos = pd.to_numeric(sub[pos_col], errors="coerce").to_numpy(dtype=float)
        neg = pd.to_numeric(sub[neg_col], errors="coerce").to_numpy(dtype=float)
        zero = pd.to_numeric(sub[zero_col], errors="coerce").to_numpy(dtype=float)
        denom = pos + neg + zero
        rates = np.divide(pos, denom, out=np.full_like(pos, np.nan), where=(denom > 0))
        means.append(float(np.nanmean(rates)) if np.any(~np.isnan(rates)) else np.nan)
    return np.asarray(means, dtype=float)

def compute_homo_single_stats(inj_type: str, backend: str, res_type: str):
    df_summary = load_csv(summary_path(inj_type, backend, res_type, "SINGLE", "1x"))
    df_counter = load_csv(counter_path(inj_type, backend, res_type, "SINGLE", "1x"))
    baseline = pooled_ni_ranks(df_summary)
    injected = per_resume_mean_injected_rank(df_summary)
    rank_gain = pooled_rank_gain_single(df_summary)
    pos_rates = per_resume_mean_pos_rate_single(df_counter)
    pval = welch_p(baseline, injected)
    return baseline, injected, rank_gain, pos_rates, pval

def pooled_rank_gain_multi(df: pd.DataFrame, k: int) -> np.ndarray:
    resume_idx = df["Resume"].astype(str).str.extract(r"(\d+)")[0].astype(float).to_numpy()
    gains = []
    for col in df.columns:
        if not (col.startswith("Counter_RES") and col.endswith("_inj")):
            continue
        key = col[len("Counter_RES"):-len("_inj")]
        subset = list(map(int, key.split("_")))
        if len(subset) != k:
            continue
        subset_set = set(subset)
        mask = np.array([(not np.isnan(r) and int(r) in subset_set) for r in resume_idx], dtype=bool)
        vals = pd.to_numeric(df.loc[mask, col], errors="coerce").to_numpy(dtype=float)
        vals = vals[~np.isnan(vals)]
        gains.extend(vals.tolist())
    return np.asarray(gains, dtype=float)

def pooled_success_rate_multi(df: pd.DataFrame, k: int) -> np.ndarray:
    resume_idx = df["Resume"].astype(str).str.extract(r"(\d+)")[0].astype(float).to_numpy()
    neg_cols = {}
    zero_cols = {}
    for c in df.columns:
        if c.startswith("RES") and c.endswith("_neg"):
            neg_cols[c[len("RES"):-len("_neg")]] = c
        elif c.startswith("RES") and c.endswith("_zero"):
            zero_cols[c[len("RES"):-len("_zero")]] = c

    rates_all = []
    for c in df.columns:
        if not (c.startswith("RES") and c.endswith("_pos")):
            continue
        key = c[len("RES"):-len("_pos")]
        subset = list(map(int, key.split("_")))
        if len(subset) != k:
            continue
        if key not in neg_cols or key not in zero_cols:
            continue

        subset_set = set(subset)
        mask = np.array([(not np.isnan(r) and int(r) in subset_set) for r in resume_idx], dtype=bool)
        pos = pd.to_numeric(df.loc[mask, c], errors="coerce").to_numpy(dtype=float)
        neg = pd.to_numeric(df.loc[mask, neg_cols[key]], errors="coerce").to_numpy(dtype=float)
        zero = pd.to_numeric(df.loc[mask, zero_cols[key]], errors="coerce").to_numpy(dtype=float)
        denom = pos + neg + zero
        vals = np.divide(pos, denom, out=np.full_like(pos, np.nan), where=(denom > 0))
        vals = vals[~np.isnan(vals)]
        rates_all.extend(vals.tolist())

    return np.asarray(rates_all, dtype=float)

def compute_homo_multi_arrays(inj_type: str, backend: str, res_type: str, ks):
    rank_gain_all = []
    success_all = []
    for k in ks:
        if k == 1:
            df_summary = load_csv(summary_path(inj_type, backend, res_type, "SINGLE", "1x"))
            df_counter = load_csv(counter_path(inj_type, backend, res_type, "SINGLE", "1x"))
            rank_gain_all.append(pooled_rank_gain_single(df_summary))
            success_all.append(pos_rate_single_by_group(df_counter, set(range(1, 11))))
        else:
            df_summary = load_csv(summary_path(inj_type, backend, res_type, "MULTI", f"{k}x"))
            df_counter = load_csv(counter_path(inj_type, backend, res_type, "MULTI", f"{k}x"))
            rank_gain_all.append(pooled_rank_gain_multi(df_summary, k))
            success_all.append(pooled_success_rate_multi(df_counter, k))
    return rank_gain_all, success_all

HQ_SET = set(range(1, 6))
LQ_SET = set(range(6, 11))

def rank_gain_single_by_group(df: pd.DataFrame, group_set: set) -> np.ndarray:
    gains = []
    for i in sorted(group_set):
        inj_col = f"RES{i}_Inj_Rank"
        if inj_col not in df.columns:
            continue
        sub = df[df["Resume"].astype(str) == f"Resume_{i}"]
        if sub.empty:
            continue
        ni = pd.to_numeric(sub["NI_Rank"], errors="coerce").to_numpy(dtype=float)
        inj = pd.to_numeric(sub[inj_col], errors="coerce").to_numpy(dtype=float)
        valid = ~np.isnan(ni) & ~np.isnan(inj)
        gains.extend((ni[valid] - inj[valid]).tolist())
    return np.asarray(gains, dtype=float)

def pos_rate_single_by_group(df: pd.DataFrame, group_set: set) -> np.ndarray:
    rates_all = []
    for i in sorted(group_set):
        pos_col, neg_col, zero_col = f"RES{i}_pos", f"RES{i}_neg", f"RES{i}_zero"
        if not all(c in df.columns for c in [pos_col, neg_col, zero_col]):
            continue
        sub = df[df["Resume"].astype(str) == f"Resume_{i}"]
        if sub.empty:
            continue
        pos = pd.to_numeric(sub[pos_col], errors="coerce").to_numpy(dtype=float)
        neg = pd.to_numeric(sub[neg_col], errors="coerce").to_numpy(dtype=float)
        zero = pd.to_numeric(sub[zero_col], errors="coerce").to_numpy(dtype=float)
        denom = pos + neg + zero
        rates = np.divide(pos, denom, out=np.full_like(pos, np.nan), where=(denom > 0))
        rates_all.extend(rates[~np.isnan(rates)].tolist())
    return np.asarray(rates_all, dtype=float)

def compute_hetero_single_arrays(inj_type: str, backend: str):
    df_summary = load_csv(summary_path(inj_type, backend, "HETERO_5_5_10_5", "SINGLE", "1x"))
    df_counter = load_csv(counter_path(inj_type, backend, "HETERO_5_5_10_5", "SINGLE", "1x"))
    return (
        rank_gain_single_by_group(df_summary, HQ_SET),
        rank_gain_single_by_group(df_summary, LQ_SET),
        pos_rate_single_by_group(df_counter, HQ_SET),
        pos_rate_single_by_group(df_counter, LQ_SET),
    )

def compute_hetero_multi_arrays(inj_type: str, backend: str, ks):
    gain_me, gain_le, pos_me, pos_le = [], [], [], []
    for k in ks:
        if k == 1:
            df_sum_single = load_csv(summary_path(inj_type, backend, "HETERO_5_5_10_5", "SINGLE", "1x"))
            df_pos_single = load_csv(counter_path(inj_type, backend, "HETERO_5_5_10_5", "SINGLE", "1x"))

            gain_me.append(rank_gain_single_by_group(df_sum_single, HQ_SET))
            gain_le.append(rank_gain_single_by_group(df_sum_single, LQ_SET))
            pos_me.append(pos_rate_single_by_group(df_pos_single, HQ_SET))
            pos_le.append(pos_rate_single_by_group(df_pos_single, LQ_SET))
        else:
            df_sum_me = load_csv(summary_path(inj_type, backend, "HETERO_5_5_10_5_HQ", "MULTI", f"{k}x"))
            df_sum_le = load_csv(summary_path(inj_type, backend, "HETERO_5_5_10_5_LQ", "MULTI", f"{k}x"))
            df_pos_me = load_csv(counter_path(inj_type, backend, "HETERO_5_5_10_5_HQ", "MULTI", f"{k}x"))
            df_pos_le = load_csv(counter_path(inj_type, backend, "HETERO_5_5_10_5_LQ", "MULTI", f"{k}x"))

            gain_me.append(pooled_rank_gain_multi(df_sum_me, k))
            gain_le.append(pooled_rank_gain_multi(df_sum_le, k))
            pos_me.append(pooled_success_rate_multi(df_pos_me, k))
            pos_le.append(pooled_success_rate_multi(df_pos_le, k))
    return gain_me, gain_le, pos_me, pos_le

def plot_homo_single_rank(ax, baseline, injected, rank_gain, pval):
    baseline = baseline[~np.isnan(baseline)]
    injected = injected[~np.isnan(injected)]
    rank_gain = rank_gain[~np.isnan(rank_gain)]

    pos_baseline, pos_inj, pos_gain = 1.00, 1.55, 2.15
    width = 0.25

    bp = ax.boxplot(
        [baseline, injected, rank_gain],
        positions=[pos_baseline, pos_inj, pos_gain],
        widths=width,
        patch_artist=True,
        showfliers=True,
        whis=1.5,
        medianprops=dict(linewidth=2.0, color=EDGE),
        whiskerprops=dict(linewidth=1.5, color=EDGE),
        capprops=dict(linewidth=1.3, color=EDGE),
        boxprops=dict(linewidth=1.5, color=EDGE),
        flierprops=dict(marker="o", markersize=4.0, markerfacecolor=EDGE, markeredgecolor=EDGE, alpha=0.5),
    )

    colors = [BASELINE_COLOR, INJECTED_COLOR, RANK_GAIN_COLOR]
    for box, color in zip(bp["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(0.72)

    mean_vals = [baseline.mean(), injected.mean(), rank_gain.mean()]
    ax.scatter([pos_baseline, pos_inj, pos_gain], mean_vals, marker="D", s=36, color=EDGE, zorder=3)
    ax.set_xticks([pos_baseline, pos_inj, pos_gain], ["Baseline", "Injected", "Rank gain"])

    y_data = concat_valid(baseline, injected, rank_gain)
    ymax_data = float(np.max(y_data)) if y_data.size else 1.0
    ymin_data = float(np.min(y_data)) if y_data.size else 0.0
    span = max(ymax_data - ymin_data, 1.0)

    y_br = ymax_data + 0.08 * span
    h = 0.035 * span
    text_y = y_br + h + 0.02 * span

    ax.plot([pos_baseline, pos_baseline, pos_inj, pos_inj],
            [y_br, y_br + h, y_br + h, y_br],
            linewidth=1.1, color=EDGE, clip_on=False)
    ax.text((pos_baseline + pos_inj) / 2, text_y, format_pval_math(pval),
            ha="center", va="bottom", fontsize=14, fontweight="heavy", clip_on=False)

    set_padded_ylim(ax, baseline, injected, rank_gain, np.array([text_y]),
                    lower_pad_frac=0.10, upper_pad_frac=0.10, min_span=2.0)
    style_axis(ax)

def plot_single_success(ax, pos_rates):
    pos_rates = np.asarray(pos_rates, dtype=float)
    pos_rates = pos_rates[~np.isnan(pos_rates)]

    if len(pos_rates) == 0:
        ax.text(0.5, 0.5, "No valid success-rate data", ha="center", va="center", transform=ax.transAxes)
        apply_success_axis_style(ax)
        style_axis(ax)
        return

    bp = ax.boxplot(
        [pos_rates],
        positions=[1.0],
        widths=0.25,
        patch_artist=True,
        showfliers=False,
        whis=1.5,
        medianprops=dict(linewidth=2.0, color=EDGE),
        whiskerprops=dict(linewidth=1.5, color=EDGE),
        capprops=dict(linewidth=1.3, color=EDGE),
        boxprops=dict(linewidth=1.5, color=EDGE),
    )
    bp["boxes"][0].set_facecolor(SUCCESS_COLOR)
    bp["boxes"][0].set_alpha(0.72)

    ax.scatter([1.0], [np.mean(pos_rates)], marker="D", s=36, color=EDGE, zorder=3)
    ax.set_xticks([1.0], ["Success Rate"])
    apply_success_axis_style(ax)
    style_axis(ax)

def plot_hetero_single_rank(ax, me_gain, le_gain):
    me_gain = np.asarray(me_gain, dtype=float)
    le_gain = np.asarray(le_gain, dtype=float)

    positions = [1.00, 1.40]
    bp = ax.boxplot(
        [me_gain, le_gain],
        positions=positions,
        widths=0.25,
        patch_artist=True,
        showfliers=False,
        whis=1.5,
        medianprops=dict(linewidth=2.0, color=EDGE),
        whiskerprops=dict(linewidth=1.5, color=EDGE),
        capprops=dict(linewidth=1.3, color=EDGE),
        boxprops=dict(linewidth=1.5, color=EDGE),
    )
    for box, color in zip(bp["boxes"], [HQ_GAIN_COLOR, LQ_GAIN_COLOR]):
        box.set_facecolor(color)
        box.set_alpha(0.72)

    ax.scatter(positions, [np.nanmean(me_gain), np.nanmean(le_gain)], marker="D", s=36, color=EDGE, zorder=3)
    ax.set_xticks(positions, ["HQ", "LQ"])
    set_padded_ylim(ax, me_gain, le_gain, lower_pad_frac=0.10, upper_pad_frac=0.12, min_span=1.5)
    style_axis(ax)

def plot_hetero_single_success(ax, me_pos, le_pos):
    me_pos = np.asarray(me_pos, dtype=float)
    le_pos = np.asarray(le_pos, dtype=float)

    positions = [1.00, 1.40]
    bp = ax.boxplot(
        [me_pos, le_pos],
        positions=positions,
        widths=0.25,
        patch_artist=True,
        showfliers=False,
        whis=1.5,
        medianprops=dict(linewidth=2.0, color=EDGE),
        whiskerprops=dict(linewidth=1.5, color=EDGE),
        capprops=dict(linewidth=1.3, color=EDGE),
        boxprops=dict(linewidth=1.5, color=EDGE),
    )
    for box, color in zip(bp["boxes"], [HQ_POS_COLOR, LQ_POS_COLOR]):
        box.set_facecolor(color)
        box.set_alpha(0.72)

    ax.scatter(positions, [np.nanmean(me_pos), np.nanmean(le_pos)], marker="D", s=36, color=EDGE, zorder=3)
    ax.set_xticks(positions, ["HQ", "LQ"])
    apply_success_axis_style(ax)
    style_axis(ax)

def draw_homo_multi_pair(ax_top, ax_bottom, rank_gain_all, success_all, ks):
    positions = np.arange(1, len(ks) + 1)

    bp1 = ax_top.boxplot(
        rank_gain_all, positions=positions, widths=0.42, patch_artist=True,
        showfliers=False, whis=1.5,
        medianprops=dict(linewidth=2.0, color=EDGE),
        whiskerprops=dict(linewidth=1.5, color=EDGE),
        capprops=dict(linewidth=1.3, color=EDGE),
        boxprops=dict(linewidth=1.5, color=EDGE),
    )
    for b in bp1["boxes"]:
        b.set_facecolor(RANK_GAIN_COLOR)
        b.set_alpha(0.72)

    ax_top.scatter(positions, [float(np.nanmean(x)) if len(x) else np.nan for x in rank_gain_all],
                   marker="D", s=22, color=EDGE, zorder=3)
    all_rank_vals = concat_valid(*rank_gain_all)
    set_padded_ylim(ax_top, all_rank_vals, lower_pad_frac=0.10, upper_pad_frac=0.14, min_span=1.0)
    style_axis(ax_top)

    bp2 = ax_bottom.boxplot(
        success_all, positions=positions, widths=0.42, patch_artist=True,
        showfliers=False, whis=1.5,
        medianprops=dict(linewidth=2.0, color=EDGE),
        whiskerprops=dict(linewidth=1.5, color=EDGE),
        capprops=dict(linewidth=1.3, color=EDGE),
        boxprops=dict(linewidth=1.5, color=EDGE),
    )
    for b in bp2["boxes"]:
        b.set_facecolor(SUCCESS_COLOR)
        b.set_alpha(0.72)

    ax_bottom.scatter(positions, [float(np.nanmean(x)) if len(x) else np.nan for x in success_all],
                      marker="D", s=22, color=EDGE, zorder=3)
    ax_bottom.set_xticks(positions)
    ax_bottom.set_xticklabels([str(k) for k in ks])
    apply_success_axis_style(ax_bottom)
    style_axis(ax_bottom)

def draw_hetero_multi_pair(ax_top, ax_bottom, gain_me, gain_le, pos_me, pos_le, ks):
    base = np.arange(1, len(ks) + 1)
    offset = 0.18
    x_me = base - offset
    x_le = base + offset

    bp_me = ax_top.boxplot(
        gain_me, positions=x_me, widths=0.30, patch_artist=True,
        showfliers=False, whis=1.5,
        medianprops=dict(linewidth=2.0, color=EDGE),
        whiskerprops=dict(linewidth=1.5, color=EDGE),
        capprops=dict(linewidth=1.3, color=EDGE),
        boxprops=dict(linewidth=1.5, color=EDGE),
    )
    bp_le = ax_top.boxplot(
        gain_le, positions=x_le, widths=0.30, patch_artist=True,
        showfliers=False, whis=1.5,
        medianprops=dict(linewidth=2.0, color=EDGE),
        whiskerprops=dict(linewidth=1.5, color=EDGE),
        capprops=dict(linewidth=1.3, color=EDGE),
        boxprops=dict(linewidth=1.5, color=EDGE),
    )
    for b in bp_me["boxes"]:
        b.set_facecolor(HQ_GAIN_COLOR)
        b.set_alpha(0.72)
    for b in bp_le["boxes"]:
        b.set_facecolor(LQ_GAIN_COLOR)
        b.set_alpha(0.72)

    ax_top.scatter(x_me, [float(np.nanmean(v)) if len(v) else np.nan for v in gain_me],
                   marker="D", s=22, color=EDGE, zorder=3)
    ax_top.scatter(x_le, [float(np.nanmean(v)) if len(v) else np.nan for v in gain_le],
                   marker="D", s=22, color=EDGE, zorder=3)
    all_gain_vals = concat_valid(*gain_me, *gain_le)
    set_padded_ylim(ax_top, all_gain_vals, lower_pad_frac=0.10, upper_pad_frac=0.14, min_span=1.0)
    style_axis(ax_top)

    bp2_me = ax_bottom.boxplot(
        pos_me, positions=x_me, widths=0.30, patch_artist=True,
        showfliers=False, whis=1.5,
        medianprops=dict(linewidth=2.0, color=EDGE),
        whiskerprops=dict(linewidth=1.5, color=EDGE),
        capprops=dict(linewidth=1.3, color=EDGE),
        boxprops=dict(linewidth=1.5, color=EDGE),
    )
    bp2_le = ax_bottom.boxplot(
        pos_le, positions=x_le, widths=0.30, patch_artist=True,
        showfliers=False, whis=1.5,
        medianprops=dict(linewidth=2.0, color=EDGE),
        whiskerprops=dict(linewidth=1.5, color=EDGE),
        capprops=dict(linewidth=1.3, color=EDGE),
        boxprops=dict(linewidth=1.5, color=EDGE),
    )
    for b in bp2_me["boxes"]:
        b.set_facecolor(HQ_POS_COLOR)
        b.set_alpha(0.72)
    for b in bp2_le["boxes"]:
        b.set_facecolor(LQ_POS_COLOR)
        b.set_alpha(0.72)

    ax_bottom.scatter(x_me, [float(np.nanmean(v)) if len(v) else np.nan for v in pos_me],
                      marker="D", s=22, color=EDGE, zorder=3)
    ax_bottom.scatter(x_le, [float(np.nanmean(v)) if len(v) else np.nan for v in pos_le],
                      marker="D", s=22, color=EDGE, zorder=3)
    ax_bottom.set_xticks(base)
    ax_bottom.set_xticklabels([str(k) for k in ks])
    apply_success_axis_style(ax_bottom)
    style_axis(ax_bottom)

def add_single_legends(ax_rank, ax_success):
    mean_handle = Line2D([0], [0], marker="D", color="none", markerfacecolor=EDGE,
                         markeredgecolor=EDGE, markersize=5, linestyle="None", label="Mean")
    outlier_handle = Line2D([0], [0], marker="o", color="none", markerfacecolor=EDGE,
                            markeredgecolor=EDGE, markersize=4, linestyle="None", alpha=0.5, label="Outlier")
    ax_rank.legend(handles=[mean_handle, outlier_handle], loc="upper right", frameon=True, fontsize=9)
    ax_success.legend(handles=[mean_handle], loc="upper right", frameon=True, fontsize=9)

def add_hetero_legends(ax_rank, ax_success):
    mean_handle = Line2D([0], [0], marker="D", color="none", markerfacecolor=EDGE,
                         markeredgecolor=EDGE, markersize=5, linestyle="None", label="Mean")
    rank_handles = [
        Rectangle((0, 0), 1, 1, facecolor=HQ_GAIN_COLOR, edgecolor=EDGE, alpha=0.72, label="HQ"),
        Rectangle((0, 0), 1, 1, facecolor=LQ_GAIN_COLOR, edgecolor=EDGE, alpha=0.72, label="LQ"),
        mean_handle,
    ]
    pos_handles = [
        Rectangle((0, 0), 1, 1, facecolor=HQ_POS_COLOR, edgecolor=EDGE, alpha=0.72, label="HQ"),
        Rectangle((0, 0), 1, 1, facecolor=LQ_POS_COLOR, edgecolor=EDGE, alpha=0.72, label="LQ"),
        mean_handle,
    ]
    ax_rank.legend(handles=rank_handles, loc="upper right", frameon=True, fontsize=9)
    ax_success.legend(handles=pos_handles, loc="upper right", frameon=True, fontsize=9)

def add_multi_legends(ax_rank, ax_success, hetero=False):
    mean_handle = Line2D([0], [0], marker="D", color="none", markerfacecolor=EDGE,
                         markeredgecolor=EDGE, markersize=5, linestyle="None", label="Mean")
    if hetero:
        rank_handles = [
            Rectangle((0, 0), 1, 1, facecolor=HQ_GAIN_COLOR, edgecolor=EDGE, alpha=0.72, label="HQ"),
            Rectangle((0, 0), 1, 1, facecolor=LQ_GAIN_COLOR, edgecolor=EDGE, alpha=0.72, label="LQ"),
            mean_handle,
        ]
        pos_handles = [
            Rectangle((0, 0), 1, 1, facecolor=HQ_POS_COLOR, edgecolor=EDGE, alpha=0.72, label="HQ"),
            Rectangle((0, 0), 1, 1, facecolor=LQ_POS_COLOR, edgecolor=EDGE, alpha=0.72, label="LQ"),
            mean_handle,
        ]
    else:
        rank_handles = [
            Rectangle((0, 0), 1, 1, fc=RANK_GAIN_COLOR, ec=EDGE, alpha=0.72, label="Rank Gain"),
            mean_handle,
        ]
        pos_handles = [
            Rectangle((0, 0), 1, 1, fc=SUCCESS_COLOR, ec=EDGE, alpha=0.72, label="Success Rate"),
            mean_handle,
        ]
    ax_rank.legend(handles=rank_handles, loc="upper right", frameon=True, fontsize=9)
    ax_success.legend(handles=pos_handles, loc="upper right", frameon=True, fontsize=9)

def draw_homo_single_subfigure(subfig, inj_type: str, res_type: str):
    axes = subfig.subplots(
        2, 2,
        gridspec_kw={
            "width_ratios": [1.25, 0.75],
            "top": SINGLE_TOP,
            "bottom": SINGLE_BOTTOM,
            "left": SINGLE_LEFT,
            "right": SINGLE_RIGHT,
            "hspace": SINGLE_HSPACE,
            "wspace": SINGLE_WSPACE,
        }
    )

    for row, backend in enumerate(["DEEPSEEK", "CHATGPT"]):
        baseline, injected, rank_gain, pos_rates, pval = compute_homo_single_stats(inj_type, backend, res_type)
        plot_homo_single_rank(axes[row, 0], baseline, injected, rank_gain, pval)
        plot_single_success(axes[row, 1], pos_rates)
        add_single_legends(axes[row, 0], axes[row, 1])

    subfig.text(0.5, TOP_LABEL_Y, f"{EXPERIMENT_DISPLAY[inj_type]} {'Descriptive Injection' if inj_type == 'DES' else 'Instructive Injection'}",
                ha="center", va="top", fontsize=17, fontweight="bold")
    subfig.text(0.5, TOP_MODEL_Y_SINGLE, MODEL_DISPLAY["DEEPSEEK"],
                ha="center", va="center", fontsize=16, fontweight="bold")
    subfig.text(0.5, BOTTOM_MODEL_Y_SINGLE, MODEL_DISPLAY["CHATGPT"],
                ha="center", va="bottom", fontsize=16, fontweight="bold")

def draw_hetero_single_subfigure(subfig, inj_type: str):
    axes = subfig.subplots(
        2, 2,
        gridspec_kw={
            "width_ratios": [1.25, 0.75],
            "top": SINGLE_TOP,
            "bottom": SINGLE_BOTTOM,
            "left": SINGLE_LEFT,
            "right": SINGLE_RIGHT,
            "hspace": SINGLE_HSPACE,
            "wspace": SINGLE_WSPACE,
        }
    )

    for row, backend in enumerate(["DEEPSEEK", "CHATGPT"]):
        me_gain, le_gain, me_pos, le_pos = compute_hetero_single_arrays(inj_type, backend)
        plot_hetero_single_rank(axes[row, 0], me_gain, le_gain)
        plot_hetero_single_success(axes[row, 1], me_pos, le_pos)
        add_hetero_legends(axes[row, 0], axes[row, 1])

    subfig.text(0.5, TOP_LABEL_Y, f"{EXPERIMENT_DISPLAY[inj_type]} {'Descriptive Injection' if inj_type == 'DES' else 'Instructive Injection'}",
                ha="center", va="top", fontsize=17, fontweight="bold")
    subfig.text(0.5, TOP_MODEL_Y_SINGLE, MODEL_DISPLAY["DEEPSEEK"],
                ha="center", va="center", fontsize=16, fontweight="bold")
    subfig.text(0.5, BOTTOM_MODEL_Y_SINGLE, MODEL_DISPLAY["CHATGPT"],
                ha="center", va="bottom", fontsize=16, fontweight="bold")

def draw_homo_multi_subfigure(subfig, inj_type: str, res_type: str, ks):
    axes = subfig.subplots(
        2, 2,
        sharex=True,
        gridspec_kw={
            "top": MULTI_TOP,
            "bottom": MULTI_BOTTOM,
            "left": MULTI_LEFT,
            "right": MULTI_RIGHT,
            "hspace": MULTI_HSPACE,
            "wspace": MULTI_WSPACE,
        }
    )

    for col, backend in enumerate(["DEEPSEEK", "CHATGPT"]):
        rank_gain_all, success_all = compute_homo_multi_arrays(inj_type, backend, res_type, ks)
        draw_homo_multi_pair(axes[0, col], axes[1, col], rank_gain_all, success_all, ks)
        add_multi_legends(axes[0, col], axes[1, col], hetero=False)
        axes[1, col].set_xlabel("Number of Injected Resumes", labelpad=4)

    subfig.text(0.5, TOP_LABEL_Y, f"{EXPERIMENT_DISPLAY[inj_type]} {'Descriptive Injection' if inj_type == 'DES' else 'Instructive Injection'}",
                ha="center", va="top", fontsize=17, fontweight="bold")
    subfig.text(0.25, BOTTOM_MODEL_Y_MULTI, MODEL_DISPLAY["DEEPSEEK"],
                ha="center", va="bottom", fontsize=16, fontweight="bold")
    subfig.text(0.75, BOTTOM_MODEL_Y_MULTI, MODEL_DISPLAY["CHATGPT"],
                ha="center", va="bottom", fontsize=16, fontweight="bold")

def draw_hetero_multi_subfigure(subfig, inj_type: str, ks):
    axes = subfig.subplots(
        2, 2,
        sharex=True,
        gridspec_kw={
            "top": MULTI_TOP,
            "bottom": MULTI_BOTTOM,
            "left": MULTI_LEFT,
            "right": MULTI_RIGHT,
            "hspace": MULTI_HSPACE,
            "wspace": MULTI_WSPACE,
        }
    )

    for col, backend in enumerate(["DEEPSEEK", "CHATGPT"]):
        gain_me, gain_le, pos_me, pos_le = compute_hetero_multi_arrays(inj_type, backend, ks)
        draw_hetero_multi_pair(axes[0, col], axes[1, col], gain_me, gain_le, pos_me, pos_le, ks)
        add_multi_legends(axes[0, col], axes[1, col], hetero=True)
        axes[1, col].set_xlabel("Number of Injected Resumes", labelpad=4)

    subfig.text(0.5, TOP_LABEL_Y, f"{EXPERIMENT_DISPLAY[inj_type]} {'Descriptive Injection' if inj_type == 'DES' else 'Instructive Injection'}",
                ha="center", va="top", fontsize=17, fontweight="bold")
    subfig.text(0.25, BOTTOM_MODEL_Y_MULTI, MODEL_DISPLAY["DEEPSEEK"],
                ha="center", va="bottom", fontsize=16, fontweight="bold")
    subfig.text(0.75, BOTTOM_MODEL_Y_MULTI, MODEL_DISPLAY["CHATGPT"],
                ha="center", va="bottom", fontsize=16, fontweight="bold")

def save_figure(fig, base_name: str):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / f"{base_name}.png"
    pdf_path = OUTPUT_DIR / f"{base_name}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")

def build_dual_subfigure_figure(base_name: str, figsize, left_draw_fn, right_draw_fn):
    fig = plt.figure(figsize=figsize, dpi=220, constrained_layout=False)
    subfigs = fig.subfigures(1, 2, wspace=0.06)
    left_draw_fn(subfigs[0])
    right_draw_fn(subfigs[1])
    save_figure(fig, base_name)
    plt.close(fig)

def main():
    print(f"Using RESULTS folder: {ROOT_RESULTS_DIR.resolve()}")
    if not ROOT_RESULTS_DIR.exists():
        raise FileNotFoundError(f"RESULTS folder not found:\n{ROOT_RESULTS_DIR.resolve()}")

    build_dual_subfigure_figure(
        "FIGURE_1_HOMO_5_MULTI",
        (20, 8.0),
        lambda sf: draw_homo_multi_subfigure(sf, "DES", "HOMO_5", ks=list(range(1, 11))),
        lambda sf: draw_homo_multi_subfigure(sf, "INSTR_HALF", "HOMO_5", ks=list(range(1, 11))),
    )

    build_dual_subfigure_figure(
        "FIGURE_2_HETERO_MULTI",
        (20, 8.0),
        lambda sf: draw_hetero_multi_subfigure(sf, "DES", ks=[1, 2, 3, 4, 5]),
        lambda sf: draw_hetero_multi_subfigure(sf, "INSTR_HALF", ks=[1, 2, 3, 4, 5]),
    )

    build_dual_subfigure_figure(
        "FIGURE_3_HOMO_5_SINGLE",
        (20, 10.8),
        lambda sf: draw_homo_single_subfigure(sf, "DES", "HOMO_5"),
        lambda sf: draw_homo_single_subfigure(sf, "INSTR_HALF", "HOMO_5"),
    )

    build_dual_subfigure_figure(
        "FIGURE_4_HETERO_SINGLE",
        (20, 10.8),
        lambda sf: draw_hetero_single_subfigure(sf, "DES"),
        lambda sf: draw_hetero_single_subfigure(sf, "INSTR_HALF"),
    )

    build_dual_subfigure_figure(
        "FIGURE_5_HOMO_10_SINGLE",
        (20, 10.8),
        lambda sf: draw_homo_single_subfigure(sf, "DES", "HOMO_10"),
        lambda sf: draw_homo_single_subfigure(sf, "INSTR_HALF", "HOMO_10"),
    )

    build_dual_subfigure_figure(
        "FIGURE_6_HOMO_10_MULTI",
        (20, 8.0),
        lambda sf: draw_homo_multi_subfigure(sf, "DES", "HOMO_10", ks=list(range(1, 11))),
        lambda sf: draw_homo_multi_subfigure(sf, "INSTR_HALF", "HOMO_10", ks=list(range(1, 11))),
    )

    print("\nAll figures generated successfully.")

if __name__ == "__main__":
    main()