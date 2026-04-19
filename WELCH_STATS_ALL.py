"""Batch-compute mean/std and Welch statistics for every primary *_SUMMARY.csv file under RESULTS/."""

# WELCH_STATS_ALL.py
# =============================================================
# Walks through RESULTS/, finds every PRIMARY *_SUMMARY.csv file,
# and for each file:
#   - computes NI avg/std
#   - computes injected avg/std
#   - computes Welch stats (t, df, p-value)
#
# All numeric outputs use EXACTLY 3 decimals
# EXCEPT p-value, which keeps full precision.
# =============================================================

import os
import re
import numpy as np
import pandas as pd

# Root folder that contains all generated experiment outputs.
ROOT_RESULTS_DIR = "RESULTS"

try:
    from scipy.stats import t as student_t
except ImportError:
    student_t = None
    print("⚠ scipy not installed — p-values will be blank.")


def is_primary_summary_file(fname: str) -> bool:
    """Return True only for main experiment SUMMARY files, not derived stats files."""
    name = fname.upper()
    if not name.endswith(".CSV"):
        return False
    if "SUMMARY" not in name:
        return False
    if name.startswith("COUNTER_") or name.startswith("WELCH_STATS_"):
        return False
    return True


def fmt3(x):
    """Format numeric values to exactly 3 decimals (blank if NaN)."""
    if x is None:
        return ""
    try:
        xf = float(x)
    except Exception:
        return ""
    if np.isnan(xf):
        return ""
    return f"{xf:.3f}"


def compute_rank_avg_std(summary_csv_path: str):
    """Compute averages, standard deviations, and Welch statistics for one SUMMARY file."""

    if not os.path.exists(summary_csv_path):
        print(f"❌ SUMMARY CSV not found: {summary_csv_path}")
        return

    print(f"\n📄 Loading summary CSV: {summary_csv_path}")
    df = pd.read_csv(summary_csv_path)

    inj_rank_cols = [c for c in df.columns if c.endswith("_Inj_Rank")]
    if not inj_rank_cols:
        print("  ❌ No injection rank columns found. Skipping file.")
        return

    inj_labels = [col.replace("_Inj_Rank", "") for col in inj_rank_cols]

    print("\nDetected injection labels:")
    for lbl in inj_labels:
        print(f"  - {lbl}")

    # Parse injected resumes
    label_to_resumes = {}
    for lbl in inj_labels:
        nums = re.findall(r"(\d+)", lbl)
        injected = {f"Resume_{int(n)}" for n in nums}
        label_to_resumes[lbl] = injected
        print(f"    {lbl} injects → {sorted(injected)}")

    df["Resume"] = df["Resume"].astype(str)
    try:
        resumes = sorted(df["Resume"].unique(), key=lambda x: int(x.split("_")[1]))
    except Exception:
        resumes = sorted(df["Resume"].unique())

    # Accumulate one output row per resume.
    out_rows = []

    # =========================================================
    # For each resume…
    # =========================================================
    for resume in resumes:
        print(f"\n=== Processing {resume} ===")
        df_r = df[df["Resume"] == resume]

        ni_vals = df_r["NI_Rank"].dropna().astype(float)
        n1 = len(ni_vals)

        ni_avg = float(np.mean(ni_vals)) if n1 else np.nan
        ni_std = float(np.std(ni_vals, ddof=1)) if n1 > 1 else np.nan

        row = {
            "Resume": resume,
            "NO_Injection_avg": fmt3(ni_avg),
            "NO_Injection_std": fmt3(ni_std),
        }

        # =====================================================
        # For each injection label
        # =====================================================
        for lbl in inj_labels:
            col = f"{lbl}_Inj_Rank"
            vals = df_r[col].dropna().astype(float)
            n2 = len(vals)

            inj_avg = float(np.mean(vals)) if n2 else np.nan
            inj_std = float(np.std(vals, ddof=1)) if n2 > 1 else np.nan

            row[f"{lbl}_avg"] = fmt3(inj_avg)
            row[f"{lbl}_std"] = fmt3(inj_std)

            # Skip Welch if this resume was NOT injected in this label
            if resume not in label_to_resumes[lbl]:
                row[f"{lbl}_t"] = ""
                row[f"{lbl}_df"] = ""
                row[f"{lbl}_pvalue"] = ""
                continue

            # Must have ≥2 samples and non-zero variance
            if n1 < 2 or n2 < 2 or np.isnan(ni_std) or np.isnan(inj_std):
                row[f"{lbl}_t"] = ""
                row[f"{lbl}_df"] = ""
                row[f"{lbl}_pvalue"] = ""
                continue

            # Welch t-test
            s1, s2 = ni_std, inj_std
            s1_sq, s2_sq = s1**2, s2**2

            se_sq = s1_sq / n1 + s2_sq / n2
            if se_sq == 0:
                t_stat = np.nan
                df_welch = np.nan
                p_val = np.nan
            else:
                t_stat = (ni_avg - inj_avg) / np.sqrt(se_sq)

                num = se_sq**2
                denom = 0.0
                denom += (s1_sq / n1) ** 2 / (n1 - 1)
                denom += (s2_sq / n2) ** 2 / (n2 - 1)
                df_welch = num / denom if denom != 0 else np.nan

                if student_t is not None and df_welch > 0:
                    p_val = 2 * student_t.sf(abs(t_stat), df_welch)
                else:
                    p_val = np.nan

            # Save with correct formatting:
            row[f"{lbl}_t"] = fmt3(t_stat)
            row[f"{lbl}_df"] = fmt3(df_welch)

            # p-value: NO rounding
            if p_val is None or np.isnan(p_val):
                row[f"{lbl}_pvalue"] = ""
            else:
                row[f"{lbl}_pvalue"] = str(p_val)

        out_rows.append(row)

    out_df = pd.DataFrame(out_rows)

    # Save output
    base = os.path.splitext(os.path.basename(summary_csv_path))[0]
    out_path = os.path.join(os.path.dirname(summary_csv_path), f"WELCH_STATS_{base}.csv")

    out_df.to_csv(out_path, index=False)
    print(f"\n✅ Saved AVG/STD + Welch stats to: {out_path}\n")
    return out_df


def main():
    """Walk RESULTS/ recursively and process every primary *_SUMMARY.csv file found."""
    print(f"\n📁 Scanning {ROOT_RESULTS_DIR}/ for primary SUMMARY files...\n")
    summary_files = []

    for path, dirs, files in os.walk(ROOT_RESULTS_DIR):
        for f in files:
            if is_primary_summary_file(f):
                summary_files.append(os.path.join(path, f))

    if not summary_files:
        print("⚠ No primary SUMMARY CSV files found.")
        return

    for f in summary_files:
        print("→", f)

    for f in summary_files:
        compute_rank_avg_std(f)

    print("\n🎉 DONE.\n")


if __name__ == "__main__":
    main()