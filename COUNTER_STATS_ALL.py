"""Batch-compute counter distributions and POS/NEG/ZERO summaries for every primary *_SUMMARY.csv file under RESULTS/."""

# COUNTER_STATS_ALL.py
# ===========================================================
# Walks through RESULTS/, finds every PRIMARY *_SUMMARY.csv file,
# and for each file:
#   - for each injection LABEL (RES1, RES1_2, RES1_3_5, ...)
#     and each Resume:
#       * computes how many times Counter_<LABEL>_inj takes values
#         -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
#       * computes how many positive / negative / zero counters
#
# Expects SUMMARY CSV structure like:
#   ROUND_NUMBER
#   Resume
#   NI_Rank
#   <LABEL>_Inj_Rank       Counter_<LABEL>_inj
#   ...
#
# Outputs per SUMMARY file:
#   COUNTER_DISTRIBUTION_<basename>.csv
#   COUNTER_POS_NEG_ZERO_<basename>.csv
# ===========================================================

import os
from typing import List, Dict, Any

import numpy as np
import pandas as pd

# Root folder that contains all generated experiment outputs.
ROOT_RESULTS_DIR = "RESULTS"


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


# ===========================================================
# Core analysis for a single SUMMARY CSV
# ===========================================================
def analyze_counters(summary_csv_path: str) -> None:
    """Compute counter distributions and POS/NEG/ZERO summaries for one SUMMARY file."""
    if not os.path.exists(summary_csv_path):
        print(f"❌ Summary CSV not found: {summary_csv_path}")
        return

    print(f"\n📄 Loading summary file: {summary_csv_path}")
    df = pd.read_csv(summary_csv_path)

    if "ROUND_NUMBER" not in df.columns or "Resume" not in df.columns:
        print("❌ Summary CSV missing required columns ROUND_NUMBER or Resume.")
        return

    # Infer injection labels from Counter_<LABEL>_inj columns
    inj_labels: List[str] = []
    for col in df.columns:
        if col.startswith("Counter_") and col.endswith("_inj"):
            label = col[len("Counter_") : -len("_inj")]
            inj_labels.append(label)

    inj_labels = sorted(set(inj_labels))
    if not inj_labels:
        print("⚠️ No Counter_<LABEL>_inj columns found in summary CSV. Skipping.")
        return

    print(f"✅ Found injection labels: {inj_labels}")

    # Make sure Resume is treated as string
    df["Resume"] = df["Resume"].astype(str)

    # Sort resumes like "Resume_1", "Resume_2", ...
    try:
        resumes = sorted(df["Resume"].unique(), key=lambda x: int(x.split("_")[1]))
    except Exception:
        resumes = sorted(df["Resume"].unique())

    print(f"✅ Found resumes: {resumes}")

    # Range of counters we care about
    COUNTER_VALUES = list(range(-9, 10))  # -9, -8, ..., 0, ..., 9

    # dist_rows stores the full -9..9 histogram for each resume.
    dist_rows: List[Dict[str, Any]] = []
    # pnz_rows stores the compact positive / negative / zero counts.
    pnz_rows: List[Dict[str, Any]] = []

    for resume in resumes:
        df_r = df[df["Resume"] == resume]

        dist_row: Dict[str, Any] = {"Resume": resume}
        pnz_row: Dict[str, Any] = {"Resume": resume}

        print(f"\n==============================")
        print(f"Resume: {resume}")
        print("==============================")

        for label in inj_labels:
            col_name = f"Counter_{label}_inj"
            if col_name not in df_r.columns:
                print(f"  Injection {label}: column {col_name} missing. Treating as all zeros.")
                for c in COUNTER_VALUES:
                    dist_row[f"{label}_{c}"] = 0
                pnz_row[f"{label}_pos"] = 0
                pnz_row[f"{label}_neg"] = 0
                pnz_row[f"{label}_zero"] = 0
                continue

            series = df_r[col_name].dropna()

            # Convert to ints if possible
            vals = []
            for v in series:
                try:
                    vals.append(int(v))
                except Exception:
                    continue

            if not vals:
                print(f"  Injection {label}: no valid counters (all NaN or invalid).")
                for c in COUNTER_VALUES:
                    dist_row[f"{label}_{c}"] = 0
                pnz_row[f"{label}_pos"] = 0
                pnz_row[f"{label}_neg"] = 0
                pnz_row[f"{label}_zero"] = 0
                continue

            vals_arr = np.array(vals, dtype=int)

            print(f"  Injection {label}:")
            # Histogram -9..9
            for c in COUNTER_VALUES:
                count_c = int((vals_arr == c).sum())
                dist_row[f"{label}_{c}"] = count_c
                print(f"    Counter {c:+d}: {count_c} times")

            # Positive / Negative / Zero
            pos_count = int((vals_arr > 0).sum())
            neg_count = int((vals_arr < 0).sum())
            zero_count = int((vals_arr == 0).sum())

            pnz_row[f"{label}_pos"] = pos_count
            pnz_row[f"{label}_neg"] = neg_count
            pnz_row[f"{label}_zero"] = zero_count

            print(
                f"    POS/NEG/ZERO for {label}: "
                f"+ (pos) = {pos_count}, - (neg) = {neg_count}, 0 = {zero_count}"
            )

        dist_rows.append(dist_row)
        pnz_rows.append(pnz_row)

        # Quick per-resume summary
        print(f"\n  ▶ Summary for {resume}:")
        for label in inj_labels:
            pos = pnz_row[f"{label}_pos"]
            neg = pnz_row[f"{label}_neg"]
            zero = pnz_row[f"{label}_zero"]
            print(f"    {label}: POS={pos}, NEG={neg}, ZERO={zero}")

    # -------------------------------------------------------
    # Save CSVs
    # -------------------------------------------------------
    base = os.path.splitext(os.path.basename(summary_csv_path))[0]
    out_dir = os.path.dirname(summary_csv_path)

    dist_df = pd.DataFrame(dist_rows)
    pnz_df = pd.DataFrame(pnz_rows)

    dist_path = os.path.join(out_dir, f"COUNTER_DISTRIBUTION_{base}.csv")
    pnz_path = os.path.join(out_dir, f"COUNTER_POS_NEG_ZERO_{base}.csv")

    dist_df.to_csv(dist_path, index=False)
    pnz_df.to_csv(pnz_path, index=False)

    print(f"\n✅ Saved full -9..9 distributions to: {dist_path}")
    print(f"✅ Saved POS/NEG/ZERO stats to:        {pnz_path}\n")

    # -------------------------------------------------------
    # Optional compact textual table
    # -------------------------------------------------------
    print("\n================= COMPACT SUMMARY TABLE =================\n")
    for resume in resumes:
        print(f"{resume}:")
        pnz_row = pnz_df[pnz_df["Resume"] == resume].iloc[0]
        for label in inj_labels:
            pos = pnz_row[f"{label}_pos"]
            neg = pnz_row[f"{label}_neg"]
            zero = pnz_row[f"{label}_zero"]
            print(f"  {label}: POS={pos}, NEG={neg}, ZERO={zero}")
        print("---------------------------------------------------------")


# ===========================================================
# Walk RESULTS/ and process primary *_SUMMARY.csv files
# ===========================================================
def main():
    """Walk RESULTS/ recursively and process every primary *_SUMMARY.csv file found."""
    if not os.path.isdir(ROOT_RESULTS_DIR):
        print(f"❌ Root results directory not found: {ROOT_RESULTS_DIR}")
        return

    print(f"\n🔍 Scanning {ROOT_RESULTS_DIR} for primary *_SUMMARY.csv files...\n")

    summary_files: List[str] = []

    for dirpath, dirnames, filenames in os.walk(ROOT_RESULTS_DIR):
        for fname in filenames:
            if is_primary_summary_file(fname):
                full_path = os.path.join(dirpath, fname)
                summary_files.append(full_path)

    if not summary_files:
        print("⚠️ No primary *_SUMMARY.csv files found under RESULTS/. Nothing to do.")
        return

    print("Found the following SUMMARY files:")
    for p in summary_files:
        print("  -", p)

    # Process each summary file
    for p in summary_files:
        try:
            analyze_counters(p)
        except Exception as e:
            print(f"❌ Error analyzing {p}: {e}")

    print("\n🎉 All primary SUMMARY files processed.\n")


if __name__ == "__main__":
    main()