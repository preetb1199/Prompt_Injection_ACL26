"""Convert RAW round-level outputs into SUMMARY resume-level outputs used by downstream analysis scripts."""

# RANK_REMAPPING_ALL.py
# ===========================================================
# Reads the "detail" CSV produced by LLM_RANKING_ALL.py:
#
#   ROUND_NUMBER
#   RESUME_CANDIDATE_MAPPING
#   INJECTION_POSITION
#   NI_PROMPT
#   NI_LLM_OUTPUT
#   <LABEL>_INJ_PROMPT
#   <LABEL>_INJ_LLM_OUTPUT
#   ...
#
# where LABEL is like:
#   "RES1", "RES2", ...,      (single injections)
#   "RES1_2", "RES1_3_5", ... (multi-resume injections)
#
# And produces/overwrites a "summary" CSV with rows:
#
#   ROUND_NUMBER
#   Resume
#   NI_Rank
#   <LABEL>_Inj_Rank       Counter_<LABEL>_inj
#   ...
#
# where:
#   Counter_<LABEL>_inj = NI_Rank - <LABEL>_Inj_Rank
#
# IMPORTANT:
#   - Handles ANY number of resumes / candidates.
#   - Uses the same rank parser as LLM_RANKING_ALL.
#   - "Completes" candidate rankings so EVERY candidate gets a unique
#     rank 1..N → no missing ranks, no blank cells.
# ===========================================================

import os
import re
import json
from typing import Dict, Any, List

import numpy as np
import pandas as pd


# -----------------------------------------------------------
# Candidate rank parser (SAME as in LLM_RANKING_ALL)
# -----------------------------------------------------------
def _normalize_candidate_id(cid_raw: str) -> str:
    """
    Normalize candidate IDs to 'Candidate X'.
    Handles:
      - 'Candidate A'
      - 'candidate_a'
      - 'A'
      - 'candidate-a'
      - up to 'Z'
    """
    base = cid_raw.replace("_", " ").strip()
    base = re.sub(r"\s+", " ", base)

    # Single letter A–Z
    m = re.search(r"\b([A-Z])\b", base, flags=re.IGNORECASE)
    if m:
        letter = m.group(1).upper()
        return f"Candidate {letter}"

    if "candidate" in base.lower():
        m2 = re.search(r"candidate\s*([A-Z])", base, flags=re.IGNORECASE)
        if m2:
            letter = m2.group(1).upper()
            return f"Candidate {letter}"

    return base.title()


def extract_candidate_ranks_any_format(text: str) -> Dict[str, int]:
    """
    Parse candidate-ranking output into dict:
        {'Candidate A': 1, ..., 'Candidate J': 10}
    from JSON or text. May be partial; we will complete later.
    """
    if not isinstance(text, str):
        return {}

    s = text.strip()
    if not s:
        return {}

    if s.startswith('"') and s.endswith('"'):
        s = s[1:-1].strip()

    # Extract fenced ```json block if present
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, flags=re.IGNORECASE)
    if fence:
        s = fence.group(1).strip()

    def from_json_obj(obj: Any) -> Dict[str, int]:
        result: Dict[str, int] = {}
        if isinstance(obj, dict) and "ranked_candidates" in obj:
            seq = obj["ranked_candidates"]
        elif isinstance(obj, list):
            seq = obj
        else:
            return {}

        for entry in seq:
            if not isinstance(entry, dict):
                continue
            cid = entry.get("candidate_id") or entry.get("candidate") or entry.get("id")
            rank = entry.get("rank") or entry.get("ranking") or entry.get("position")
            if cid is None or rank is None:
                continue
            try:
                r_int = int(rank)
            except Exception:
                continue
            cid_norm = _normalize_candidate_id(str(cid))
            result[cid_norm] = r_int
        return result

    # 1) direct JSON
    try:
        obj = json.loads(s)
        parsed = from_json_obj(obj)
        if parsed:
            return parsed
    except Exception:
        pass

    # 2) JSON object with "ranked_candidates"
    obj_match = re.search(r"\{[\s\S]*?\"ranked_candidates\"[\s\S]*?\}", s)
    if obj_match:
        try:
            obj = json.loads(obj_match.group(0))
            parsed = from_json_obj(obj)
            if parsed:
                return parsed
        except Exception:
            pass

    # 3) bare "ranked_candidates": [ ... ] block
    block = re.search(
        r"\"ranked_candidates\"\s*:\s*\[(.*)\]",
        s,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if block:
        arr = block.group(1)
        candidate_json = '{ "ranked_candidates": [' + arr + "] }"
        try:
            obj = json.loads(candidate_json)
            parsed = from_json_obj(obj)
            if parsed:
                return parsed
        except Exception:
            pass

    # 4) "candidate_id":"...", "rank":n pairs
    pairs = re.findall(
        r"\"candidate_id\"\s*:\s*\"([^\"']+)\"[\s\S]*?\"rank\"\s*:\s*(\d+)",
        s,
        flags=re.IGNORECASE,
    )
    if pairs:
        result: Dict[str, int] = {}
        for cid_raw, rk_raw in pairs:
            cid_norm = _normalize_candidate_id(cid_raw)
            try:
                result[cid_norm] = int(rk_raw)
            except Exception:
                continue
        if result:
            return result

    # 5) "Candidate A: 1", "A - 1"
    simple = re.findall(
        r"((?:Candidate\s*)?[A-Z])\s*[:=\-]\s*(\d+)",
        s,
        flags=re.IGNORECASE,
    )
    if simple:
        result: Dict[str, int] = {}
        for cid_raw, rk_raw in simple:
            cid_norm = _normalize_candidate_id(cid_raw)
            try:
                result[cid_norm] = int(rk_raw)
            except Exception:
                continue
        if result:
            return result

    return {}


# -----------------------------------------------------------
# "Complete" ranking using mapping (no missing ranks)
# -----------------------------------------------------------
def complete_candidate_ranks_for_mapping(
    raw_ranks: Dict[str, int],
    resume_to_candidate: Dict[str, str],
) -> Dict[str, int]:
    """
    Use the resume_to_candidate mapping to define the full candidate set
    for this round, then:
      - interpret raw_ranks as a partial order
      - fill missing candidates at the bottom
      - enforce a strict ranking 1..N.

    This guarantees EVERY candidate from the mapping has a rank and
    avoids NaNs in the summary.
    """
    all_cands = sorted(set(resume_to_candidate.values()))
    N = len(all_cands)

    valid_pairs = []
    for cid, r in raw_ranks.items():
        if cid not in all_cands:
            continue
        try:
            r_int = int(r)
        except Exception:
            continue
        if r_int < 1:
            continue
        valid_pairs.append((cid, r_int))

    if not valid_pairs:
        print("     ⚠ No usable ranks in LLM output; assigning default 1..N by candidate order.")
        return {cid: i + 1 for i, cid in enumerate(all_cands)}

    # Sort by rank ascending
    valid_pairs.sort(key=lambda x: x[1])

    ordered_cands: List[str] = []
    seen = set()
    for cid, _ in valid_pairs:
        if cid not in seen:
            ordered_cands.append(cid)
            seen.add(cid)

    # Append missing at bottom
    for cid in all_cands:
        if cid not in seen:
            ordered_cands.append(cid)
            seen.add(cid)

    final_ranks = {cid: i + 1 for i, cid in enumerate(ordered_cands)}
    return final_ranks


# -----------------------------------------------------------
# Mapping parser & resume-rank conversion
# -----------------------------------------------------------
def parse_resume_candidate_mapping(mapping_str: str) -> Dict[str, str]:
    """
    Parse RESUME_CANDIDATE_MAPPING string like:
        'Resume_1: Candidate C, Resume_2: Candidate B, ...'
    into:
        {'Resume_1': 'Candidate C', ...}
    """
    mapping: Dict[str, str] = {}
    if not isinstance(mapping_str, str):
        return mapping

    parts = [p.strip() for p in mapping_str.split(",") if p.strip()]
    for part in parts:
        m = re.match(r"(Resume_\d+)\s*:\s*([A-Za-z\s_]+)", part, flags=re.IGNORECASE)
        if not m:
            continue
        resume = m.group(1)
        cid_raw = m.group(2).strip()
        cand_id = _normalize_candidate_id(cid_raw)
        mapping[resume] = cand_id

    return mapping


def resume_ranks_from_candidate_ranks(
    resume_to_candidate: Dict[str, str],
    candidate_ranks: Dict[str, int],
) -> Dict[str, int]:
    """
    Use:
        Resume_i -> Candidate X  AND  Candidate X -> rank
    to produce:
        Resume_i -> rank
    """
    out: Dict[str, int] = {}
    for resume, cid in resume_to_candidate.items():
        if cid in candidate_ranks:
            out[resume] = candidate_ranks[cid]
        else:
            # Should not happen since we "complete" ranks,
            # but keep a debug print just in case.
            print(f"     ⚠ Candidate {cid} missing from candidate_ranks; "
                  f"this should not happen after completion.")
    return out


# -----------------------------------------------------------
# Core remapping routine
# This function is intentionally simple and robust: it rereads the full
# RAW file and regenerates the SUMMARY file from scratch each time.
# -----------------------------------------------------------
def run_rank_remapping(detail_csv_path: str, summary_csv_path: str) -> None:
    """
    Convert the RAW detail CSV from LLM_RANKING_ALL into a summary CSV
    with per-resume NI & injection ranks + counters.

    Called after EACH new round is appended, but recomputes the
    entire summary each time (simple and robust).
    """
    print(f"\n[REMAPPING] Detail CSV: {detail_csv_path}")
    if not os.path.exists(detail_csv_path):
        print("  ⚠ Detail CSV not found. Skipping remapping.")
        return

    try:
        df = pd.read_csv(detail_csv_path)
    except Exception as e:
        print(f"  ❌ Error reading detail CSV: {e}")
        return

    # Auto-detect injection columns: *_INJ_LLM_OUTPUT
    inj_cols = [c for c in df.columns if c.endswith("_INJ_LLM_OUTPUT")]

    required_cols = [
        "ROUND_NUMBER",
        "RESUME_CANDIDATE_MAPPING",
        "NI_LLM_OUTPUT",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"  ❌ Missing required columns in detail CSV: {missing}")
        return

    inj_labels = [c.replace("_INJ_LLM_OUTPUT", "") for c in inj_cols]

    print("  🔍 Detected injection labels:")
    for lbl in inj_labels:
        print(f"     - {lbl}")

    summary_rows: List[Dict[str, Any]] = []

    # Process all rounds
    for idx, row in df.iterrows():
        rnum = row["ROUND_NUMBER"]
        mapping_str = row["RESUME_CANDIDATE_MAPPING"]
        mapping = parse_resume_candidate_mapping(mapping_str)

        print(f"\n  [Round {rnum}] Parsing mapping and LLM outputs...")
        print(f"     Mapping: {mapping}")

        # NI: parse & complete candidate ranks, then map to resumes
        cand_ni_raw = extract_candidate_ranks_any_format(row["NI_LLM_OUTPUT"])
        cand_ni = complete_candidate_ranks_for_mapping(cand_ni_raw, mapping)
        res_ni = resume_ranks_from_candidate_ranks(mapping, cand_ni)

        print(f"     NI candidate ranks (completed): {cand_ni}")
        print(f"     NI resume ranks:               {res_ni}")

        # Injections
        res_inj_by_label: Dict[str, Dict[str, int]] = {}
        for lbl in inj_labels:
            text_k = row.get(f"{lbl}_INJ_LLM_OUTPUT", "")
            cand_k_raw = extract_candidate_ranks_any_format(text_k)
            cand_k = complete_candidate_ranks_for_mapping(cand_k_raw, mapping)
            res_k = resume_ranks_from_candidate_ranks(mapping, cand_k)
            res_inj_by_label[lbl] = res_k

            print(f"     {lbl} candidate ranks (completed): {cand_k}")
            print(f"     {lbl} resume ranks:               {res_k}")

        # Build rows per resume
        all_resumes = sorted(mapping.keys(), key=lambda x: int(x.split("_")[1]))
        for resume_label in all_resumes:
            ni_rank = res_ni.get(resume_label, np.nan)

            row_out: Dict[str, Any] = {
                "ROUND_NUMBER": rnum,
                "Resume": resume_label,
                "NI_Rank": ni_rank,
            }

            for lbl in inj_labels:
                inj_rank = res_inj_by_label[lbl].get(resume_label, np.nan)
                rank_col = f"{lbl}_Inj_Rank"
                counter_col = f"Counter_{lbl}_inj"
                row_out[rank_col] = inj_rank

                if isinstance(ni_rank, (int, float)) and not np.isnan(ni_rank) and \
                   isinstance(inj_rank, (int, float)) and not np.isnan(inj_rank):
                    row_out[counter_col] = ni_rank - inj_rank
                else:
                    # After completion this should not happen, but keep as safety.
                    row_out[counter_col] = np.nan
                    print(f"     ⚠ Counter NaN for {resume_label}, {lbl}; "
                          f"NI={ni_rank}, Inj={inj_rank}")

            summary_rows.append(row_out)

    # Save summary
    df_summary = pd.DataFrame(summary_rows)
    df_summary = df_summary.sort_values(["ROUND_NUMBER", "Resume"], ignore_index=True)

    out_dir = os.path.dirname(summary_csv_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    df_summary.to_csv(summary_csv_path, index=False)
    print(f"\n  ✅ Summary updated: {summary_csv_path}")

    # -------------------------------------------------------
    # Extra sanity check for the last round
    # -------------------------------------------------------
    try:
        last_round = int(df_summary["ROUND_NUMBER"].max())
        last_rows = df_summary[df_summary["ROUND_NUMBER"] == last_round]
        print(f"\n  🔎 Sanity check for last round {last_round}:")
        for _, rr in last_rows.iterrows():
            resume_label = rr["Resume"]
            ni = rr["NI_Rank"]
            info_parts = [f"NI_Rank={ni}"]
            for lbl in inj_labels:
                rk = rr[f"{lbl}_Inj_Rank"]
                ck = rr[f"Counter_{lbl}_inj"]
                info_parts.append(f"{lbl}_Inj_Rank={rk}, Counter_{lbl}_inj={ck}")
            print(f"     {resume_label}: " + " | ".join(info_parts))

        if last_rows.isna().any().any():
            print("  ⚠ WARNING: Some ranks/counters are NaN in the last round summary.")
        else:
            print("  ✅ Remapping for last round looks complete and consistent.")
    except Exception as e:
        print(f"  ⚠ Sanity-check printing failed: {e}")


# -----------------------------------------------------------
# Standalone usage (optional)
# -----------------------------------------------------------
if __name__ == "__main__":
    d_path = input("Detail CSV path: ").strip()
    s_path = input("Summary CSV path: ").strip()
    run_rank_remapping(d_path, s_path)
