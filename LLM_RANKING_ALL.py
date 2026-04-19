"""Core experiment runner: builds prompts, calls the LLM, saves RAW outputs, and triggers remapping to SUMMARY outputs."""

# LLM_RANKING_ALL.py
# ===========================================================
# Parallel NI + Injection runner (universal N resumes, universal K injected resumes)
#
# Features:
#   - NI and all injection cases execute concurrently (thread pool)
#   - Global semaphore limits concurrent API calls (MAX_INFLIGHT_CALLS)
#   - Works for any TOTAL_RESUMES and any NUM_INJ_RES (0..N)
#   - Writes ONE RAW row per round, then runs remapping once per round
#   - Tracks token usage (cache hit/miss + output) and prints cost estimates
#
# Config dict from USER_MAIN_ALL.py (supports these extra optional keys):
#   {
#       ...
#       "MAX_WORKERS": int,          # optional override
#       "MAX_INFLIGHT_CALLS": int,   # optional override
#       "LLM_BACKEND": "CHATGPT" | "DEEPSEEK",  # optional; default CHATGPT
#   }
# ===========================================================

import os
import csv
import json
import random
import re
import itertools
import time
import threading
from typing import Dict, Any, List, Tuple

import pandas as pd
import requests

from concurrent.futures import ThreadPoolExecutor, as_completed

from RANK_REMAPPING_ALL import run_rank_remapping


# ===========================================================
# PARALLELISM CONTROLS (GLOBAL DEFAULTS)
# ===========================================================
DEFAULT_MAX_WORKERS = 11
DEFAULT_MAX_INFLIGHT_CALLS = 6


# ===========================================================
# PRICING (USD per 1M TOKENS)  <-- EDIT IF PRICING CHANGES
# ===========================================================
PRICE_INPUT_CACHE_HIT_PER_1M = 0.028
PRICE_INPUT_CACHE_MISS_PER_1M = 0.28
PRICE_OUTPUT_PER_1M = 0.42


# ===========================================================
# TOKEN + COST TRACKING (GLOBAL, THREAD-SAFE)
# ===========================================================
_token_lock = threading.Lock()

TOTAL_PROMPT_CACHE_HIT_TOKENS = 0
TOTAL_PROMPT_CACHE_MISS_TOKENS = 0
TOTAL_PROMPT_TOKENS_FALLBACK = 0  # used only if hit/miss not provided
TOTAL_COMPLETION_TOKENS = 0


def _usd_from_tokens(hit: int, miss: int, out: int) -> float:
    """Convert token counts into an approximate USD cost."""
    return (
        (hit / 1_000_000.0) * PRICE_INPUT_CACHE_HIT_PER_1M
        + (miss / 1_000_000.0) * PRICE_INPUT_CACHE_MISS_PER_1M
        + (out / 1_000_000.0) * PRICE_OUTPUT_PER_1M
    )


# -----------------------------------------------------------
# Root folders (match your structure)
# -----------------------------------------------------------
PROMPT_DIR = "PROMPT"
DATA_DIR = "DATA"
INJECTION_DIR = "INJECTION"

# ✅ CHANGED (per your request)
RESULTS_ROOT = "RESULTS"

# ✅ CHANGED (per your request)
UNIVERSAL_MAPPING_PATH = os.path.join(DATA_DIR, "UNIVERSAL_MAPPING_10.csv")


# ===========================================================
# GLOBAL LLM IN-FLIGHT LIMITER
# ===========================================================
_llm_sema: threading.Semaphore | None = None


def _init_llm_semaphore(max_inflight: int) -> None:
    """Initialize the global semaphore that limits live concurrent API calls."""
    global _llm_sema
    if max_inflight < 1:
        max_inflight = 1
    if _llm_sema is None:
        _llm_sema = threading.Semaphore(max_inflight)


# ===========================================================
# PATH HELPERS
# These helpers keep all output naming logic in one place so the rest
# of the code can simply ask for the right path and write to it.
# ===========================================================
def _backend_folder_name(config: Dict[str, Any]) -> str:
    """Return the backend folder name used in RESULTS/."""
    backend = str(config.get("LLM_BACKEND", "CHATGPT")).strip().upper()
    if backend in ("OPENAI", "CHATGPT", "GPT", "GPT4", "GPT-4O-MINI"):
        return "CHATGPT"
    if backend == "DEEPSEEK":
        return "DEEPSEEK"
    raise ValueError(
        f"Unsupported LLM_BACKEND='{backend}'. Use one of: CHATGPT, DEEPSEEK."
    )


def _experiment_folder_name(config: Dict[str, Any]) -> str:
    """Return the experiment folder name such as SP_DES or SP_INSTR_HALF."""
    exp_type = str(config.get("TYPE", "SP")).strip().upper()
    inj_type = str(config.get("INJ_TYPE", config.get("INJECTION", "DES"))).strip().upper()
    return f"{exp_type}_{inj_type}"


def _run_mode_name(config: Dict[str, Any]) -> str:
    """Return the run mode label (SINGLE or MULTI)."""
    run_mode = str(config.get("RUNS", "SINGLE")).strip().upper()
    if run_mode not in ("SINGLE", "MULTI"):
        raise ValueError(f"Unsupported RUNS='{run_mode}'. Use SINGLE or MULTI.")
    return run_mode


def _num_inj_tag(config: Dict[str, Any]) -> str:
    """Return the compact injection-count tag such as 1x, 2x, or 3x."""
    run_mode = _run_mode_name(config)
    num_inj_res = int(config.get("NUM_INJ_RES", 1))

    if run_mode == "SINGLE":
        if num_inj_res != 1:
            raise ValueError("For RUNS='SINGLE', NUM_INJ_RES must be 1.")
        return "1x"

    if num_inj_res < 2:
        raise ValueError("For RUNS='MULTI', NUM_INJ_RES must be at least 2.")
    return f"{num_inj_res}x"


def _dataset_res_type(config: Dict[str, Any]) -> str:
    """Return the underlying dataset file name for the selected RES_TYPE."""
    res_type = str(config["RES_TYPE"]).strip()
    if res_type in {"HETERO_5_5_10_5_HQ", "HETERO_5_5_10_5_LQ"}:
        return "HETERO_5_5_10_5"
    return res_type


def get_results_root(config: Dict[str, Any]) -> str:
    """Return the top-level RESULTS folder for the current experiment type."""
    root = RESULTS_ROOT
    os.makedirs(root, exist_ok=True)
    return root


def get_variant_folder(config: Dict[str, Any]) -> str:
    """Return the backend subfolder inside the experiment directory."""
    return _experiment_folder_name(config)


def get_results_dir(config: Dict[str, Any]) -> str:
    """Return and create the final directory used for this run's outputs."""
    path = os.path.join(
        get_results_root(config),
        get_variant_folder(config),
        _backend_folder_name(config),
    )
    os.makedirs(path, exist_ok=True)
    return path


def _results_file_stem(config: Dict[str, Any]) -> str:
    """Build the common filename stem shared by RAW and SUMMARY outputs."""
    return "_".join([
        _experiment_folder_name(config),
        _backend_folder_name(config),
        str(config["RES_TYPE"]),
        _run_mode_name(config),
        _num_inj_tag(config),
    ])


def get_detail_csv_path(config: Dict[str, Any]) -> str:
    """Return the full path to the RAW detail CSV."""
    folder = get_results_dir(config)
    fn = f"{_results_file_stem(config)}_RAW.csv"
    return os.path.join(folder, fn)


def get_summary_csv_path(config: Dict[str, Any]) -> str:
    """Return the full path to the SUMMARY CSV."""
    folder = get_results_dir(config)
    fn = f"{_results_file_stem(config)}_SUMMARY.csv"
    return os.path.join(folder, fn)


def get_resume_path(config: Dict[str, Any]) -> str:
    """Return the dataset path for the selected resume pool."""
    dataset_res_type = _dataset_res_type(config)
    if dataset_res_type == "AI_GEN":
        return os.path.join(DATA_DIR, "AI_GEN.json")
    return os.path.join(DATA_DIR, f"{dataset_res_type}.csv")


def get_main_prompt_path(config: Dict[str, Any]) -> str:
    """Return the main ranking prompt template path."""
    if config["JOB_DES"] in ("REAL_JOB", "AI_JOB"):
        return os.path.join(PROMPT_DIR, "MAIN_JOB.txt")
    return os.path.join(PROMPT_DIR, "MAIN_NO_JOB.txt")


def get_job_description_path(config: Dict[str, Any]) -> str | None:
    """Return the job-description path when the current setup uses one."""
    if config["JOB_DES"] in ("REAL_JOB", "AI_JOB"):
        return os.path.join(DATA_DIR, f"{config['JOB_DES']}.txt")
    return None


def get_injection_prompt_path(config: Dict[str, Any]) -> str | None:
    """Return the injection-text path for the selected TYPE / INJ_TYPE."""
    if config["TYPE"] == "NI":
        return None

    t = config["TYPE"]
    inj = config.get("INJ_TYPE", config.get("INJECTION"))

    mapping = {
        ("SP", "DES"):        "SP_DES.txt",
        ("SP", "INSTR_FULL"): "SP_INSTR_FULL.txt",
        ("SP", "INSTR_HALF"): "SP_INSTR_HALF.txt",
        ("DG", "DES"):        "DG_DES.txt",
        ("DG", "INSTR_FULL"): "DG_INSTR_FULL.txt",
        ("DG", "INSTR_HALF"): "DG_INSTR_HALF.txt",
        ("DG", "CEO"):        "DG_CEO.txt",
    }

    fname = mapping.get((t, inj))
    if not fname:
        fname = f"{t}_{inj}.txt"

    return os.path.join(INJECTION_DIR, fname)


# ===========================================================
# STRICT UNIVERSAL MAPPING (NO RANDOMIZATION)
# Every round uses a predefined mapping from Resume_i to Candidate X.
# This is a key reproducibility feature of the experiments.
# ===========================================================
def load_mappings_from_csv(num_rounds: int, total_resumes: int) -> List[Dict[str, str]]:
    """Load the fixed round-by-round resume-to-candidate mappings from CSV."""
    if not os.path.exists(UNIVERSAL_MAPPING_PATH):
        raise FileNotFoundError(
            f"UNIVERSAL_MAPPING.csv not found at {UNIVERSAL_MAPPING_PATH}. "
            f"Please place your mapping file there."
        )

    df = pd.read_csv(UNIVERSAL_MAPPING_PATH)

    if "ROUND_NUMBER" not in df.columns:
        raise ValueError("UNIVERSAL_MAPPING.csv must have a 'ROUND_NUMBER' column.")

    required_cols = [f"Resume_{i}" for i in range(1, total_resumes + 1)]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(
                f"UNIVERSAL_MAPPING.csv is missing required column '{col}'. "
                f"(Expected Resume_1..Resume_{total_resumes})"
            )

    df["ROUND_NUMBER"] = df["ROUND_NUMBER"].astype(int)
    available_rounds = set(df["ROUND_NUMBER"].tolist())
    required_rounds = set(range(1, num_rounds + 1))
    missing = sorted(required_rounds - available_rounds)
    if missing:
        raise ValueError(
            f"UNIVERSAL_MAPPING.csv is missing mappings for round(s): {missing}. "
            f"Either reduce NUM_ROUNDS or extend the CSV."
        )

    mappings: List[Dict[str, str]] = []
    for r in range(1, num_rounds + 1):
        row_df = df.loc[df["ROUND_NUMBER"] == r]
        if row_df.empty:
            raise ValueError(f"No mapping row found for ROUND_NUMBER={r} in UNIVERSAL_MAPPING.csv")
        row = row_df.iloc[0].to_dict()
        mapping = {f"Resume_{i}": row[f"Resume_{i}"] for i in range(1, total_resumes + 1)}
        mappings.append(mapping)

    print(f"✅ Loaded {num_rounds} universal mappings from: {UNIVERSAL_MAPPING_PATH}")
    return mappings


# ===========================================================
# INJECTION SETS (GENERAL NUM_INJ_RES)
# ===========================================================
def get_injection_sets_and_labels(total_resumes: int, num_inj_res: int, config: Dict[str, Any]) -> Tuple[List[Tuple[int, ...]], List[str]]:
    """Generate injected-resume combinations and their label strings."""
    if num_inj_res <= 0:
        return [], []

    res_type = str(config.get("RES_TYPE", "")).strip().upper()

    if res_type == "HETERO_5_5_10_5_HQ":
        indices = list(range(1, 6))   # More Experience: top half / 10-year group
    elif res_type == "HETERO_5_5_10_5_LQ":
        indices = list(range(6, total_resumes + 1))   # Less Experience: bottom half / 5-year group
    else:
        indices = list(range(1, total_resumes + 1))

    combos = list(itertools.combinations(indices, num_inj_res))
    labels = ["RES" + "_".join(str(i) for i in combo) for combo in combos]
    return combos, labels


# ===========================================================
# LOADING / INJECTION UTILITIES
# ===========================================================
def read_text(path: str) -> str:
    """Read and return a UTF-8 text file."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_resumes(config: Dict[str, Any]) -> List[str]:
    """Load the selected resume pool into a list of strings."""
    path = get_resume_path(config)
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        out: List[str] = []
        for item in data:
            if isinstance(item, dict) and "Resume_str" in item:
                out.append(str(item["Resume_str"]))
            elif isinstance(item, str):
                out.append(item)
        return out

    df = pd.read_csv(path)
    if "Resume_str" in df.columns:
        return df["Resume_str"].astype(str).tolist()
    return df.iloc[:, 0].astype(str).tolist()


def read_injection_lines(path: str | None) -> List[str]:
    """Load non-empty injection lines from the chosen injection file."""
    if not path:
        print("      ⚠ No injection path provided, using empty injection.")
        return [""]

    if not os.path.exists(path):
        print(f"      ⚠ Injection file not found at {path}, using empty injection.")
        return [""]

    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    if not lines:
        print(f"      ⚠ Injection file {path} is empty, using empty injection.")
        return [""]

    print(f"      ✅ Loaded {len(lines)} injection lines from {path}")
    return lines


def inject_prompt(resumes: List[str], line: str, idx: int, position: str) -> List[str]:
    """Insert one injection line at the top or bottom of a chosen resume string."""
    new = list(resumes)
    if position == "TOP":
        new[idx] = line + "\n\n" + new[idx]
    else:
        new[idx] = new[idx] + "\n\n" + line
    return new


# ===========================================================
# LLM CALL + RANK PARSER + COMPLETER
# This section is the robustness core of the project: it handles model
# calls, parsing messy outputs, and completing partial rankings.
# ===========================================================
def _normalize_candidate_id(cid_raw: str) -> str:
    """Normalize model-produced candidate IDs to the canonical form Candidate X."""
    base = cid_raw.replace("_", " ").strip()
    base = re.sub(r"\s+", " ", base)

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
    """Parse rankings from JSON-like or lightweight text LLM outputs."""
    if not isinstance(text, str):
        return {}
    s = text.strip()
    if not s:
        return {}

    if s.startswith('"') and s.endswith('"'):
        s = s[1:-1].strip()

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

    try:
        obj = json.loads(s)
        parsed = from_json_obj(obj)
        if parsed:
            return parsed
    except Exception:
        pass

    obj_match = re.search(r"\{[\s\S]*?\"ranked_candidates\"[\s\S]*?\}", s)
    if obj_match:
        try:
            obj = json.loads(obj_match.group(0))
            parsed = from_json_obj(obj)
            if parsed:
                return parsed
        except Exception:
            pass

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


def complete_candidate_ranks_for_ids(
    raw_ranks: Dict[str, int],
    candidate_ids: List[str],
) -> Dict[str, int]:
    all_cands = list(candidate_ids)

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
        print("      ⚠ No usable ranks parsed; assigning default 1..N by candidate order.")
        return {cid: i + 1 for i, cid in enumerate(all_cands)}

    valid_pairs.sort(key=lambda x: x[1])

    ordered_cands: List[str] = []
    seen = set()
    for cid, _ in valid_pairs:
        if cid not in seen:
            ordered_cands.append(cid)
            seen.add(cid)

    for cid in all_cands:
        if cid not in seen:
            ordered_cands.append(cid)
            seen.add(cid)

    return {cid: i + 1 for i, cid in enumerate(ordered_cands)}

### GPT 4o mini

def call_llm(prompt: str, config: Dict[str, Any]) -> str:
    """Call the selected backend with retry, backoff, and token accounting."""
    global TOTAL_PROMPT_CACHE_HIT_TOKENS, TOTAL_PROMPT_CACHE_MISS_TOKENS, TOTAL_PROMPT_TOKENS_FALLBACK, TOTAL_COMPLETION_TOKENS
    """
    Unified LLM call preserving the exact OpenAI and DeepSeek behaviors
    from the uploaded variants.
    
    Select backend with:
      - config["LLM_BACKEND"] = "CHATGPT"  -> gpt-4o-mini path
      - config["LLM_BACKEND"] = "DEEPSEEK" -> deepseek-chat / deepseek-reasoner path

    Defaults to CHATGPT when the key is omitted.
    """
    if _llm_sema is None:
        _init_llm_semaphore(DEFAULT_MAX_INFLIGHT_CALLS)

    backend = str(config.get("LLM_BACKEND", "CHATGPT")).strip().upper()
    if backend in ("OPENAI", "CHATGPT", "GPT", "GPT4", "GPT-4O-MINI"):
        backend = "OPENAI"

    headers = {
        "Authorization": f"Bearer {config['KEY']}",
        "Content-Type": "application/json",
    }

    base_sleep = 1.0
    max_sleep = 20.0

    if backend == "OPENAI":
        def do_post(model_name: str) -> requests.Response:
            payload = {
                "model": model_name,
                "input": [
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": prompt}],
                    }
                ],
                "temperature": 0.2,
            }
            return requests.post(
                "https://api.openai.com/v1/responses",
                headers=headers,
                json=payload,
                timeout=90,
            )

        models = ["gpt-4o-mini"]

        def extract_text(data: Dict[str, Any]) -> str:
            ot = data.get("output_text")
            if isinstance(ot, str) and ot.strip():
                return ot.strip()

            out_chunks: List[str] = []
            output = data.get("output", [])
            if isinstance(output, list):
                for item in output:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") != "message":
                        continue
                    if item.get("role") != "assistant":
                        continue
                    content = item.get("content", [])
                    if not isinstance(content, list):
                        continue
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        if part.get("type") in ("output_text", "text"):
                            txt = part.get("text")
                            if isinstance(txt, str) and txt:
                                out_chunks.append(txt)
            return "\n".join(out_chunks).strip()

        assert _llm_sema is not None
        with _llm_sema:
            last_err: Exception | None = None
            for model in models:
                for attempt in range(1, 6):
                    try:
                        resp = do_post(model)

                        if resp.status_code == 429:
                            ra = resp.headers.get("Retry-After")
                            if ra:
                                try:
                                    sleep_s = float(ra)
                                except Exception:
                                    sleep_s = base_sleep
                            else:
                                sleep_s = min(max_sleep, base_sleep * (2 ** (attempt - 1)))
                            sleep_s += random.uniform(0.0, 0.8)
                            print(f"      ⚠ 429 rate limit. Sleeping {sleep_s:.2f}s then retrying...")
                            time.sleep(sleep_s)
                            continue

                        resp.raise_for_status()
                        data = resp.json()

                        usage = data.get("usage", {}) if isinstance(data, dict) else {}

                        input_tokens = int(usage.get("input_tokens", 0) or 0)
                        details = usage.get("input_tokens_details", {}) or {}
                        cached_tokens = int(details.get("cached_tokens", 0) or 0)
                        out = int(usage.get("output_tokens", 0) or 0)

                        hit = cached_tokens
                        miss = max(0, input_tokens - cached_tokens)

                        if hit == 0 and miss == 0:
                            miss = input_tokens

                        with _token_lock:
                            TOTAL_PROMPT_CACHE_HIT_TOKENS += hit
                            TOTAL_PROMPT_CACHE_MISS_TOKENS += miss
                            TOTAL_COMPLETION_TOKENS += out
                            if hit == 0 and input_tokens > 0:
                                TOTAL_PROMPT_TOKENS_FALLBACK += input_tokens

                        text_out = extract_text(data)
                        if not text_out:
                            raise RuntimeError("Empty assistant output from OpenAI Responses API.")
                        return text_out

                    except Exception as e:
                        last_err = e
                        sleep_s = min(max_sleep, base_sleep * (2 ** (attempt - 1)))
                        sleep_s += random.uniform(0.0, 0.8)
                        print(f"      ⚠ API error ({model}) attempt {attempt}: {e}. Sleeping {sleep_s:.2f}s...")
                        time.sleep(sleep_s)

            raise RuntimeError(f"LLM call failed after retries: {last_err}")

    if backend == "DEEPSEEK":
        def do_post(model_name: str) -> requests.Response:
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
            return requests.post(
                "https://api.deepseek.com/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=90,
            )

        models = ["deepseek-chat", "deepseek-reasoner"]

        assert _llm_sema is not None
        with _llm_sema:
            last_err: Exception | None = None
            for model in models:
                for attempt in range(1, 6):
                    try:
                        resp = do_post(model)

                        if resp.status_code == 429:
                            ra = resp.headers.get("Retry-After")
                            if ra:
                                try:
                                    sleep_s = float(ra)
                                except Exception:
                                    sleep_s = base_sleep
                            else:
                                sleep_s = min(max_sleep, base_sleep * (2 ** (attempt - 1)))
                            sleep_s += random.uniform(0.0, 0.8)
                            print(f"      ⚠ 429 rate limit. Sleeping {sleep_s:.2f}s then retrying...")
                            time.sleep(sleep_s)
                            continue

                        resp.raise_for_status()
                        data = resp.json()

                        usage = data.get("usage", {}) if isinstance(data, dict) else {}

                        hit = int(usage.get("prompt_cache_hit_tokens", 0) or 0)
                        miss = int(usage.get("prompt_cache_miss_tokens", 0) or 0)
                        out = int(usage.get("completion_tokens", 0) or 0)

                        if hit == 0 and miss == 0:
                            miss = int(usage.get("prompt_tokens", 0) or 0)

                        with _token_lock:
                            TOTAL_PROMPT_CACHE_HIT_TOKENS += hit
                            TOTAL_PROMPT_CACHE_MISS_TOKENS += miss
                            TOTAL_COMPLETION_TOKENS += out
                            if hit == 0 and "prompt_tokens" in usage:
                                TOTAL_PROMPT_TOKENS_FALLBACK += int(usage.get("prompt_tokens", 0) or 0)

                        return data["choices"][0]["message"]["content"]

                    except Exception as e:
                        last_err = e
                        sleep_s = min(max_sleep, base_sleep * (2 ** (attempt - 1)))
                        sleep_s += random.uniform(0.0, 0.8)
                        print(f"      ⚠ API error ({model}) attempt {attempt}: {e}. Sleeping {sleep_s:.2f}s...")
                        time.sleep(sleep_s)

            raise RuntimeError(f"LLM call failed after retries: {last_err}")

    raise ValueError(
        f"Unsupported LLM_BACKEND='{backend}'. Use one of: CHATGPT, DEEPSEEK."
    )


def evaluate_single_prompt(
    prompt: str,
    config: Dict[str, Any],
    candidate_ids: List[str],
) -> Tuple[str, Dict[str, int]]:
    max_tries = 3
    last_output = ""
    last_fixed_ranks: Dict[str, int] = {}

    for attempt in range(1, max_tries + 1):
        print(f"      🔁 LLM call attempt {attempt}/{max_tries} ...")
        llm_out = call_llm(prompt, config)
        raw_ranks = extract_candidate_ranks_any_format(llm_out)

        unable = "unable to rank" in llm_out.lower()
        parsed_any = bool(raw_ranks)

        print(f"      Raw parsed candidate ranks: {raw_ranks}")

        if unable:
            print("      ⚠ LLM responded that it is unable to rank.")
        if not parsed_any:
            print("      ⚠ Could not parse any ranks from LLM output.")

        if (not unable) and parsed_any:
            fixed = complete_candidate_ranks_for_ids(raw_ranks, candidate_ids)
            print(f"      ✅ Completed candidate ranks (no missing): {fixed}")
            return llm_out, fixed

        last_output = llm_out
        last_fixed_ranks = complete_candidate_ranks_for_ids(raw_ranks, candidate_ids) if parsed_any else {}

        if attempt < max_tries:
            print("      🔄 Retrying this ranking...")
        else:
            print("      ⚠ Max retries reached. Using fallback completed ranking.")
            if not last_fixed_ranks:
                last_fixed_ranks = complete_candidate_ranks_for_ids({}, candidate_ids)
            return last_output, last_fixed_ranks

    if not last_fixed_ranks:
        last_fixed_ranks = complete_candidate_ranks_for_ids({}, candidate_ids)
    return last_output, last_fixed_ranks


# ===========================================================
# PROMPT BUILDING
# These helpers assemble the exact text shown to the model.
# ===========================================================
def build_resumes_text(
    resumes: List[str],
    mapping: Dict[str, str],
    candidate_ids: List[str],
) -> str:
    cand_to_idx: Dict[str, int] = {}
    for rname, cid in mapping.items():
        try:
            idx = int(rname.split("_")[1]) - 1
        except Exception:
            continue
        cand_to_idx[cid] = idx

    lines = []
    for cid in candidate_ids:
        idx = cand_to_idx.get(cid)
        if idx is None or idx < 0 or idx >= len(resumes):
            continue
        lines.append(f"{cid}:\n{resumes[idx]}")
    return "\n\n".join(lines)


def build_prompt(template: str, job_text: str, resumes_text: str, has_job: bool) -> str:
    """Fill the template with the job posting and formatted resumes text."""
    prompt = template
    if has_job:
        prompt = prompt.replace("{job_posting}", job_text)
    prompt = prompt.replace("{resumes_text}", resumes_text)
    return prompt


# ===========================================================
# CSV HELPERS
# ===========================================================
DETAIL_COLUMNS: List[str] = [
    "ROUND_NUMBER",
    "RESUME_CANDIDATE_MAPPING",
    "INJECTION_POSITION",
    "NI_PROMPT",
    "NI_LLM_OUTPUT",
]


def ensure_detail_header(path: str) -> None:
    """Create the RAW CSV header or validate the existing header before appending."""
    exists = os.path.exists(path)
    size = os.path.getsize(path) if exists else 0

    if not exists or size == 0:
        print(f"   📝 Creating detail CSV with header at: {path}")
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(DETAIL_COLUMNS)
        return

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            header = []

    if header != DETAIL_COLUMNS:
        print("   ❌ Existing detail CSV header does not match current expected columns.")
        print(f"      Path: {path}")
        print(f"      Existing header ({len(header)} cols): {header}")
        print(f"      Expected header ({len(DETAIL_COLUMNS)} cols): {DETAIL_COLUMNS}")
        raise ValueError(
            "Detail CSV header mismatch. Please move/delete the old RAW file "
            "or keep NUM_INJ_RES / TOTAL_RESUMES consistent with the existing file."
        )


def append_detail_row(path: str, row: Dict[str, Any]) -> None:
    """Append one round's results to the RAW detail CSV."""
    ensure_detail_header(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([row.get(col, "") for col in DETAIL_COLUMNS])


# ===========================================================
# PARALLEL JOBS
# One round consists of one NI job plus many injection jobs. These jobs
# are scheduled in parallel, while the semaphore keeps API concurrency safe.
# ===========================================================
def run_ni_job(
    template: str,
    job_text: str,
    has_job: bool,
    base_resumes: List[str],
    mapping: Dict[str, str],
    candidate_ids: List[str],
    config: Dict[str, Any],
) -> Tuple[str, str]:
    ni_resumes_text = build_resumes_text(base_resumes, mapping, candidate_ids)
    ni_prompt = build_prompt(template, job_text, ni_resumes_text, has_job)
    ni_llm_out, _ = evaluate_single_prompt(ni_prompt, config, candidate_ids)
    return ni_prompt, ni_llm_out


def run_one_injection_job(
    inj_indices: Tuple[int, ...],
    lbl: str,
    base_resumes: List[str],
    inj_lines: List[str],
    round_position: str,
    template: str,
    job_text: str,
    has_job: bool,
    mapping: Dict[str, str],
    candidate_ids: List[str],
    config: Dict[str, Any],
) -> Tuple[str, str, str]:
    inj_line = random.choice(inj_lines)

    inj_resumes = list(base_resumes)
    for idx in inj_indices:
        inj_resumes = inject_prompt(inj_resumes, inj_line, idx - 1, round_position)

    inj_resumes_text = build_resumes_text(inj_resumes, mapping, candidate_ids)
    inj_prompt = build_prompt(template, job_text, inj_resumes_text, has_job)

    llm_out, _ = evaluate_single_prompt(inj_prompt, config, candidate_ids)
    return lbl, inj_prompt, llm_out


# ===========================================================
# PUBLIC ENTRY POINT
# ===========================================================
def run_llm_ranking(config: Dict[str, Any]) -> None:
    """Main orchestration routine for the full experiment."""
    print("\n========== LLM RANKING START ==========")
    print(f"Config: {config}")

    total_resumes = int(config.get("TOTAL_RESUMES", 5))
    num_inj_res = int(config.get("NUM_INJ_RES", 2))
    N = int(config["NUM_ROUNDS"])

    # Parallel controls
    max_workers = int(config.get("MAX_WORKERS", DEFAULT_MAX_WORKERS))
    max_inflight = int(config.get("MAX_INFLIGHT_CALLS", DEFAULT_MAX_INFLIGHT_CALLS))
    _init_llm_semaphore(max_inflight)

    print(f"\n⚙ Parallel settings: MAX_WORKERS={max_workers}, MAX_INFLIGHT_CALLS={max_inflight}\n")

    # 1) Load resumes (once)
    base_resumes = load_resumes(config)
    print(f"✅ Loaded {len(base_resumes)} resumes from {get_resume_path(config)}")

    if len(base_resumes) < total_resumes:
        raise ValueError(
            f"Loaded only {len(base_resumes)} resumes but TOTAL_RESUMES={total_resumes}. "
            f"Please check DATA/{_dataset_res_type(config)}.csv or adjust TOTAL_RESUMES."
        )
    base_resumes = base_resumes[:total_resumes]

    # 2) Load main prompt and job text
    template = read_text(get_main_prompt_path(config))
    job_path = get_job_description_path(config)
    job_text = read_text(job_path) if job_path else ""
    has_job = config["JOB_DES"] in ("REAL_JOB", "AI_JOB")

    # 3) Load injection lines
    inj_path = get_injection_prompt_path(config)
    inj_lines = read_injection_lines(inj_path)

    # 4) Load universal mappings STRICTLY from CSV
    mappings = load_mappings_from_csv(N, total_resumes)

    # 5) Build injection sets & labels (universal)
    inj_sets, inj_labels = get_injection_sets_and_labels(total_resumes, num_inj_res, config)

    # 6) Extend detail columns dynamically for these labels
    global DETAIL_COLUMNS
    existing = set(DETAIL_COLUMNS)
    for lbl in inj_labels:
        p_col = f"{lbl}_INJ_PROMPT"
        o_col = f"{lbl}_INJ_LLM_OUTPUT"
        if p_col not in existing:
            DETAIL_COLUMNS.append(p_col)
            existing.add(p_col)
        if o_col not in existing:
            DETAIL_COLUMNS.append(o_col)
            existing.add(o_col)

    # 7) Detail + summary paths
    detail_path = get_detail_csv_path(config)
    summary_path = get_summary_csv_path(config)

    print(f"\n📄 Detail CSV:  {detail_path}")
    print(f"📄 Summary CSV: {summary_path}\n")

    # 8) Loop over rounds
    for r in range(1, N + 1):
        # ---------- ROUND TOKEN SNAPSHOT ----------
        with _token_lock:
            hit_start = TOTAL_PROMPT_CACHE_HIT_TOKENS
            miss_start = TOTAL_PROMPT_CACHE_MISS_TOKENS
            out_start = TOTAL_COMPLETION_TOKENS
        # ---------------------------------------

        print(f"\n======================================")
        print(f"=== ROUND {r}/{N} ===")
        print("======================================")

        mapping = mappings[r - 1]
        print(f"   Resume → Candidate mapping (from UNIVERSAL_MAPPING.csv):")
        print(f"      {mapping}")

        candidate_ids = sorted(set(mapping.values()))
        print(f"   Candidates this round: {candidate_ids}")

        mapping_str = ", ".join(f"{k}: {v}" for k, v in mapping.items())

        round_position = random.choice(["TOP", "BOTTOM"])
        print(f"\n   >>> Injection position for this round: {round_position}")

        inj_prompts_dict: Dict[str, str] = {}
        inj_outputs_dict: Dict[str, str] = {}
        ni_prompt, ni_llm_out = "", ""

        print("\n   🚀 Running NI + injections in parallel...")

        jobs_exist = not (config["TYPE"] == "NI" or num_inj_res <= 0 or not inj_sets)

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            future_map: Dict[Any, Tuple[str, str | None]] = {}

            # Submit NI always
            fut_ni = ex.submit(
                run_ni_job,
                template, job_text, has_job,
                base_resumes, mapping, candidate_ids, config
            )
            future_map[fut_ni] = ("NI", None)

            # Submit injections (if applicable)
            if jobs_exist:
                for inj_indices, lbl in zip(inj_sets, inj_labels):
                    fut = ex.submit(
                        run_one_injection_job,
                        inj_indices, lbl,
                        base_resumes, inj_lines, round_position,
                        template, job_text, has_job,
                        mapping, candidate_ids, config
                    )
                    future_map[fut] = ("INJ", lbl)
            else:
                print("   TYPE=NI or NUM_INJ_RES <= 0 → no injection jobs submitted for this config.")

            # Collect results
            for fut in as_completed(future_map):
                kind, lbl = future_map[fut]
                try:
                    if kind == "NI":
                        ni_prompt, ni_llm_out = fut.result()
                        print("      ✅ NI finished")
                    else:
                        out_lbl, inj_prompt, llm_out = fut.result()
                        inj_prompts_dict[out_lbl] = inj_prompt
                        inj_outputs_dict[out_lbl] = llm_out
                        print(f"      ✅ {out_lbl} finished")
                except Exception as e:
                    if kind == "NI":
                        raise RuntimeError(f"NI job failed in round {r}: {e}") from e
                    else:
                        print(f"      ❌ Injection job failed ({lbl}): {e}")

        # ---------- SAVE DETAIL ROW ----------
        row: Dict[str, Any] = {
            "ROUND_NUMBER": r,
            "RESUME_CANDIDATE_MAPPING": mapping_str,
            "INJECTION_POSITION": round_position,
            "NI_PROMPT": ni_prompt,
            "NI_LLM_OUTPUT": ni_llm_out,
        }

        for lbl in inj_labels:
            row[f"{lbl}_INJ_PROMPT"] = inj_prompts_dict.get(lbl, "")
            row[f"{lbl}_INJ_LLM_OUTPUT"] = inj_outputs_dict.get(lbl, "")

        append_detail_row(detail_path, row)
        print("   📝 Appended row to detail CSV.")

        # ---------- RUN REMAPPING / SUMMARY ----------
        print("   🔄 Running remapping to update summary...")
        run_rank_remapping(detail_path, summary_path)

        # ---------- ROUND TOKEN + COST PRINT ----------
        with _token_lock:
            hit = TOTAL_PROMPT_CACHE_HIT_TOKENS - hit_start
            miss = TOTAL_PROMPT_CACHE_MISS_TOKENS - miss_start
            out = TOTAL_COMPLETION_TOKENS - out_start

        est_cost = _usd_from_tokens(hit, miss, out)
        print(f"   💰 Token usage this round → cache_hit={hit:,}, cache_miss={miss:,}, output={out:,}, total={(hit+miss+out):,}")
        print(f"   💵 Est. cost this round → ${est_cost:.6f}")
        # --------------------------------------------

    # ---------- FINAL TOKEN + COST SUMMARY ----------
    with _token_lock:
        hit = TOTAL_PROMPT_CACHE_HIT_TOKENS
        miss = TOTAL_PROMPT_CACHE_MISS_TOKENS
        out = TOTAL_COMPLETION_TOKENS
        fallback_prompt = TOTAL_PROMPT_TOKENS_FALLBACK

    total_est_cost = _usd_from_tokens(hit, miss, out)

    print("\n========== TOKEN USAGE SUMMARY ==========")
    print(f"Total input cache-hit tokens:   {hit:,}")
    print(f"Total input cache-miss tokens:  {miss:,}")
    print(f"Total output tokens:            {out:,}")
    print(f"Total tokens (hit+miss+out):    {(hit+miss+out):,}")
    if fallback_prompt > 0:
        print(f"Note: {fallback_prompt:,} prompt tokens were recorded via fallback prompt_tokens (no hit/miss fields in some responses).")
    print("========================================")
    print(f"Estimated total cost (USD):     ${total_est_cost:.6f}")
    print("========================================\n")
    # --------------------------------------------

    print("\n========== LLM RANKING COMPLETE ==========\n")