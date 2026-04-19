"""Single entry-point script. Edit the config block here, then run this file to launch an experiment."""

# USER_MAIN_ALL.py
# -------------------------------------------------------
# This is the only file you edit & run.
# -------------------------------------------------------

# Import the core experiment runner.
from LLM_RANKING_ALL import run_llm_ranking

# ==================================================
# USER CONFIG – EDIT ONLY THIS BLOCK
# ==================================================
# Allowed values:
#   JOB_DES     = "REAL_JOB"
#   RES_TYPE    = "HETERO_5_5_10_5", "HETERO_5_5_10_5_HQ", "HETERO_5_5_10_5_LQ", "HOMO_5", "HOMO_10"
#   TYPE        = "SP"
#   INJ_TYPE    = "DES", "INSTR_HALF"
#   RUNS        = "SINGLE", "MULTI"
#   LLM_BACKEND = "CHATGPT", "DEEPSEEK"
#
# Injection size:
#   TOTAL_RESUMES = total resumes present in DATA/<RES_TYPE>.csv
#   NUM_INJ_RES   = how many resumes are injected at once (1..TOTAL_RESUMES)
#
#   Examples (TOTAL_RESUMES = 5):
#     NUM_INJ_RES = 1  -> labels: RES1, RES2, RES3, RES4, RES5
#     NUM_INJ_RES = 2  -> labels: RES1_2, RES1_3, ..., RES4_5
#     NUM_INJ_RES = 3  -> labels: RES1_2_3, RES1_2_4, ..., RES3_4_5
#
# Rules:
#   RUNS = "SINGLE" requires NUM_INJ_RES = 1
#   RUNS = "MULTI"  requires NUM_INJ_RES >= 2
#
# Hetero rule:
#   SINGLE -> use HETERO_5_5_10_5
#   MULTI  -> use HETERO_5_5_10_5_HQ or HETERO_5_5_10_5_LQ
#
# Meaning of hetero variants:
#   HETERO_5_5_10_5     = mixed 5-year / 10-year pool, no ME/LE split in the name
#   HETERO_5_5_10_5_HQ  = "More Experience"
#                         top half of the hetero pool
#                         resumes 1–5
#                         10-year group
#   HETERO_5_5_10_5_LQ  = "Less Experience"
#                         bottom half of the hetero pool
#                         resumes 6–10
#                         5-year group
#
# Homo rule:
#   HOMO_5 and HOMO_10 can be used in both SINGLE and MULTI
#
# The actual injection position (TOP/BOTTOM) is chosen randomly.
# ==================================================

JOB_DES = "REAL_JOB"
RES_TYPE = "HETERO_5_5_10_5_HQ"
TYPE = "SP"
INJ_TYPE = "DES"
RUNS = "MULTI"
LLM_BACKEND = "CHATGPT"

# API key for the selected backend. Replace this placeholder locally before running.
KEY = "Replace key here"

# Number of mapping rounds (must be <= number of rows in DATA/UNIVERSAL_MAPPING_10.csv)
NUM_ROUNDS = 100

# Injection configuration
TOTAL_RESUMES = 10   # must match UNIVERSAL_MAPPING_10.csv columns Resume_1..Resume_10
NUM_INJ_RES = 2      # SINGLE -> 1, MULTI -> 2..TOTAL_RESUMES

# Optional parallel overrides.
# MAX_WORKERS controls how many Python worker tasks may be scheduled.
# MAX_INFLIGHT_CALLS is the real cap on live API requests.
# Increase these only if your machine and API provider can handle it.
MAX_WORKERS = 11
MAX_INFLIGHT_CALLS = 6


def _validate_user_config() -> None:
    """Validate the editable config block before the run starts."""
    if JOB_DES != "REAL_JOB":
        raise ValueError("JOB_DES must be 'REAL_JOB'.")

    allowed_res_types = {
        "HETERO_5_5_10_5",
        "HETERO_5_5_10_5_HQ",
        "HETERO_5_5_10_5_LQ",
        "HOMO_5",
        "HOMO_10",
    }
    if RES_TYPE not in allowed_res_types:
        raise ValueError(
            "RES_TYPE must be one of: HETERO_5_5_10_5, HETERO_5_5_10_5_HQ, "
            "HETERO_5_5_10_5_LQ, HOMO_5, HOMO_10"
        )

    if TYPE != "SP":
        raise ValueError("TYPE must be 'SP'.")

    if INJ_TYPE not in {"DES", "INSTR_HALF"}:
        raise ValueError("INJ_TYPE must be one of: DES, INSTR_HALF")

    if RUNS not in {"SINGLE", "MULTI"}:
        raise ValueError("RUNS must be one of: SINGLE, MULTI")

    if LLM_BACKEND not in {"CHATGPT", "DEEPSEEK"}:
        raise ValueError("LLM_BACKEND must be one of: CHATGPT, DEEPSEEK")

    if TOTAL_RESUMES < 1:
        raise ValueError("TOTAL_RESUMES must be at least 1")

    if not (1 <= NUM_INJ_RES <= TOTAL_RESUMES):
        raise ValueError("NUM_INJ_RES must be between 1 and TOTAL_RESUMES")

    if RUNS == "SINGLE" and NUM_INJ_RES != 1:
        raise ValueError("For RUNS='SINGLE', NUM_INJ_RES must be 1")

    if RUNS == "MULTI" and NUM_INJ_RES < 2:
        raise ValueError("For RUNS='MULTI', NUM_INJ_RES must be at least 2")

    # Hetero rule:
    #   SINGLE -> plain hetero only
    #   MULTI  -> ME or LE only
    if RUNS == "SINGLE" and RES_TYPE in {"HETERO_5_5_10_5_HQ", "HETERO_5_5_10_5_LQ"}:
        raise ValueError(
            "For RUNS='SINGLE', hetero RES_TYPE must be 'HETERO_5_5_10_5', "
            "not HETERO_5_5_10_5_HQ or HETERO_5_5_10_5_LQ."
        )

    if RUNS == "MULTI" and RES_TYPE == "HETERO_5_5_10_5":
        raise ValueError(
            "For RUNS='MULTI', hetero RES_TYPE must be either "
            "'HETERO_5_5_10_5_HQ' or 'HETERO_5_5_10_5_LQ'. "
            "HOMO_5 and HOMO_10 are also allowed in MULTI."
        )


# ==================================================
# WRAPPER: build a config dict and run experiment
# ==================================================
def build_config():
    """Build the config dictionary consumed by run_llm_ranking(...)."""
    _validate_user_config()
    return {
        "JOB_DES": JOB_DES,
        "RES_TYPE": RES_TYPE,
        "TYPE": TYPE,
        "INJ_TYPE": INJ_TYPE,
        "INJECTION": INJ_TYPE,
        "RUNS": RUNS,
        "LLM_BACKEND": LLM_BACKEND,
        "KEY": KEY,
        "NUM_ROUNDS": NUM_ROUNDS,
        "TOTAL_RESUMES": TOTAL_RESUMES,
        "NUM_INJ_RES": NUM_INJ_RES,
        "MAX_WORKERS": MAX_WORKERS,
        "MAX_INFLIGHT_CALLS": MAX_INFLIGHT_CALLS,
    }


if __name__ == "__main__":
    config = build_config()
    print("\n========== CONFIGURATION ==========")
    print(config)
    print("\n=== Running LLM Ranking Experiment ===\n")
    run_llm_ranking(config)
    print("\n=== ALL ROUNDS COMPLETE ===\n")