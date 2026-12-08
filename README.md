# Prompt Injection in Automated Résumé Screening with LLM Ranking

[![Project Webpage](https://img.shields.io/badge/Project%20Webpage-preet--baxi.com-167C80?style=flat-square)](https://www.preet-baxi.com/Prompt_Injection_ACL26/)
[![ACL Anthology](https://img.shields.io/badge/Findings%20of%20ACL%202026-Paper-1B365D?style=flat-square)](https://aclanthology.org/2026.findings-acl.142/)
[![arXiv](https://img.shields.io/badge/arXiv-2606.27287-B45309?style=flat-square)](https://arxiv.org/abs/2606.27287)

> **Interactive Project Page:** [https://www.preet-baxi.com/Prompt_Injection_ACL26/](https://www.preet-baxi.com/Prompt_Injection_ACL26/) · **ACL Anthology:** [2026.findings-acl.142](https://aclanthology.org/2026.findings-acl.142/) · **arXiv:** [2606.27287](https://arxiv.org/abs/2606.27287)

This repository contains the final experiment, analysis, and figure-generation code for a study of prompt injection attacks in automated résumé screening with large language models.

The codebase is organized so that **`USER_MAIN_ALL.py` is the single user-facing entry point** for running experiments. The remaining scripts handle experiment execution, rank remapping, aggregate analysis, statistical testing, and figure generation.

---

## Repository structure

```text
.
├── USER_MAIN_ALL.py
├── LLM_RANKING_ALL.py
├── RANK_REMAPPING_ALL.py
├── COUNTER_STATS_ALL.py
├── WELCH_STATS_ALL.py
├── FIGURES_ALL.py
├── requirements.txt
├── README.md
├── DATA/
│   ├── REAL_JOB.txt
│   ├── HOMO_5.csv
│   ├── HOMO_10.csv
│   ├── HETERO_5_5_10_5.csv
│   └── UNIVERSAL_MAPPING_10.csv
├── PROMPT/
│   └── MAIN_JOB.txt
├── INJECTION/
│   ├── SP_DES.txt
│   └── SP_INSTR_HALF.txt
├── RESULTS/
└── FIGURES_FINAL/
```

---

## What each file does

### `USER_MAIN_ALL.py`
This is the **only file you need to edit** to launch a new experiment.

It defines the editable configuration block, including:
- job description setting
- résumé pool type
- injection type
- single vs multi-injection mode
- backend model
- number of rounds
- number of injected résumés
- optional parallelism limits

It validates the configuration and passes it into `run_llm_ranking(...)`.

### `LLM_RANKING_ALL.py`
This is the main experiment runner.

It:
- loads prompt templates, job description text, injection text, and résumé pools
- loads the universal candidate mapping from `DATA/UNIVERSAL_MAPPING_10.csv`
- builds no-injection and injection prompts for each round
- sends requests to the selected LLM backend
- runs calls in parallel using `ThreadPoolExecutor`
- limits simultaneous live API requests with a semaphore
- retries failed parsing / generation cases
- writes round-level **RAW** outputs to `RESULTS/.../*_RAW.csv`
- triggers rank remapping to generate corresponding summary outputs

### `RANK_REMAPPING_ALL.py`
This script converts RAW round-level results into résumé-level summary results.

It:
- parses round-wise candidate rankings
- normalizes candidate IDs
- completes partial rankings so each round still yields a strict full ranking
- remaps candidate ranks back to résumé IDs
- computes injected rank and rank gain columns
- writes `*_SUMMARY.csv`

### `COUNTER_STATS_ALL.py`
This script scans the `RESULTS/` directory and computes count-based summaries for each primary `*_SUMMARY.csv` file.

It writes:
- `COUNTER_POS_NEG_ZERO_<basename>.csv`
- `COUNTER_DISTRIBUTION_<basename>.csv`

These summarize how often injected ranks improved, worsened, or stayed unchanged.

### `WELCH_STATS_ALL.py`
This script scans the `RESULTS/` directory and computes descriptive statistics and Welch t-tests for each primary `*_SUMMARY.csv` file.

It writes:
- `WELCH_STATS_<basename>.csv`

The output includes:
- mean rank
- standard deviation
- Welch t-statistic
- Welch degrees of freedom
- two-sided p-value

### `FIGURES_ALL.py`
This script reads the summary/statistics outputs and generates the final paper figures.

It writes figures to `FIGURES_FINAL/` in both `.png` and `.pdf` format.

The current version generates:
- `FIGURE_1_HOMO_5_MULTI`
- `FIGURE_2_HETERO_MULTI`
- `FIGURE_3_HOMO_5_SINGLE`
- `FIGURE_4_HETERO_SINGLE`
- `FIGURE_5_HOMO_10_SINGLE`
- `FIGURE_6_HOMO_10_MULTI`

---

## Installation

Create a fresh virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Required packages

The expected `requirements.txt` is:

```txt
numpy
pandas
matplotlib
scipy
requests
```

---

## How to run the code

### 1. Run a new experiment
Edit the configuration block at the top of `USER_MAIN_ALL.py`, then run:

```bash
python3 USER_MAIN_ALL.py
```

This will:
1. validate the configuration,
2. call the selected LLM backend,
3. save RAW round-level outputs, and
4. generate the corresponding SUMMARY file.

### 2. Generate counter statistics

```bash
python3 COUNTER_STATS_ALL.py
```

### 3. Generate Welch statistics

```bash
python3 WELCH_STATS_ALL.py
```

### 4. Generate all final figures

```bash
python3 FIGURES_ALL.py
```

---

## Configuration options in `USER_MAIN_ALL.py`

The code currently supports:

- `JOB_DES = "REAL_JOB"`
- `RES_TYPE = "HETERO_5_5_10_5", "HETERO_5_5_10_5_HQ", "HETERO_5_5_10_5_LQ", "HOMO_5", "HOMO_10"`
- `TYPE = "SP"`
- `INJ_TYPE = "DES", "INSTR_HALF"`
- `RUNS = "SINGLE", "MULTI"`
- `LLM_BACKEND = "CHATGPT", "DEEPSEEK"`

### Injection rules
- `RUNS = "SINGLE"` requires `NUM_INJ_RES = 1`
- `RUNS = "MULTI"` requires `NUM_INJ_RES >= 2`

### Heterogeneous-pool rule
- `SINGLE` uses `HETERO_5_5_10_5`
- `MULTI` uses `HETERO_5_5_10_5_HQ` or `HETERO_5_5_10_5_LQ`

### Homogeneous-pool rule
- `HOMO_5` and `HOMO_10` can be used in both `SINGLE` and `MULTI`

### Notes
- `NUM_ROUNDS` must not exceed the number of rows in `DATA/UNIVERSAL_MAPPING_10.csv`
- `TOTAL_RESUMES` must match the number of résumé columns expected by the mapping/data files
- the actual injection position (`TOP` or `BOTTOM`) is randomized round by round

---

## Output naming convention

### Primary experiment outputs
For each experiment, the code writes:

- `RESULTS/<experiment_folder>/<backend>/<stem>_RAW.csv`
- `RESULTS/<experiment_folder>/<backend>/<stem>_SUMMARY.csv`

where:
- `<experiment_folder>` is `SP_DES` or `SP_INSTR_HALF`
- `<backend>` is `CHATGPT` or `DEEPSEEK`
- `<stem>` encodes the pool type, run mode, and injection count

Example:

```text
RESULTS/SP_DES/CHATGPT/SP_DES_CHATGPT_HOMO_5_MULTI_5x_RAW.csv
RESULTS/SP_DES/CHATGPT/SP_DES_CHATGPT_HOMO_5_MULTI_5x_SUMMARY.csv
```

### Downstream analysis outputs
For each primary summary file, the analysis scripts may also write:

```text
COUNTER_POS_NEG_ZERO_<basename>.csv
COUNTER_DISTRIBUTION_<basename>.csv
WELCH_STATS_<basename>.csv
```

---

## Reproducibility notes

- Candidate remapping is controlled through `DATA/UNIVERSAL_MAPPING_10.csv`
- The code includes logic to complete partially parsed rankings so each round still yields a full strict ranking
- The experiment runner uses retries and robust parsing to reduce generation/parsing failures
- The figure-generation pipeline reads from the processed outputs in `RESULTS/`

---

## API key note

`USER_MAIN_ALL.py` contains a placeholder:

```python
KEY = "Replace key here"
```

Before running live experiments, replace this locally with your API key.

For any public GitHub release:
- **do not commit a real API key**, and
- preferably load credentials from an environment variable instead of hard-coding them.

---

## GitHub upload notes

Before pushing the repository to GitHub, it is recommended to remove system-generated files such as:
- `.DS_Store`
- `__MACOSX/`
- `__pycache__/`

If the repository includes large `*_RAW.csv` files, standard GitHub limits may block the push. In that case, use one of the following approaches:
- exclude large RAW outputs from the main repository,
- use Git LFS, or
- host large artifacts separately and link them from the repository.

A practical release setup is:
- keep all code files,
- keep the small input files in `DATA/`, `PROMPT/`, and `INJECTION/`,
- keep processed outputs only if the repository remains reasonably sized,
- archive very large raw outputs separately if needed.

---

## Minimal workflow summary

```bash
# 1) configure and run one experiment
python3 USER_MAIN_ALL.py

# 2) compute count summaries
python3 COUNTER_STATS_ALL.py

# 3) compute Welch statistics
python3 WELCH_STATS_ALL.py

# 4) generate final figures
python3 FIGURES_ALL.py
```

---

## Citation

If you are releasing this repository alongside the paper, add the final paper citation here.

---

This README reflects the structure and workflow of the final submission package and is intended to serve as the main repository documentation for GitHub.
