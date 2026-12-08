# NeurIPS 2026 Reproducibility Challenge

Three papers reproduced with AI agents.

| Paper | Verdict | Code and logs |
|---|---|---|
| Preference-Based Bandits (GINOP) | Inconclusive | This repo / https://huggingface.co/spaces/Sohana08/ginop-repro |
| Stochastic resonance test-time defense | Reproduces | https://huggingface.co/Sohana08/sr-repro-at-resnet18-cifar10 |
| ROVER reward-free pretraining | Verified | https://huggingface.co/Sohana08/rover-repro |

---

## GINOP Reproduction Study

Independent reproduction and follow-up evaluation of **GINOP** (**arXiv:2609.39351**) in the linear contextual dueling bandits setting (Appendix F: `d = 10`, `30` arms drawn uniformly from `{-1/sqrt(d), +1/sqrt(d)}^d`, hidden vector length `S = 2.0`, `T = 2000` rounds, Bradley-Terry logistic duel feedback), compared against re-implementations of **MaxInP**, **CoLSTIM**, and **FGTS.CDB**.

## Verdict

**inconclusive: GINOP's lead over MaxInP and FGTS did not hold on 50 fresh seeds**

- In the initial 20-seed reproduction (`seeds 0-9` for tuning, `seeds 10-19` held-out), GINOP (`275 +/- 29`) beat the baselines when baselines used theory-sized constants (`FGTS.CDB: 626`, `CoLSTIM: 614`, `MaxInP: 2358`) and beat the random-pairs control (`2380`). However, when all algorithms received the same tuning sweep, `MaxInP` (`302 +/- 105`) and `FGTS.CDB` (`308 +/- 37`) were within 1-2 standard errors of GINOP.
- In the 50-fresh-seed extension (`seeds 1000-1049`) using a shared 7-value grid `[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]` (constants picked on `seeds 0-9`), both `maxinp:2.0` (`253 +/- 31`) and `fgts:0.1` (`275 +/- 15`) achieved lower mean cumulative regret than `ginop:2.0` (`314 +/- 14`), while `colstim:2.0` (`436 +/- 11`) remained higher.

## Results

### Initial 20-seed reproduction (`v2_inside_group/results_table.md`)

Metric: cumulative regret after 2000 rounds (lower is better). Constant chosen on seeds `0-9` and evaluated on held-out seeds `10-19` (`+/-` is one standard error over those 10 seeds).

| Method | Paper (card, Fig. 1(a)) | Mine, constant tuned on seeds 0-9 (held-out 10-19) | Constant picked | Mine, theory-size constant, all 20 seeds |
|---|---|---|---|---|
| GINOP (paper's method) | about 400 | 275 (+/- 29) | 2.0 | no theory constant (bonus weight is free) |
| FGTS.CDB | about 1,330 | 308 (+/- 37) | 0.1 | 626 |
| CoLSTIM | about 2,150 | 427 (+/- 17) | 2.0 | 614 |
| MaxInP | about 2,400 | 302 (+/- 105) | 2.0 | 2358 |

Control, random pairs (not one of the paper's baselines): `2380`.

### 50 fresh seeds extension (`v2_inside_group/extension_dec1/paired_table.md`)

50 fresh seeds (`1000` to `1049`), never used to pick constants. Re-picked on seeds `0-9` from the shared grid `[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]`. Regret at 2000 rounds (lower is better). `SE` = standard error.

| Config | Mean regret | SE |
|---|---|---|
| ginop:2.0 (re-picked) | 314 | 14 |
| maxinp:2.0 (re-picked) | 253 | 31 |
| colstim:2.0 (re-picked) | 436 | 11 |
| fgts:0.1 (re-picked) | 275 | 15 |

#### Per-seed difference vs GINOP (`seeds 1000-1049`)

Positive mean means GINOP had lower regret. Seeds are matched by seed number (the world is fixed at `seed 0`, and each algorithm draws its own internal randomness).

| Config | Mean (algo minus GINOP) | SE of difference | Seeds where GINOP is better | t |
|---|---|---|---|---|
| maxinp:2.0 | -61 | 32 | 10 of 50 | -1.9 |
| colstim:2.0 | +123 | 17 | 45 of 50 | +7.4 |
| fgts:0.1 | -38 | 19 | 16 of 50 | -2.0 |

## How to Run

### Tested Versions

- Python: `3.13.1` (`requires-python = ">=3.13"`)
- `uv`: `0.13.10`
- `numpy==2.5.5`
- `matplotlib==3.11.2`

### Setup

```bash
uv sync
```

Or install dependencies directly into a Python 3.13 environment:

```bash
pip install -r v2_inside_group/requirements.txt
```

### Run v1 prototype (from repository root)

```bash
uv run env.py
uv run baseline.py
uv run ginop_parts.py
uv run ginop_run.py
```

### Run v2 reproduction and baselines (from `v2_inside_group/`)

Run the full 20-seed sweep across GINOP, MaxInP, CoLSTIM, and FGTS.CDB (writes `results.json`, `results_table.md`, and `logs/run_all_log.txt`):

```bash
cd v2_inside_group
uv run run_all.py
```

Useful variants for `run_all.py` and `compare.py`:

```bash
uv run run_all.py quick              # 2-seed sanity test (writes results_quick.json)
uv run run_all.py resume             # resume using existing results.json
uv run compare.py ginop              # run GINOP grid only
uv run compare.py maxinp             # run MaxInP grid + theory eta=190.0
uv run compare.py colstim            # run CoLSTIM grid + theory c1=8.7
uv run compare.py fgts               # run FGTS.CDB grid + theory alpha=0.0135
uv run compare.py fgts_low           # run extra FGTS values [0.05, 0.1]
uv run compare.py report             # print summary table from results.json
```

Run the 50-fresh-seed extension (writes `extension_dec1/grid_results.json`, `extension_dec1/curves.npz`, `extension_dec1/paired_table.md`, `extension_dec1/regret_curves.png`, and `extension_dec1/log.txt`):

```bash
cd v2_inside_group
uv run extension_run.py reuse=final_run_dec1/results.json
```

Or run the extension from scratch / quick mode:

```bash
uv run extension_run.py              # run full grid and 50 fresh seeds from scratch
uv run extension_run.py quick        # quick 2-grid-seed, 3-fresh-seed check
```

Run individual component scripts inside `v2_inside_group/`:

```bash
uv run env_v2.py
uv run ginop2_parts.py
uv run ginop2_run.py                 # optional args: BONUS values, e.g. 0.1 0.5 1 2
uv run maxinp.py                     # optional args: eta values, e.g. 0.5 1 2
uv run colstim.py                    # optional args: c1 values, e.g. 0.5 2
uv run fgts.py                       # optional args: alpha values, e.g. 0.25 4
uv run requirements.py               # regenerates requirements.txt from active env
```

## Files

### Root

- `.gitignore` — Excludes local virtual environment (`.venv/`, `.venv.zip`), Python caches, and editor files from git.
- `.python-version` — Pinned Python version (`3.13`).
- `pyproject.toml` — Project metadata and dependency specification (`numpy>=2.5.5`, `matplotlib>=3.11.2`).
- `uv.lock` — Locked dependency versions resolved by `uv`.
- `README.md` — Project overview, exact run instructions, results tables, verdict, and file guide.
- `src/ginop/__init__.py` — Minimal package entry point generated by `uv` (`main()`).
- `env.py` — v1 simulation world (`N_ARMS = 30`, `D = 10`, Gaussian arms normalized to length <= 1, hidden `theta` of length 2, Bradley-Terry `duel()`).
- `baseline.py` — v1 random-pairs baseline over 20 trials (`T = 2000`); saves `random_baseline.png`.
- `random_baseline.png` — Cumulative regret plot produced by `baseline.py`.
- `ginop_parts.py` — v1 building blocks for GINOP (`fit_theta`, `uncertainty_matrix`, `choose_pair`) with unit sanity tests.
- `ginop_run.py` — v1 20-trial GINOP-style runner (`T = 2000`); saves `ginop_run.png`.
- `ginop_run.png` — Cumulative regret plot produced by `ginop_run.py`.

### `v2_inside_group/`

- `v2_inside_group/env_v2.py` — Appendix F linear world (`N_ARMS = 30`, `D = 10`, `S = 2.0`, arms uniform on `{-1/sqrt(10), +1/sqrt(10)}^10`, hidden `theta` of length `2.0`).
- `v2_inside_group/ginop2_parts.py` — v2 GINOP components: regularized Newton logistic MLE with length-`S` rescaling, Fisher-weighted `H^-1` uncertainty matrix, and pair selection.
- `v2_inside_group/ginop2_run.py` — v2 GINOP runner (`T = 2000`, `TRIALS = 20`) and random-pairs control; saves `ginop2_run.png`.
- `v2_inside_group/ginop2_run.png` — Cumulative regret plot produced by `ginop2_run.py`.
- `v2_inside_group/maxinp.py` — Re-implementation of MaxInP (Saha 2021, Algorithm 1).
- `v2_inside_group/colstim.py` — Re-implementation of CoLSTIM (Bengs, Saha, Huellermeier 2022, Algorithm 1).
- `v2_inside_group/fgts.py` — Re-implementation of FGTS.CDB (Li, Zhao, Gu 2024, Algorithm 1) using Langevin updates.
- `v2_inside_group/compare.py` — Grid runner and held-out report generator (`seeds 0-9` selection, `seeds 10-19` evaluation).
- `v2_inside_group/run_all.py` — Orchestrates the full 20-seed comparison across all four algorithms and generates `results_table.md` and `logs/run_all_log.txt`.
- `v2_inside_group/extension_run.py` — Runs the shared 7-value grid re-pick on `seeds 0-9` and full 2000-round regret curves on 50 fresh seeds (`1000-1049`).
- `v2_inside_group/requirements.py` — Helper script that writes `requirements.txt` from the active Python environment.
- `v2_inside_group/requirements.txt` — Exact pinned package versions (`numpy==2.5.5`, `matplotlib==3.11.2`).
- `v2_inside_group/results.json` — Raw final cumulative regrets for the 20-seed sweep.
- `v2_inside_group/results_quick.json` — Output from a 2-seed `run_all.py quick` test run.
- `v2_inside_group/results_table.md` — Formatted comparison table and verdict from `run_all.py`.
- `v2_inside_group/logs/run_all_log.txt` — Console log from the December 1 full 20-seed run (`45.9` minutes).
- `v2_inside_group/final_run_dec1/` — Archived copy of the December 1 full run outputs (`requirements.txt`, `results.json`, `results_table.md`, `logs/run_all_log.txt`).
- `v2_inside_group/extension_dec1/grid_results.json` — 20-seed grid results across the shared 7-value grid `[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]`.
- `v2_inside_group/extension_dec1/curves.npz` — Compressed NumPy archive of full 2000-round regret curves on the 50 fresh seeds (`1000-1049`).
- `v2_inside_group/extension_dec1/paired_table.md` — Summary table and per-seed difference analysis on the 50 fresh seeds.
- `v2_inside_group/extension_dec1/regret_curves.png` — Mean cumulative regret curves with 1-SE bands over the 50 fresh seeds.
- `v2_inside_group/extension_dec1/log.txt` — Console log from the December 1 extension run (`32.3` minutes).

## My takeaway

I tried to reproduce the paper's claim that GINOP has much lower regret than FGTS, CoLSTIM, and MaxInP. My verdict is **inconclusive**.

- **What worked:** GINOP did work well—it was far better than random pairs and clearly better than CoLSTIM.
- **Fair tuning on unseen seeds:** When I gave every method the same tuning and tested on seeds it had never seen, MaxInP and FGTS came out almost the same as GINOP. The gaps were smaller than the error bars, so it's a tie.
- **Role of theory-sized constants:** The paper's big gaps only showed up when the baselines used theory-sized constants. MaxInP with `eta = 190` was as bad as random, which matches the paper's number.
- **Next step to settle it:** To settle it, I need to save the full regret curves and run more seeds. I only saved the final regret values, and 10 test seeds was too few.