import sys, json, os
import numpy as np
import ginop2_parts as g
import ginop2_run as gr
import maxinp as mi
import colstim as cs
import fgts as fg

SEEDS = range(20)                      # same 20 seeds for both algorithms
GRID = [0.25, 0.5, 1.0, 2.0, 4.0]      # same constants for both (GINOP: BONUS, MaxInP: eta). Fixed BEFORE running.
THEORY_ETA = 190.0                     # MaxInP with the size the theory suggests (extra row, MaxInP only)
THEORY_C1 = 8.7                        # CoLSTIM with c1 = sqrt(d log T), my reading of the paper's recipe (extra row, CoLSTIM only)
THEORY_ALPHA = fg.THEORY_ALPHA          # FGTS.CDB with the theory settings (extra row, FGTS only)
FGTS_LOW = [0.05, 0.1]                 # optional extra FGTS values below the grid (its best value was at the grid edge)
FILE = "results.json"

def load():
    return json.load(open(FILE)) if os.path.exists(FILE) else {}

def save(res):
    json.dump(res, open(FILE, "w"))

def run(algo):
    res = load()
    if algo == "fgts_low":
        algo = "fgts"; values = FGTS_LOW
    else:
        values = GRID + ([THEORY_ETA] if algo == "maxinp" else [THEORY_C1] if algo == "colstim" else [THEORY_ALPHA] if algo == "fgts" else [])
    for v in values:
        key = f"{algo}:{v}"
        if key in res:
            print(key, "already done, skipping"); continue
        if algo == "ginop":
            g.BONUS = v
            finals = [float(gr.run_ginop(s)[-1]) for s in SEEDS]
        elif algo == "fgts":
            finals = [float(fg.run_fgts(s, v)[-1]) for s in SEEDS]
        elif algo == "colstim":
            finals = [float(cs.run_colstim(s, v)[-1]) for s in SEEDS]
        else:
            finals = [float(mi.run_maxinp(s, v)[-1]) for s in SEEDS]
        res[key] = finals
        save(res)                                   # saved after every value, so you can stop and restart
        print(key, "mean regret over 20 runs:", round(float(np.mean(finals))), flush=True)

def report():
    global GRID
    res = load()
    print("Total regret after 2000 rounds, mean over seeds 0-19 (lower is better)")
    for key in sorted(res):
        f = res[key]
        print(f"  {key:16s} all20={np.mean(f):7.0f}   seeds0-9={np.mean(f[:10]):7.0f}   seeds10-19={np.mean(f[10:]):7.0f}")
    print("\nFair pick: choose each algorithm's constant on seeds 0-9 only, then report seeds 10-19.")
    for algo in ("ginop", "maxinp", "colstim", "fgts"):
        grid = GRID + (FGTS_LOW if algo == "fgts" else [])
        keys = [k for k in res if k.startswith(algo + ":") and float(k.split(":")[1]) in grid]
        if keys:
            best = min(keys, key=lambda k: np.mean(res[k][:10]))
            print(f"  {algo}: picked {best.split(':')[1]} -> held-out regret (seeds 10-19) = {np.mean(res[best][10:]):.0f}  (+/- {np.std(res[best][10:], ddof=1)/np.sqrt(10):.0f}, one standard error)")

if __name__ == "__main__":
    # python -m uv run compare.py ginop     (about 2-4 minutes)
    # python -m uv run compare.py maxinp    (about 2-4 minutes)
    # python -m uv run compare.py colstim   (about 5-6 minutes)
    # python -m uv run compare.py fgts      (about 4-5 minutes)
    # python -m uv run compare.py report
    if len(sys.argv) < 2 or sys.argv[1] not in ("ginop", "maxinp", "colstim", "fgts", "fgts_low", "report"):
        print("use: compare.py ginop | maxinp | colstim | fgts | report")
    elif sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1])
