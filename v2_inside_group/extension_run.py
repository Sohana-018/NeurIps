import sys, os, json, time
import numpy as np
import ginop2_parts as g
import ginop2_run as gr
import maxinp as mi
import colstim as cs
import fgts as fg

OUT = "extension_dec1"                      # all new files go here; your final_run_dec1 folder is never touched
QUICK = "quick" in sys.argv                 # 1-minute test: 2 grid seeds, 3 fresh seeds
REUSE = None                                # optional: path to an OLD results.json to copy values from (read only)
for a in sys.argv:
    if a.startswith("reuse="):
        REUSE = a.split("=", 1)[1]

GRID = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]      # same 7 constants for all four algorithms, fixed before running
TUNE_SEEDS = range(20)                             # grid runs; picking uses seeds 0-9 only
FRESH_SEEDS = range(1000, 1050)                    # 50 new seeds, never used for picking
NAMED = {"ginop": 2.0, "maxinp": 2.0, "colstim": 2.0, "fgts": 0.1}   # the configs picked earlier
if QUICK:
    GRID = [0.1, 2.0]; TUNE_SEEDS = range(2); FRESH_SEEDS = range(1000, 1003); OUT = "extension_quick"

os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8")
def say(*a):
    t = " ".join(str(x) for x in a)
    print(t, flush=True); LOG.write(t + "\n"); LOG.flush()

def run_curve(algo, v, seed):
    # one run, returns the whole cumulative regret curve (2000 numbers)
    if algo == "ginop":
        g.BONUS = v; return gr.run_ginop(seed)
    if algo == "maxinp":
        return mi.run_maxinp(seed, v)
    if algo == "colstim":
        return cs.run_colstim(seed, v)
    return fg.run_fgts(seed, v)

def pick(res, algo):
    keys = [f"{algo}:{v}" for v in GRID if f"{algo}:{v}" in res]
    return min(keys, key=lambda k: np.mean(res[k][:10]))

say("=== extension run", time.strftime("%Y-%m-%d %H:%M:%S"), "| quick" if QUICK else "", "===")
say("grid (same for all four):", GRID, "| tuning seeds", list(TUNE_SEEDS)[:3], "... | fresh seeds", list(FRESH_SEEDS)[:3], "...")
t0 = time.time()

# ---- Part 3: same grid for all four, re-pick on seeds 0-9 ----
gfile = os.path.join(OUT, "grid_results.json")
res = json.load(open(gfile)) if os.path.exists(gfile) else {}
old = {}
if REUSE and os.path.exists(REUSE):
    old = json.load(open(REUSE))            # read only
    say("reusing finished values from", REUSE, "(read only)")
for algo in ("ginop", "maxinp", "colstim", "fgts"):
    for v in GRID:
        key = f"{algo}:{v}"
        if key in res: continue
        if key in old and len(old[key]) == 20 and not QUICK:
            res[key] = old[key]; say(key, "copied from old results")
        else:
            res[key] = [float(run_curve(algo, v, s)[-1]) for s in TUNE_SEEDS]
            say(key, "mean over tuning seeds:", round(float(np.mean(res[key]))), f"({(time.time()-t0)/60:.1f} min elapsed)")
        json.dump(res, open(gfile, "w"))

picked = {}
say("\nRe-pick on seeds 0-9 only (same grid for everyone):")
for algo in ("ginop", "maxinp", "colstim", "fgts"):
    k = pick(res, algo); v = float(k.split(":")[1]); picked[algo] = v
    f = res[k]
    say(f"  {algo}: picked {v}  seeds0-9={np.mean(f[:10]):.0f}  seeds10-19={np.mean(f[10:]) if len(f)>10 else float('nan'):.0f}")

# ---- Parts 1 and 2: full curves on 50 fresh seeds for the tuned configs ----
configs = {}
for algo in ("ginop", "maxinp", "colstim", "fgts"):
    configs[f"{algo}:{picked[algo]}"] = (algo, picked[algo], "re-picked")
    if f"{algo}:{NAMED[algo]}" not in configs and NAMED[algo] != picked[algo]:
        configs[f"{algo}:{NAMED[algo]}"] = (algo, NAMED[algo], "earlier pick")
say("\nFresh-seed configs:", list(configs))
cfile = os.path.join(OUT, "curves.npz")
curves = dict(np.load(cfile)) if os.path.exists(cfile) else {}
for key, (algo, v, _) in configs.items():
    if key in curves and curves[key].shape[0] == len(FRESH_SEEDS): continue
    curves[key] = np.array([run_curve(algo, v, s) for s in FRESH_SEEDS])
    np.savez(cfile, **curves)
    say(key, "fresh-seed mean regret:", round(float(curves[key][:, -1].mean())), f"({(time.time()-t0)/60:.1f} min elapsed)")

# ---- tables ----
n = len(FRESH_SEEDS)
lines = ["# Extension: fresh seeds and paired differences", "",
         f"{n} fresh seeds ({FRESH_SEEDS[0]} to {FRESH_SEEDS[-1]}), never used to pick constants. Regret at 2000 rounds, lower is better. SE = standard error.", "",
         "| Config | Mean regret | SE |", "|---|---|---|"]
for key, arr in curves.items():
    fin = arr[:, -1]
    lines.append(f"| {key} ({configs[key][2]}) | {fin.mean():.0f} | {fin.std(ddof=1)/np.sqrt(n):.0f} |")
lines += ["", "## Per-seed difference vs GINOP (same seed number; positive means GINOP is better)", "",
          "Note: the world (arms, hidden vector) is the same for every seed, and the algorithms draw their own randomness, so seeds are matched by number only. So this is a per-seed difference test, not a perfectly coupled comparison; it still shows whether a gap is bigger than the seed-to-seed noise.", "",
          "| Config | Mean (algo minus GINOP) | SE of difference | Seeds where GINOP is better | t |", "|---|---|---|---|---|"]
gkey = f"ginop:{picked['ginop']}"
for key, arr in curves.items():
    if key == gkey or key.startswith("ginop"): continue
    dlt = arr[:, -1] - curves[gkey][:, -1]
    se = dlt.std(ddof=1) / np.sqrt(n)
    lines.append(f"| {key} | {dlt.mean():+.0f} | {se:.0f} | {int((dlt > 0).sum())} of {n} | {dlt.mean()/se:+.1f} |")
lines += ["", "Rule of thumb: |t| below about 2 means the gap is within noise.", "",
          "## Re-pick on seeds 0-9 (same grid for all)", "", "| Algorithm | Picked constant |", "|---|---|"] + [f"| {a} | {picked[a]} |" for a in picked]
open(os.path.join(OUT, "paired_table.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.figure(figsize=(8, 5))
x = np.arange(1, 2001)
for key, arr in curves.items():
    m = arr.mean(axis=0); se = arr.std(axis=0, ddof=1) / np.sqrt(n)
    plt.plot(x, m, label=f"{key} ({configs[key][2]})")
    plt.fill_between(x, m - se, m + se, alpha=0.25)
plt.xlabel("round"); plt.ylabel("cumulative regret (mean, band = 1 SE)")
plt.title(f"Tuned configs on {n} fresh seeds"); plt.legend(fontsize=8)
plt.savefig(os.path.join(OUT, "regret_curves.png"), dpi=130, bbox_inches="tight")
say("\nwrote", OUT + "\\paired_table.md,", OUT + "\\regret_curves.png,", OUT + "\\curves.npz,", OUT + "\\grid_results.json")
say(f"total minutes: {(time.time()-t0)/60:.1f}")
