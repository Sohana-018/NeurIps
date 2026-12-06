import sys, os, time, platform
import numpy as np
import compare as c
import ginop2_run as gr
from importlib.metadata import version

QUICK = "quick" in sys.argv          # tiny test run (2 seeds), only to check the script works
RESUME = "resume" in sys.argv        # keep earlier results.json instead of starting from scratch
os.makedirs("logs", exist_ok=True)
LOG = open("logs/run_all_log.txt", "w", encoding="utf-8")

def say(*a):
    text = " ".join(str(x) for x in a)
    print(text, flush=True)
    LOG.write(text + "\n"); LOG.flush()

class Tee:                           # also copies everything the other files print into the log
    def write(self, s):
        sys.__stdout__.write(s); LOG.write(s); LOG.flush()
    def flush(self):
        sys.__stdout__.flush()

if QUICK:
    c.SEEDS = range(2); c.GRID = [1.0]; c.FGTS_LOW = [0.1]; c.FILE = "results_quick.json"
else:
    c.FILE = "results.json"
if os.path.exists(c.FILE) and not RESUME:
    os.remove(c.FILE)

say("=== GINOP reproduction: full run ===")
say("started:", time.strftime("%Y-%m-%d %H:%M:%S"))
say("python", platform.python_version(), "| numpy", version("numpy"), "| matplotlib", version("matplotlib"))
say("setup: d=10, 30 arms (+-1/sqrt(d)), hidden vector length 2, T=2000, seeds", list(c.SEEDS))
say("constants grid (same for all four):", c.GRID, "| extra FGTS:", c.FGTS_LOW)
say("theory rows: MaxInP eta", c.THEORY_ETA, "| CoLSTIM c1", c.THEORY_C1, "| FGTS alpha", c.THEORY_ALPHA)
sys.stdout = Tee()

t0 = time.time()
print("Random-pairs control:", round(float(np.mean([gr.run_random(s)[-1] for s in c.SEEDS]))))
for algo in ("ginop", "maxinp", "colstim", "fgts", "fgts_low"):
    print(f"--- {algo} ({time.strftime('%H:%M:%S')}) ---")
    c.run(algo)
print("--- report ---")
c.report()
sys.stdout = sys.__stdout__

# ---- results table file ----
res = c.load()
def held(key):
    f = res.get(key)
    if not f or len(f) < 20: return None
    return float(np.mean(f[10:])), float(np.std(f[10:], ddof=1) / np.sqrt(10))
def best_key(algo):
    grid = c.GRID + (c.FGTS_LOW if algo == "fgts" else [])
    keys = [k for k in res if k.startswith(algo + ":") and float(k.split(":")[1]) in grid]
    return min(keys, key=lambda k: np.mean(res[k][:10])) if keys else None
def fmt(h):
    return "n/a" if h is None else f"{h[0]:.0f} (+/- {h[1]:.0f})"
rows = [("GINOP (paper's method)", "about 400", "ginop", None),
        ("FGTS.CDB", "about 1,330", "fgts", f"fgts:{c.THEORY_ALPHA}"),
        ("CoLSTIM", "about 2,150", "colstim", f"colstim:{c.THEORY_C1}"),
        ("MaxInP", "about 2,400", "maxinp", f"maxinp:{c.THEORY_ETA}")]
out = ["# GINOP reproduction: paper number vs my number", "",
       "Metric: cumulative regret after 2000 rounds (lower is better). Linear case, d=10, 30 arms, hidden vector length S=2.",
       "Paper numbers are from the claim card (Figure 1(a), 20 trials). My numbers: 20 seeds, constant chosen on seeds 0-9, "
       "reported on seeds 10-19 (+/- is one standard error over those 10 seeds).", "",
       "| Method | Paper (card) | Mine, constant tuned on seeds 0-9 (held-out) | Constant picked | Mine, theory-size constant, all 20 seeds |",
       "|---|---|---|---|---|"]
for name, paper, algo, theo in rows:
    bk = best_key(algo)
    th = "no theory constant (bonus weight is free)" if theo is None else (f"{np.mean(res[theo]):.0f}" if theo in res else "n/a")
    out.append(f"| {name} | {paper} | {fmt(held(bk)) if bk else 'n/a'} | {bk.split(':')[1] if bk else 'n/a'} | {th} |")
rnd = np.mean([gr.run_random(s)[-1] for s in c.SEEDS])
out += ["", f"Control, random pairs (not one of the paper's baselines): {rnd:.0f}", "",
        "## Verdict: INCONCLUSIVE", "",
        "Reason: GINOP is clearly better than random pairs, and baselines with theory-size constants are far worse than GINOP, "
        "which matches the order on the card. But when every method gets the same tuning sweep and held-out seeds, the baselines "
        "(MaxInP, FGTS.CDB) are within about one to two standard errors of GINOP, so the claim that GINOP is clearly the best is not "
        "reproduced here. The card's exact baseline numbers are also not reproduced except for MaxInP with a theory-size constant.", "",
        "## What is approximated or missing",
        "- GINOP: the paper's beta_t is replaced by one tuned constant; small ridge added; length cap on theta is a simple rescale.",
        "- Baselines are my re-implementations from the papers' pseudocode; CoLSTIM and FGTS.CDB constants and the FGTS step schedule are my choices.",
        "- One fixed world (arms and hidden vector from seed 0), 20 duel-randomness seeds; only d=10; 5-value constant grid.",
        "- Card numbers are one reference, not a target; I did not tune toward them."]
open("results_table.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
say("")
say("wrote results_table.md and logs/run_all_log.txt")
say("total time (minutes):", round((time.time() - t0) / 60, 1))
LOG.close()
