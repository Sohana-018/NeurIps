import sys
import numpy as np
import env_v2 as env
import ginop2_parts as g

T = 2000
TRIALS = 20

def run_ginop(seed):
    env.rng = np.random.default_rng(seed + 100)
    best_score = env.scores.max()
    Z, y = [], []
    theta = np.zeros(env.D)
    regret = np.zeros(T)
    for t in range(T):
        Zt, yt = np.array(Z).reshape(-1, env.D), np.array(y)
        theta = g.fit_theta(Zt, yt, theta)
        omega = g.uncertainty_matrix(Zt, theta)
        i, j = g.choose_pair(theta, omega)
        win = env.duel(i, j)
        Z.append(env.arms[i] - env.arms[j]); y.append(win)
        regret[t] = best_score - (env.scores[i] + env.scores[j]) / 2
    return np.cumsum(regret)

def run_random(seed):
    # control only: random pairs, not one of the paper's baselines
    r = np.random.default_rng(seed + 500)
    env.rng = np.random.default_rng(seed + 100)
    reg = [env.scores.max() - (env.scores[a] + env.scores[b]) / 2
           for a, b in r.integers(0, env.N_ARMS, size=(T, 2))]
    return np.cumsum(reg)

if __name__ == "__main__":
    # Usage: python -m uv run ginop2_run.py            (uses BONUS from ginop2_parts.py)
    #        python -m uv run ginop2_run.py 0.1 0.5 1 2 (tries several BONUS values)
    values = [float(v) for v in sys.argv[1:]] or [g.BONUS]
    print("Random-pairs control:", round(float(np.mean([run_random(s)[-1] for s in range(TRIALS)]))))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for b in values:
        g.BONUS = b
        avg = np.mean([run_ginop(s) for s in range(TRIALS)], axis=0)
        print("BONUS", b, "-> total regret after", T, "rounds:", round(float(avg[-1])))
        plt.plot(avg, label=f"GINOP-style, BONUS={b}")
    plt.xlabel("round"); plt.ylabel("total regret"); plt.legend()
    plt.savefig("ginop2_run.png")
    print("saved ginop2_run.png")
