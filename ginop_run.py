import numpy as np
import env
from ginop_parts import fit_theta, uncertainty_matrix, choose_pair

T = 2000
TRIALS = 20

def run_ginop(seed):
    env.rng = np.random.default_rng(seed + 100)   # new luck for each run
    best_score = env.scores.max()
    Z, y = [], []
    theta = np.zeros(env.D)
    regret = np.zeros(T)
    for t in range(T):
        Zt, yt = np.array(Z).reshape(-1, env.D), np.array(y)
        theta = fit_theta(Zt, yt, theta)           # 1. learn from history
        omega = uncertainty_matrix(Zt, theta)      # 2. how unsure are we
        i, j = choose_pair(theta, omega)           # 3. pick the pair
        win = env.duel(i, j)                       # 4. see who won
        Z.append(env.arms[i] - env.arms[j]); y.append(win)
        regret[t] = best_score - (env.scores[i] + env.scores[j]) / 2
    return np.cumsum(regret)

if __name__ == "__main__":
    curves = np.array([run_ginop(s) for s in range(TRIALS)])
    avg = curves.mean(axis=0)
    print("GINOP-style learner, total regret after", T, "rounds:", round(float(avg[-1])))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.plot(avg, label="GINOP-style (my version)")
    plt.xlabel("round"); plt.ylabel("total regret"); plt.legend()
    plt.savefig("ginop_run.png")
    print("saved ginop_run.png")
