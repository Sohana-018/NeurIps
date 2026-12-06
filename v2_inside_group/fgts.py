import sys
import numpy as np
import env_v2 as env

T = 2000
K_STEPS = 10         # Langevin steps per round (paper does not say how many). MY CHOICE.
SIGMA0_SQ = 4.0      # prior: theta ~ Normal(0, 4 I). MY CHOICE (paper allows any Lipschitz-log prior).
THEORY_ALPHA = 0.0135  # marker value: means "use the theory settings eta = 0.25, mu = 1/(10 e^S sqrt(T))"

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def run_fgts(seed, alpha=1.0):
    # FGTS.CDB = "Feel-Good Thompson Sampling for Contextual Dueling Bandits" (Li, Zhao, Gu 2024), Algorithm 1.
    # Experiment settings from the paper: eta = 1, mu = alpha / sqrt(T). alpha is what we sweep.
    # alpha = THEORY_ALPHA uses the theory values (eta = 0.25, mu = 1/(10 e^S sqrt(T))) instead.
    if alpha == THEORY_ALPHA:
        eta, mu = 0.25, 1.0 / (10 * np.exp(env.S) * np.sqrt(T))
    else:
        eta, mu = 1.0, alpha / np.sqrt(T)
    env.rng = np.random.default_rng(seed + 100)
    r = np.random.default_rng(seed + 1300)           # randomness for the Langevin noise
    best_score = env.scores.max()
    d = env.D
    th = [np.zeros(d), np.zeros(d)]                  # one sampled theta for each of the 2 arms (j = 1, 2)
    Z, Y = [], []                                    # z = x(a1) - x(a2), y = +1 if a1 won else -1
    played = [np.zeros(d), np.zeros(d)]              # sum of arms played in slot 1 and slot 2 so far
    regret = np.zeros(T)
    arm_idx = [0, 0]
    for t in range(T):
        n = len(Z)
        Zm = np.array(Z).reshape(-1, d); Ym = np.array(Y)
        delta = min(0.005, 0.5 / (eta * (t + 1)))    # step size: MY CHOICE (paper: 0.005 decaying 0.99 per round)
        for j in range(2):
            theta = th[j]
            other_sum = played[1 - j]                # arms played in the OTHER slot (a^{3-j})
            for _ in range(K_STEPS):
                grad = theta / SIGMA0_SQ             # gradient of the prior term
                if n:
                    # logistic loss: -eta * log sigmoid(y * z.theta)
                    grad = grad - eta * (Zm.T @ (Ym * sigmoid(-Ym * (Zm @ theta))))
                    # feel-good term: -mu * max_a' <theta, x_a' - x_other>, summed over past rounds
                    a_star = int(np.argmax(env.arms @ theta))
                    grad = grad - mu * (n * env.arms[a_star] - other_sum)
                theta = theta - delta * grad + np.sqrt(2 * delta) * r.standard_normal(d)
            th[j] = theta
            arm_idx[j] = int(np.argmax(env.arms @ theta))     # each sampled theta picks its best arm
        i, j2 = arm_idx
        win = env.duel(i, j2)
        Z.append(env.arms[i] - env.arms[j2]); Y.append(1.0 if win else -1.0)
        played[0] += env.arms[i]; played[1] += env.arms[j2]
        regret[t] = best_score - (env.scores[i] + env.scores[j2]) / 2
    return np.cumsum(regret)

if __name__ == "__main__":
    # python -m uv run fgts.py             (tries alpha = 1 and the theory settings, 3 runs each)
    # python -m uv run fgts.py 0.25 4      (your own alpha values)
    vals = [float(v) for v in sys.argv[1:]] or [1.0, THEORY_ALPHA]
    for a in vals:
        runs = [run_fgts(s, a)[-1] for s in range(3)]
        print("FGTS.CDB alpha", a, "-> total regret after", T, "rounds (3 runs):", round(float(np.mean(runs))))
