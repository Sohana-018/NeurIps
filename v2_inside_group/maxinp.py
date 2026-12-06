import sys
import numpy as np
import env_v2 as env
from ginop2_parts import fit_theta      # same "guess the hidden vector" code as before

T = 2000
LAMBDA_MIN_START = 1.0   # random exploration until the pair-matrix is "full enough" (paper: lambda_min >= 1)

def run_maxinp(seed, eta=1.0):
    # MaxInP = "Maximum Informative Pair" (Saha 2021, Algorithm 1).
    env.rng = np.random.default_rng(seed + 100)
    pick = np.random.default_rng(seed + 900)       # randomness for the first random duels
    best_score = env.scores.max()
    d = env.D
    V = np.zeros((d, d))                           # V = sum of (x - y)(x - y)^T over past duels, NO sigmoid weights
    Z, y = [], []
    theta = np.zeros(d)
    regret = np.zeros(T)
    diff = env.arms[:, None, :] - env.arms[None, :, :]      # all pair differences x - y
    for t in range(T):
        if np.linalg.eigvalsh(V)[0] < LAMBDA_MIN_START:     # start-up: not enough information yet
            i, j = pick.integers(0, env.N_ARMS, size=2)
        else:
            theta = fit_theta(np.array(Z), np.array(y), theta)
            Vinv = np.linalg.inv(V)
            width = np.sqrt(np.einsum('ijd,de,ije->ij', diff, Vinv, diff))   # ||x - y|| in V^-1
            ucb = diff @ theta + eta * width                # optimistic "x beats y" score
            np.fill_diagonal(ucb, np.inf)                   # an arm is not compared with itself
            promising = np.where((ucb > 0).all(axis=1))[0]  # arms that could still beat every other arm
            if len(promising) == 0:                         # safety fallback (MY CHOICE)
                promising = np.arange(env.N_ARMS)
            sub = width[np.ix_(promising, promising)]       # among them, pick the most uncertain pair
            a, b = np.unravel_index(np.argmax(sub), sub.shape)
            i, j = promising[a], promising[b]
        win = env.duel(i, j)
        z = env.arms[i] - env.arms[j]
        V += np.outer(z, z)
        Z.append(z); y.append(win)
        regret[t] = best_score - (env.scores[i] + env.scores[j]) / 2
    return np.cumsum(regret)

if __name__ == "__main__":
    # Usage: python -m uv run maxinp.py            (tries eta = 190 and eta = 1, 3 runs each)
    #        python -m uv run maxinp.py 0.5 1 2    (tries several eta values)
    etas = [float(v) for v in sys.argv[1:]] or [190.0, 1.0]
    for eta in etas:
        runs = [run_maxinp(s, eta)[-1] for s in range(3)]
        print("MaxInP eta", eta, "-> total regret after", T, "rounds (3 runs):", round(float(np.mean(runs))))
