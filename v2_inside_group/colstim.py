import sys
import numpy as np
import env_v2 as env
from ginop2_parts import fit_theta      # same "guess the hidden vector" code as before

T = 2000
TAU = 300      # random start-up duels. My reading of the paper's "tau = d*|X|" (the text was garbled). MY CHOICE.

def run_colstim(seed, c1=1.0):
    # CoLSTIM = "CoLST Imitator" (Bengs, Saha, Huellermeier 2022, Algorithm 1).
    # c1 is the confidence-width constant; I also use it as the clipping limit Cthresh. MY CHOICE.
    env.rng = np.random.default_rng(seed + 100)
    r = np.random.default_rng(seed + 700)          # randomness for noise draws and coin flips
    best_score = env.scores.max()
    d, n = env.D, env.N_ARMS
    M = np.zeros((d, d))                           # sum of z z^T over past duels, no sigmoid weights
    Z, y = [], []
    theta = np.zeros(d)
    regret = np.zeros(T)
    for t in range(T):
        if t < TAU:                                # start-up: random duels
            i, j = r.integers(0, n, size=2)
        else:
            theta = fit_theta(np.array(Z), np.array(y), theta)
            Minv = np.linalg.inv(M + 1e-6 * np.eye(d))
            norm = np.sqrt(np.einsum('id,de,ie->i', env.arms, Minv, env.arms))   # ||x_i|| in M^-1
            # Coin flip: with probability p_t every arm gets its own noise, otherwise all arms share one noise draw.
            # p_t = min(1, sqrt(d/(t-tau)) * log(d*T)): my reading of the GINOP paper's Appendix F, garbled in the text.
            p = min(1.0, np.sqrt(d / (t - TAU + 1)) * np.log(d * T))
            if r.random() < p:
                eps = r.logistic(size=n)           # logistic noise = the Bradley-Terry perturbation distribution
            else:
                eps = np.full(n, r.logistic())
            eps = np.clip(eps, -c1, c1)            # Cthresh = c1 (MY CHOICE)
            i = int(np.argmax(env.arms @ theta + eps * norm))        # first arm: noisy optimistic best
            zi = env.arms - env.arms[i]                               # x_k - x_i for every arm k
            wid = np.sqrt(np.einsum('kd,de,ke->k', zi, Minv, zi))
            j = int(np.argmax(zi @ theta + c1 * wid))              # second arm: toughest competitor of the first
        win = env.duel(i, j)
        z = env.arms[i] - env.arms[j]
        M += np.outer(z, z)
        Z.append(z); y.append(win)
        regret[t] = best_score - (env.scores[i] + env.scores[j]) / 2
    return np.cumsum(regret)

if __name__ == "__main__":
    # python -m uv run colstim.py            (tries c1 = 8.7 and c1 = 1, 3 runs each)
    # python -m uv run colstim.py 0.5 2      (your own values)
    vals = [float(v) for v in sys.argv[1:]] or [8.7, 1.0]
    for c1 in vals:
        runs = [run_colstim(s, c1)[-1] for s in range(3)]
        print("CoLSTIM c1", c1, "-> total regret after", T, "rounds (3 runs):", round(float(np.mean(runs))))
