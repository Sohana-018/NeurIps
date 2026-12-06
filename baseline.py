import numpy as np
import env                                   # our world from env.py (same folder)

T = 2000                                     # rounds per run
TRIALS = 20                                  # how many runs we average

def run_random(seed):
    # Dumb player: every round, pick two arms completely at random.
    rng = np.random.default_rng(seed)
    best_score = env.scores.max()            # score of the best arm
    regret = np.zeros(T)                     # regret lost in each round
    for t in range(T):
        i, j = rng.integers(0, env.N_ARMS, size=2)   # the pair we show
        win = env.duel(i, j)                 # we hear who won (a real learner would use this)
        # Regret = best score minus the average score of the two arms we showed
        regret[t] = best_score - (env.scores[i] + env.scores[j]) / 2
    return np.cumsum(regret)                 # running total of regret

if __name__ == "__main__":
    curves = np.array([run_random(s) for s in range(TRIALS)])
    avg = curves.mean(axis=0)                # average over the 20 runs
    print("Random player, total regret after", T, "rounds:", round(float(avg[-1])))
    # Save a picture of the regret curve
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.plot(avg, label="random pairs")
    plt.xlabel("round"); plt.ylabel("total regret"); plt.legend()
    plt.savefig("random_baseline.png")
    print("saved random_baseline.png")
