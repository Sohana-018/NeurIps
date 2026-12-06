import numpy as np
import env                                   # our world (arms, duel, scores)

LAMBDA = 1.0     # small safety number so the math never breaks (ridge). MY CHOICE, not from the paper.
BONUS = 0.5      # how much we love exploring. MY CHOICE, needs tuning (paper's value not read).

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fit_theta(Z, y, theta0=None):
    # Part 1: guess the hidden vector from past duels.
    # Z = one row per past duel: (arm shown first) minus (arm shown second), 10 numbers each.
    # y = 1 if the first arm won, else 0.
    # We find theta that makes the past results most likely (logistic regression).
    d = Z.shape[1]
    theta = np.zeros(d) if theta0 is None else theta0.copy()
    if len(y) == 0:
        return theta
    for _ in range(8):                       # a few Newton steps are enough
        p = sigmoid(Z @ theta)
        grad = Z.T @ (p - y) + LAMBDA * theta
        W = p * (1 - p)
        H = (Z * W[:, None]).T @ Z + LAMBDA * np.eye(d)
        theta = theta - np.linalg.solve(H, grad)
    return theta

def uncertainty_matrix(Z, theta):
    # Part 2: how unsure are we about each possible pair?
    # Directions we have compared a lot -> we are sure. New directions -> unsure.
    d = Z.shape[1]
    p = sigmoid(Z @ theta) if len(Z) else np.zeros(0)
    W = p * (1 - p)
    V = (Z * W[:, None]).T @ Z + LAMBDA * np.eye(d) if len(Z) else LAMBDA * np.eye(d)
    Vinv = np.linalg.inv(V)
    diff = env.arms[:, None, :] - env.arms[None, :, :]       # every pair: arm i minus arm j
    # omega[i, j] = sqrt(diff^T Vinv diff). Same arm twice gives 0, like in the paper.
    return np.sqrt(np.einsum('ijd,de,ije->ij', diff, Vinv, diff))

def choose_pair(theta, omega):
    # Part 3: pick the pair with the best (score of arm 1 + score of arm 2 + bonus).
    f = env.arms @ theta                                      # our guessed score for each arm
    total = f[:, None] + f[None, :] + BONUS * omega
    i, j = np.unravel_index(np.argmax(total), total.shape)
    return int(i), int(j)

if __name__ == "__main__":
    # Quick tests of each part
    # Test 1: after 300 random duels, our guessed theta should point the same way as the real one
    rng = np.random.default_rng(1)
    Z, y = [], []
    for _ in range(300):
        i, j = rng.integers(0, env.N_ARMS, size=2)
        Z.append(env.arms[i] - env.arms[j]); y.append(env.duel(i, j))
    Z, y = np.array(Z), np.array(y)
    th = fit_theta(Z, y)
    cos = th @ env.theta / (np.linalg.norm(th) * np.linalg.norm(env.theta))
    print("Test 1: similarity of guessed and real theta (1.0 = perfect):", round(float(cos), 2))
    # Test 2: uncertainty is 0 for the same arm twice, and positive for different arms
    om = uncertainty_matrix(Z, th)
    print("Test 2: same arm twice ->", float(om[3, 3]), "| different arms ->", round(float(om[3, 4]), 3))
    # Test 3: the pair we choose should usually include good arms
    i, j = choose_pair(th, om)
    print("Test 3: chose arms", i, j, "| best arm is", env.best)