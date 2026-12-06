import numpy as np
import env_v2 as env

LAMBDA = 0.1   # tiny safety number so matrices can be inverted early on. MY CHOICE (paper's H has none).
BONUS = 0.5    # weight of the exploration bonus. Paper says bonus is proportional to
               # sqrt(beta_t) * (norm), but gives no number I could find. MY CHOICE, must be swept.

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fit_theta(Z, y, theta0=None):
    # Part 1: best guess of the hidden vector from past duels (logistic regression,
    # max likelihood, as in the paper's Eq. 1). Z = (arm shown first - arm shown second).
    # The paper keeps theta inside length S, so after fitting we shrink it back if needed.
    # The tiny LAMBDA is MY addition to keep the fit stable early on.
    d = Z.shape[1]
    theta = np.zeros(d) if theta0 is None else theta0.copy()
    if len(y) == 0:
        return theta
    for _ in range(10):
        p = sigmoid(Z @ theta)
        grad = Z.T @ (p - y) + LAMBDA * theta
        H = (Z * (p * (1 - p))[:, None]).T @ Z + LAMBDA * np.eye(d)
        theta = theta - np.linalg.solve(H, grad)
    n = np.linalg.norm(theta)
    if n > env.S:
        theta = theta / n * env.S            # simple shrink (approximation of the constraint)
    return theta

def uncertainty_matrix(Z, theta):
    # Part 2: how unsure are we about each pair? Paper (Appendix E.1):
    # omega(x, x')^2 proportional to beta_t * (x - x')^T H^-1 (x - x'),
    # H = sum over past duels of sigmoid_slope(z . theta) * z z^T.
    # sigmoid_slope(a) = sigmoid(a) * (1 - sigmoid(a)).
    # Duels where the result was nearly certain count less. Same arm twice gives 0.
    d = Z.shape[1]
    if len(Z):
        p = sigmoid(Z @ theta)
        H = (Z * (p * (1 - p))[:, None]).T @ Z + LAMBDA * np.eye(d)
    else:
        H = LAMBDA * np.eye(d)
    Hinv = np.linalg.inv(H)
    diff = env.arms[:, None, :] - env.arms[None, :, :]
    return np.sqrt(np.einsum('ijd,de,ije->ij', diff, Hinv, diff))

def choose_pair(theta, omega):
    # Part 3 (Algorithm 1, step 4): pick the pair maximizing
    # guessed score of arm 1 + guessed score of arm 2 + bonus. Same arm twice is allowed.
    f = env.arms @ theta
    total = f[:, None] + f[None, :] + BONUS * omega
    i, j = np.unravel_index(np.argmax(total), total.shape)
    return int(i), int(j)

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    Z, y = [], []
    for _ in range(300):
        i, j = rng.integers(0, env.N_ARMS, size=2)
        Z.append(env.arms[i] - env.arms[j]); y.append(env.duel(i, j))
    Z, y = np.array(Z), np.array(y)
    th = fit_theta(Z, y)
    cos = th @ env.theta / (np.linalg.norm(th) * np.linalg.norm(env.theta))
    print("Test 1: similarity of guessed and real theta (1.0 = perfect):", round(float(cos), 2))
    om = uncertainty_matrix(Z, th)
    print("Test 2: same arm twice ->", float(om[3, 3]), "| different arms ->", round(float(om[3, 4]), 3))
    i, j = choose_pair(th, om)
    print("Test 3: chose arms", i, j, "| best arm is", env.best)
