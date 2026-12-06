import numpy as np

# The "world" for our preference game. No learning algorithm yet.
rng = np.random.default_rng(0)      # fixed seed so you get the same numbers every run

N_ARMS = 30                         # arm = one option we can pick
D = 10                              # each arm is described by 10 numbers

# Make 30 random arms and shrink each so its length is at most 1
arms = rng.normal(size=(N_ARMS, D))
arms = arms / np.maximum(1.0, np.linalg.norm(arms, axis=1, keepdims=True))

# Hidden secret vector. The learner never sees this. It decides which arm is best.
theta = rng.normal(size=D)
theta = theta / np.linalg.norm(theta) * 2.0

scores = arms @ theta               # score of each arm = dot product with theta
best = int(np.argmax(scores))
worst = int(np.argmin(scores))

def sigmoid(x):
    # squashes any number into the range 0 to 1
    return 1.0 / (1.0 + np.exp(-x))

def duel(i, j):
    # Show arm i against arm j. Return 1 if i wins, else 0.
    # Bradley-Terry: chance i wins = sigmoid(score_i - score_j)
    p = sigmoid(scores[i] - scores[j])
    return int(rng.random() < p)

if __name__ == "__main__":
    # Sanity check: the best arm should beat the worst arm most of the time
    wins = sum(duel(best, worst) for _ in range(1000))
    print("best arm", best, "vs worst arm", worst)
    print("best arm won", wins, "out of 1000")
    print("expected about", round(1000 * sigmoid(scores[best] - scores[worst])))