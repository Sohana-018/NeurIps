import numpy as np

# World matching the paper's Appendix F (linear setting): d = 10, S = 2, 30 arms.
rng = np.random.default_rng(0)       # fixed seed, same numbers every run

N_ARMS = 30
D = 10
S = 2.0                              # the hidden vector's length is at most S

# Each arm: every one of the 10 numbers is randomly +1/sqrt(10) or -1/sqrt(10).
# (Paper, Appendix F: arms drawn uniformly from {-1/sqrt(d), +1/sqrt(d)}^d.)
arms = rng.choice([-1.0, 1.0], size=(N_ARMS, D)) / np.sqrt(D)

# Hidden vector the learner never sees. Paper says only "length at most S";
# how it was drawn is not stated, so I draw a random direction with length exactly S. (MY CHOICE)
theta = rng.normal(size=D)
theta = theta / np.linalg.norm(theta) * S

scores = arms @ theta
best = int(np.argmax(scores))
worst = int(np.argmin(scores))

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def duel(i, j):
    # 1 if arm i wins against arm j. Chance = sigmoid(score_i - score_j) (Bradley-Terry)
    return int(rng.random() < sigmoid(scores[i] - scores[j]))

if __name__ == "__main__":
    wins = sum(duel(best, worst) for _ in range(1000))
    print("best arm", best, "vs worst arm", worst)
    print("best arm won", wins, "out of 1000; expected about",
          round(1000 * sigmoid(scores[best] - scores[worst])))
