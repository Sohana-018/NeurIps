# GINOP reproduction: paper number vs my number

Metric: cumulative regret after 2000 rounds (lower is better). Linear case, d=10, 30 arms, hidden vector length S=2.
Paper numbers are from the claim card (Figure 1(a), 20 trials). My numbers: 20 seeds, constant chosen on seeds 0-9, reported on seeds 10-19 (+/- is one standard error over those 10 seeds).

| Method | Paper (card) | Mine, constant tuned on seeds 0-9 (held-out) | Constant picked | Mine, theory-size constant, all 20 seeds |
|---|---|---|---|---|
| GINOP (paper's method) | about 400 | 275 (+/- 29) | 2.0 | no theory constant (bonus weight is free) |
| FGTS.CDB | about 1,330 | 308 (+/- 37) | 0.1 | 626 |
| CoLSTIM | about 2,150 | 427 (+/- 17) | 2.0 | 614 |
| MaxInP | about 2,400 | 302 (+/- 105) | 2.0 | 2358 |

Control, random pairs (not one of the paper's baselines): 2380

## Verdict: INCONCLUSIVE

Reason: GINOP is clearly better than random pairs, and baselines with theory-size constants are far worse than GINOP, which matches the order on the card. But when every method gets the same tuning sweep and held-out seeds, the baselines (MaxInP, FGTS.CDB) are within about one to two standard errors of GINOP, so the claim that GINOP is clearly the best is not reproduced here. The card's exact baseline numbers are also not reproduced except for MaxInP with a theory-size constant.

## What is approximated or missing
- GINOP: the paper's beta_t is replaced by one tuned constant; small ridge added; length cap on theta is a simple rescale.
- Baselines are my re-implementations from the papers' pseudocode; CoLSTIM and FGTS.CDB constants and the FGTS step schedule are my choices.
- One fixed world (arms and hidden vector from seed 0), 20 duel-randomness seeds; only d=10; 5-value constant grid.
- Card numbers are one reference, not a target; I did not tune toward them.
