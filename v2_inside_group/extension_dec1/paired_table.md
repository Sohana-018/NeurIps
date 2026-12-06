# Extension: fresh seeds and paired differences

50 fresh seeds (1000 to 1049), never used to pick constants. Regret at 2000 rounds, lower is better. SE = standard error.

| Config | Mean regret | SE |
|---|---|---|
| ginop:2.0 (re-picked) | 314 | 14 |
| maxinp:2.0 (re-picked) | 253 | 31 |
| colstim:2.0 (re-picked) | 436 | 11 |
| fgts:0.1 (re-picked) | 275 | 15 |

## Per-seed difference vs GINOP (same seed number; positive means GINOP is better)

Note: the world (arms, hidden vector) is the same for every seed, and the algorithms draw their own randomness, so seeds are matched by number only. So this is a per-seed difference test, not a perfectly coupled comparison; it still shows whether a gap is bigger than the seed-to-seed noise.

| Config | Mean (algo minus GINOP) | SE of difference | Seeds where GINOP is better | t |
|---|---|---|---|---|
| maxinp:2.0 | -61 | 32 | 10 of 50 | -1.9 |
| colstim:2.0 | +123 | 17 | 45 of 50 | +7.4 |
| fgts:0.1 | -38 | 19 | 16 of 50 | -2.0 |

Rule of thumb: |t| below about 2 means the gap is within noise.

## Re-pick on seeds 0-9 (same grid for all)

| Algorithm | Picked constant |
|---|---|
| ginop | 2.0 |
| maxinp | 2.0 |
| colstim | 2.0 |
| fgts | 0.1 |
