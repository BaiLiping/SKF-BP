# Two-target pass | Methods and results

[Overview](../../README.md) · [Scenario](../../skf_bp/scenario.py) · [Tracker](../../skf_bp/tracker.py) · [Paired analysis](../../skf_bp/report.py)

The [parallel walk](../README.md) is now the default. To reproduce this earlier experiment, run the following from the repository root.

```bash
python -m skf_bp.experiment --scenario passing --seed 100 --trials 100 --workers 6 --output results/passing
python -m skf_bp.report results/passing --plot
python -m skf_bp.replay --scenario passing --seed 111 --speed 0.4
```

## Question and design

What changes when the state estimator inside point-target belief propagation
retains higher moments of the assignment mixture? Every trial runs BP-EKF
and three SKF orders on the very same detection tuples. Orders 3 and 4 are
guarded as described below. Each method starts without tracks.

| Setting | Value |
| --- | --- |
| Truth | Two 2D point targets, 101 one-second scans numbered 0–100 |
| Encounter | Both at (150, 150) m on scan 50 with velocities (+v, 0) and (−v, 0) m/s |
| Speed at encounter | 1.0 or 0.4 m/s per target. Relative speeds are 2.0 and 0.8 m/s |
| Motion | Independent Gaussian acceleration per coordinate held for one interval, standard deviation 0.1 m/s² |
| Sensor | Cartesian position with independent Gaussian noise, standard deviation 1 m per coordinate |
| Misses and clutter | Detection probability 0.9 per target, Poisson clutter of mean 10 per scan, uniform on a 300 m square |
| Randomness | Seeds 100–199 for each speed, with separate streams for motion, detection, noise, clutter and shuffling |
| Prior and reporting | Survival 0.99, initial birth rate 1, later birth rate 0.05, initial velocity standard deviation 1.5 m/s, pruning threshold 0.0001, extraction threshold 0.5 |
| Association | Squared Mahalanobis gate 25, relative tolerance 10⁻⁸, maximum 1,000 passes |

The [original crossing scenario](https://github.com/BaiLiping/BP_Filters/blob/9a58d9dec143a4dabb202907fe31ba9e06210f7e/simulation/scenarios.py)
has four targets. This experiment uses its midpoint construction with two
opposing velocities. Propagating both backward and forward from the encounter
guarantees exact overlap. The velocities at other scans vary. The same seed
shares random draws across speeds, so the two speed settings are reported
separately. No truth, true velocities, target count, or appearance features
enter the trackers.

## What was replaced

[PointBP](../../skf_bp/_bp/filters/point.py) manages gating, the factor graph,
births, missed detections, existence probabilities, pruning and reporting for
every method. The five reference files come directly from
[BP_Filters 9a58d9d](https://github.com/BaiLiping/BP_Filters/tree/9a58d9dec143a4dabb202907fe31ba9e06210f7e).
That release pins a Bayesian Filter revision without SKF, so a minimal
snapshot of its BP source is included here. Both backends import the same
[Bayesian Filter f67b5e4](https://github.com/BaiLiping/Bayesian_Filter/tree/f67b5e467a68a1a4e53833695c144d09e9533cf3).
In a cross-check with the original checkout on seeds 7, 100 and 101 at both
speeds, all 1,197 reported states agreed exactly, including their IDs,
existence weights and covariances.

The new backend uses `ScoreKalmanFilter` for motion prediction and each
gated hit correction. Gaussian inputs under these linear models permit an
analytic update. After association, a track may have several possible
posteriors, including a missed detection. BP provides their weights conditional
on existence. All hit hypotheses start from the same prediction. Each
hypothesis uses its own observation once.

Let $w_j$, $\mu_j$ and $m_{j,\beta}$ denote each hypothesis's conditional
weight, mean and central moments. The missed-detection hypothesis retains
the prediction. Compute the mixture mean $\mu=\sum_j w_j\mu_j$ and recenter
every moment about that common mean,

$$
m_\alpha=\sum_j w_j\sum_{\beta\leq\alpha}
{\alpha\choose\beta}(\mu_j-\mu)^{\alpha-\beta}m_{j,\beta}.
$$

The exponents run across all four position and velocity coordinates. This
retains cross terms and the spread of conditional means. BP-EKF and SKF
order 2 keep only the mean and covariance. SKF orders 3 and 4 keep moments
through degrees 4 and 6 respectively. After a non-Gaussian mixture, the next
prediction propagates the entire list. Each new correction fits the score
from the predicted moments, adds the likelihood score, and recovers moments
using the package’s full Stein tests through degree $2r-3$.

**The association likelihood is an approximation.** Both backends evaluate
the normalized Gaussian innovation density using the current mean and
covariance. A polynomial score alone does not give the normalized measurement
evidence required for BP. The predicted moments can change the next gate and
edge weights, but the scoring formula stays fixed. A non-Gaussian evidence
integral or a multi-scan association algorithm would be a different experiment.

## Numerical safeguards

Linear Gaussian births and predictions use the exact quadratic branch. For
higher-order posteriors, a necessary consistency check is that the matrix
$G_{\alpha,\beta}=m_{\alpha+\beta}$ for powers through degree $r-1$ is positive
semidefinite. Otherwise a squared polynomial could have negative expectation.
We require a positive diagonal and reject a minimum eigenvalue below
−10⁻¹⁰ after diagonal scaling. This check cannot prove the existence of a
valid full density. An unconstrained cubic energy can define a useful
polynomial field even when it cannot be normalized.

If a solve fails, a covariance is invalid or this check fails, the affected
hit is recomputed analytically using the predicted mean and covariance.
The same BP weight is retained. The other hit and miss hypotheses are
unchanged. No trial is discarded. Every higher-order run needed at least
one retry. With `safeguard=False` the first inconsistency on seed 100 at
1 m/s stops order 3 on scan 4 and order 4 on scan 3.

| Speed | Order | Retried hits / higher-order attempts | Share | Share of total hit weight | Crossing scans with any retry |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.0 m/s | 3 | 1,345 / 20,691 | 6.50% | 2.71% | 236 / 1,100 |
| 1.0 m/s | 4 | 2,792 / 20,700 | 13.49% | 6.19% | 493 / 1,100 |
| 0.4 m/s | 3 | 1,685 / 22,948 | 7.34% | 2.73% | 243 / 1,100 |
| 0.4 m/s | 4 | 4,047 / 22,948 | 17.64% | 6.69% | 599 / 1,100 |

The weight column divides summed conditional hit weights on retried edges
by summed weights on all hit edges, including Gaussian starts. One scan can
involve many hypotheses, even on tentative tracks. A retry in a scan does
not mean that all tracks used order 2. These results cannot establish how
an unguarded SKF would perform.

## Scores and uncertainty

The primary outcome is mean GOSPA over scans 45–55 inclusive. The cutoff is
10 m, order 2 and alpha 2. The squared distance sums the squared position
errors of assigned pairs within the cutoff plus 50 m² per missed target or
extra track. We take the square root per scan, then average within trials.
The identity endpoint is separate.

For the difference in each row, subtract BP-EKF on the same trial, then
average the differences. Percentile intervals resample paired trial seeds
10,000 times with replacement, using seed 20261214. Scans within a sequence
are correlated and stay together. The intervals are marginal, with no
multiple-comparison adjustments.

| Speed | Filter | All scans (m) | Crossing (m) | Crossing difference vs BP-EKF, mm [95% interval] | Matched position RMSE (m) | CPU ms/scan |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1.0 | BP-EKF | 1.5595 | 1.4313 | reference | 0.9345 | 0.85 |
| 1.0 | BP-SKF 2 | 1.5595 | 1.4313 | 0.00 [0.00, 0.00] | 0.9345 | 1.78 |
| 1.0 | BP-SKF 3 | 1.5601 | 1.4324 | +1.08 [−0.22, +2.45] | 0.9345 | 10.15 |
| 1.0 | BP-SKF 4 | 1.5651 | 1.4314 | +0.15 [−1.02, +1.35] | 0.9418 | 51.01 |
| 0.4 | BP-EKF | 1.5607 | 1.4330 | reference | 0.9350 | 0.90 |
| 0.4 | BP-SKF 2 | 1.5607 | 1.4330 | 0.00 [0.00, 0.00] | 0.9350 | 1.87 |
| 0.4 | BP-SKF 3 | 1.5635 | 1.4342 | +1.22 [−1.51, +4.54] | 0.9360 | 10.85 |
| 0.4 | BP-SKF 4 | 1.5641 | 1.4342 | +1.17 [−0.96, +3.63] | 0.9395 | 55.14 |

Differences are calculated before rounding. Matched RMSE pools squared
Euclidean errors over all matched target instances. It excludes unmatched
objects. No BP solve reached its iteration limit. CPU times measure
`tracker.step` only, including all tentative tracks, using process time with
six parallel trials on an arm64 Mac. The EKF shares a gain across observations,
whereas this SKF calls a full update per hit. Timings describe these
implementations. A more optimized implementation could have different costs.

## Identity through the pass

For each scan, the GOSPA assignment maps truth A and B to reported track IDs.
At scan 50 both truths are identical. In 48 of the 200 sequences the assignment
labels at this tie differed between the two Gaussian controls despite identical
matched ID sets and a maximum position discrepancy by ID below 3 × 10⁻¹³ m.
Counting those changes as tracker swaps would be misleading.

We use scans 35–44 before and 56–65 after the pass. On each side the same
ordered pair of IDs must appear in at least six of ten scans, with both
targets matched and separated by at least 3 m on the voting scans. The
result is **kept** for the same pair, **swapped** for a reversal, **changed**
for a different set of IDs, and **unresolved** if either side lacks support.
This measures persistent identity outcomes. It can miss brief switches that
correct themselves.

| Speed per target | Kept | Swapped | Changed | Unresolved |
| --- | ---: | ---: | ---: | ---: |
| 1.0 m/s | 99 | 1 | 0 | 0 |
| 0.4 m/s | 86 | 8 | 0 | 6 |

The outcome was the same for every method on each seed. At 1 m/s the
swap occurred on seed 115. At 0.4 m/s swaps occurred on 111, 112, 114, 115,
147, 172, 191 and 198. The [example figure](encounter.png) uses the first
BP-EKF swap at the slower speed. The sample size limits conclusions about
rare identity events.

## Data

- [trials.csv](trials.csv) has one row per seed, speed and method. The
  `failed_solve` column includes numerical recovery and covariance failures.
  The remaining retries failed the higher-moment check.
- [scans.csv.gz](scans.csv.gz) has 80,800 scan rows. Each row includes the
  truth, matched track IDs and reported positions, errors, counts, BP
  convergence and the number of retries. ID 0 and NaN positions indicate
  missing matches. Extra reports contribute to the false-track count.
- [summary.csv](summary.csv) contains paired intervals and aggregated checks.
  [profile.csv](profile.csv) gives per-scan averages and retry counts.

The saved run used Python 3.11.17, NumPy 2.4.6, SciPy 1.17.1 and Matplotlib
3.11.2. The [reproduction commands](../../README.md#reproduce-the-comparison)
run with one numerical-library thread per worker. Runtime, rounding and
near-singular solves can vary across platforms.

For these Cartesian passes, retaining more local moments did not resolve
the identity ambiguity. The two targets share a location at the encounter
and no appearance observations are available. This test leaves open whether
a nonlinear sensor, different evidence model or additional association
history would change the result.
