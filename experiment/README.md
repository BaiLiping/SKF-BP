# Parallel walk | Methods and results

[Overview](../README.md) · [Scenario](../skf_bp/scenario.py) · [Tracker](../skf_bp/tracker.py) · [Analysis](../skf_bp/report.py) · [Earlier head-on pass](passing/README.md)

## Two walkers on parallel paths

The walkers begin level with one another, one metre apart. Both move along
the positive x-axis. At scan $t=0,\ldots,100$ the true positions in metres are

$$
p_A(t)=(84+1.30t,\;149.5),\qquad
p_B(t)=(84+1.32t,\;150.5).
$$

The paths stay parallel. B gains 2 cm each second, so the distance between
them is $\sqrt{1+(0.02t)^2}$ metres. It grows from 1.00 m to 2.24 m.
The slider in [the replay](../skf_bp/replay.py) follows their recent paths.

![True and estimated distance between walkers](walk.png)

| Setting | Value |
| --- | --- |
| Sampling | 101 scans, one second apart, with the initial positions on scan 0 |
| Truth | Constant walking speeds and fixed lateral spacing |
| Tracker | Constant velocity with assumed acceleration standard deviation 0.1 m/s² per axis |
| Observations | Cartesian position, independent Gaussian noise of standard deviation 1 m per coordinate |
| Detection and clutter | Detection probability 0.9 per target, Poisson clutter of mean 10 uniformly distributed over a 300 m square |
| Randomness | Seeds 100–199, with separate streams for detection, noise, clutter and shuffling |
| Prior and reporting | Survival 0.99, initial birth rate 1, later birth rate 0.05, initial velocity standard deviation 1.5 m/s, pruning threshold 0.0001, extraction threshold 0.5 |
| BP | Squared Mahalanobis gate 25, relative tolerance 10⁻⁸, maximum 1,000 passes |

The same two true trajectories are used across seeds. Detection, noise and
clutter vary. Each tracker receives the same shuffled detections for each
seed. Neither the two speeds, the lateral spacing, the target count nor
the true identities are supplied to the trackers. They have no appearance
features and no model coupling the walkers.

## What changes between methods?

The [BP recursion](../skf_bp/_bp/filters/point.py) is unchanged. BP-EKF
retains a Gaussian summary of the assignment mixture. BP-SKF uses the
Score Kalman filter to predict and update each possible assignment, then
recombines the conditional moments, including the missed-detection branch.
Orders 3 and 4 retain mixed central moments through degrees 4 and 6.
All trackers use the Gaussian innovation density to score association edges.
See the [shared update and moment formulas](passing/README.md#what-was-replaced).

The order-2 control matches BP-EKF on this Cartesian model. Their largest
absolute per-scan GOSPA difference was 4.08 × 10⁻¹² m across 10,100 paired
scans. No BP solve reached its iteration limit.

## Tracking error

The main walking score averages GOSPA from scan 5 through 100 after allowing
five scans for startup. The full sequence score also includes startup. The
GOSPA cutoff is 10 m, with order 2 and alpha 2. Squared distance includes
squared localization errors of matched targets and 50 m² per miss or false
track. Lower values are better.

| Filter | Full run (m) | Walk (m) | Paired walk difference from BP-EKF (mm), 95% interval | CPU ms/scan |
| --- | ---: | ---: | ---: | ---: |
| BP-EKF | 1.4835 | 1.3229 | reference | 1.87 |
| BP-SKF 2 | 1.4835 | 1.3229 | 0.00 [0.00, 0.00] | 3.10 |
| BP-SKF 3 | 1.4859 | 1.3251 | +2.23 [−12.31, +16.98] | 18.25 |
| BP-SKF 4 | 1.4621 | 1.2979 | −24.99 [−63.70, +2.12] | 94.91 |

The report takes within-seed differences first and resamples paired seeds
10,000 times for percentile intervals. Each resample keeps all scans of a
trial together. CPU time measures the tracker step alone on an arm64 Mac.
The SKF corrects individual hypotheses, while BP-EKF can share a gain.
The timings reflect these implementations.

Order 4 scored lower on 61 of 100 walks. Its median paired difference was
−2.13 mm. A few trials heavily affected the average. For example, on seed
167, the difference was −1.54 m, and the full-run false-track count fell
from 18 to zero. The interval for the mean includes zero.

## Distance and identity

We measure separation only when both targets have a GOSPA match. For each
of these scans the error is the absolute difference between the distance
of the two estimates and the true distance. We pool those errors over
scans 5–100 and report coverage to show how many scans contribute.

| Method | Two matches out of 9,600 | True gap (m) | Estimated gap (m) | Mean absolute gap error (m) |
| --- | ---: | ---: | ---: | ---: |
| BP-EKF | 9,480 | 1.508 | 1.990 | 0.687 |
| BP-SKF 2 | 9,480 | 1.508 | 1.990 | 0.687 |
| BP-SKF 3 | 9,477 | 1.508 | 1.990 | 0.689 |
| BP-SKF 4 | 9,494 | 1.507 | 1.995 | 0.687 |

The original head-on test required at least 3 m between targets for an ID
vote. No scan in this walk meets that requirement. Here we compare the
ordered pair of track IDs assigned to A and B on scans 5–14 with the pair
on the final ten scans, 91–100. Each window needs the same ordered pair
on at least six scans with both walkers matched.

| Filter | Kept | Reversed | Changed ID set | Unresolved |
| --- | ---: | ---: | ---: | ---: |
| BP-EKF | 42 | 45 | 0 | 13 |
| BP-SKF 2 | 42 | 45 | 0 | 13 |
| BP-SKF 3 | 39 | 50 | 0 | 11 |
| BP-SKF 4 | 48 | 47 | 0 | 5 |

A reversal means the dominant early and late assignments were opposite.
The two walkers stay close relative to the observation noise, so even the
early match can be ambiguous. This metric can miss temporary changes and
cannot prove that a particular physical identity was tracked correctly
throughout. Different voting rules also preclude a direct comparison of
these counts with the earlier head-on test.

## Numerical safeguards

The [same checks](passing/README.md#numerical-safeguards) on the posterior
covariance and moment matrix apply to both experiments. A failed
higher-order hit is recomputed analytically at order 2 with the same BP
weight. No trial is discarded. Every higher-order trial had at least one
retry. The results describe guarded filters.

| Order | Retried hits / higher-order attempts | Share | Share of total conditional hit weight |
| --- | ---: | ---: | ---: |
| 3 | 3,316 / 40,812 | 8.13% | 4.27% |
| 4 | 10,395 / 40,915 | 25.41% | 13.30% |

## Data and reproduction

[Reproduction commands](../README.md#reproduce-the-comparison) use Python 3.11.17,
NumPy 2.4.6, SciPy 1.17.1 and Matplotlib 3.11.2 for the saved run.

- [Trials](trials.csv) contains 400 rows, one per seed and method. The speed
  column is A’s speed. B’s speed is `speed + speed_difference`.
- [Scan scores](scans.csv.gz) contains 40,400 rows with truth, matches and
  scores. Missing IDs use 0. Missing estimates and gaps use NaN.
- [Summary](summary.csv) contains the paired intervals and numerical checks.
  [Profile](profile.csv) gives per-scan means, matched-pair coverage and retries.
- [Comparison](comparison.png) and [walk geometry](walk.png) are generated
  by `python -m skf_bp.report`. [Replay still](replay.png) uses seed 100, scan 50.
