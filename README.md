# SKF-BP

Two people walk side by side, **1 metre apart**, at **1.30 and 1.32 m/s**.
Over 100 seconds the faster walker gains 2 metres. How accurately can
belief propagation with an extended Kalman filter (BP-EKF) or a Score
Kalman filter (BP-SKF) locate each walker?

[Frame-by-frame data](experiment/localization.csv) · [Methods](experiment/README.md) ·
[Replay](#replay-the-walk) · [Tracker](skf_bp/tracker.py)

## Localization error per frame

**The two filters localized the walkers about equally well.** Across 100
paired trials, the 2D root mean square error (RMSE) was **0.8711 m for BP-EKF**
and **0.8727 m for order-4 BP-SKF**. Both scores use the same 19,069
matched walker positions from frames 5–100.

![Position RMSE for BP-EKF and order-4 BP-SKF at each frame of the parallel walk, with the signed difference in millimetres below](experiment/localization-bp-skf4.png)

The top curves show the error at each frame, pooled across trials. The bottom
bars show **BP-SKF minus BP-EKF**. Blue bars above zero favor BP-EKF. Orange
bars below zero favor BP-SKF. The right panels expand the vertical scales
from frame 10 onward. Frame 0 is blank because neither tracker reported a match.

| RMSE on frames 5–100 | BP-EKF | BP-SKF order 4 |
| --- | ---: | ---: |
| Along the path | 0.6232 m | 0.6239 m |
| Across the path | 0.6087 m | 0.6102 m |
| **2D position** | **0.8711 m** | **0.8727 m** |

The difference was **+1.55 mm**. The paired 95% interval spans −1.18 to
+4.49 mm, so neither method has a clear localization advantage. Both curves
spike at frame 71. On seed 188, each tracker estimated walker B’s position
about 7.6 m from the truth. That trial remains in the comparison.

<details>
<summary>Same walk with the order-3 score filter</summary>

![Frame-by-frame BP-EKF and order-3 BP-SKF position errors on the same two-walker experiment](experiment/localization-bp-skf3.png)

On 19,070 shared walker positions, both RMSEs rounded to 0.8712 m. The
paired difference was −0.06 mm with a 95% interval of −1.73 to +1.58 mm.
Each comparison uses the matches shared by that pair of filters.

</details>

## Why does the overall tracking score differ?

Localization RMSE measures position error on matched walkers. GOSPA also
charges for missed walkers and extra tracks. During frames 5–100, order 4
had **108 misses and 122 false reports**, compared with **122 misses and
148 false reports** for BP-EKF. That helps explain its lower GOSPA despite
similar localization error.

| Tracker | Mean GOSPA (m) | Mean absolute gap error (m) | IDs kept | Reversed | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: |
| BP-EKF | 1.323 | 0.687 | 42 | 45 | 13 |
| BP-SKF order 2 | 1.323 | 0.687 | 42 | 45 | 13 |
| BP-SKF order 3 | 1.325 | 0.689 | 39 | 50 | 11 |
| BP-SKF order 4 | 1.298 | 0.687 | 48 | 47 | 5 |

The ID columns compare dominant assignments on frames 5–14 and 91–100.
A position match can be accurate even if the labels have reversed.
All four trackers overestimated how far apart the walkers were. The estimated
gap averaged about 1.99 m, while the true gap averaged 1.51 m on frames
with two matches.

![True and estimated distance between the two walkers](experiment/walk.png)

All methods use the same Gaussian association scoring rule. Invalid
higher-order hit updates were retried at order 2 in 8.1% of order-3
attempts and 25.4% of order-4 attempts. The comparisons describe these
guarded implementations. See the [paired analysis](experiment/README.md),
[localization summary](experiment/localization_summary.csv) and
[GOSPA and identity figure](experiment/comparison.png).

## Replay the walk

Use Python 3.10 or later and Git.

```bash
git clone https://github.com/BaiLiping/SKF-BP.git
cd SKF-BP
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,plot]"
python -m skf_bp.replay
```

Move the slider from scan 0 to 100. At scan 50 the faster walker is 1 m
ahead. The plot follows the true positions for display. Each tracker sees
only detections.

![BP-EKF and BP-SKF replay showing parallel paths at scan 50, seed 100](experiment/replay.png)

Change the walking speeds and spacing, or save a still on a headless machine.

```bash
python -m skf_bp.replay --speed 1.30 --speed-difference 0.03 --spacing 1.2 --order 3
python -m skf_bp.replay --seed 100 --scan 50 --output results/frame.png
```

## Reproduce the comparison

The first command runs all four trackers. The second audits the results,
computes paired bootstrap intervals and draws the comparison figures. Start with
`--trials 2` for a short run.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m skf_bp.experiment --scenario parallel --speed 1.30 --speed-difference 0.02 \
  --spacing 1.0 --scans 101 --seed 100 --trials 100 --workers 6 --output results/walk
python -m skf_bp.report results/walk --plot
```

To rebuild the figures from the published data, run

```bash
mkdir -p results/saved
cp experiment/trials.csv experiment/scans.csv.gz results/saved/
python -m skf_bp.report results/saved --plot
```

## Use the trackers

```python
from skf_bp import BPEKF, BPSKF
from skf_bp.scenario import parallel

baseline = BPEKF()
candidate = BPSKF(order=4)
for frame in parallel(seed=100):
    ekf_tracks = baseline.step(frame.detections)
    skf_tracks = candidate.step(frame.detections)
print(candidate.diagnostics)
```

Set `safeguard=False` to stop at the first failed update. Run
`python -m pytest -q`, `ruff check .` and `ruff format --check .` to check
the implementation. The [source notices](THIRD_PARTY_NOTICES.md) identify
the BP reference and related work.

The original filter is described by Kaito Iwasaki, Anthony Bloch, Taeyoung
Lee and Maani Ghaffari in [The Score Kalman Filter](https://arxiv.org/abs/2605.16644v2).
This repository tests an independent BP integration using
[Bayesian Filter](https://github.com/BaiLiping/Bayesian_Filter/tree/f67b5e467a68a1a4e53833695c144d09e9533cf3).
[Interactive tutorial](https://bailiping.com/score-kalman-filter/) · [MIT license](LICENSE)
