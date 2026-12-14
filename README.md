# SKF-BP

Two people start side by side, **1 m apart**, and walk in the same direction.
Walker A moves at **1.30 m/s** and B at **1.32 m/s**. After 100 seconds
B is 2 m ahead and still 1 m to the side. Can a Score Kalman filter (SKF)
inside belief propagation keep their tracks distinct?

[Replay](#replay-the-walk) · [Methods and limitations](experiment/README.md) ·
[Summary CSV](experiment/summary.csv) · [Tracker](skf_bp/tracker.py) ·
[Earlier head-on pass](experiment/passing/README.md)

![Walk geometry and true versus estimated distance over 100 seconds](experiment/walk.png)

## What happened?

In 100 paired trials, each filter received the same shuffled Cartesian detections
for each seed, with missed observations and clutter. After five startup scans,
**all four methods overestimated the distance between walkers**. On scans
with both walkers matched, the estimated gap averaged about 1.99 m, while
the true gap averaged 1.51 m.

| Tracker | Mean GOSPA (m) | Mean absolute gap error (m) | IDs kept | Reversed | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: |
| BP-EKF | 1.323 | 0.687 | 42 | 45 | 13 |
| BP-SKF order 2 | 1.323 | 0.687 | 42 | 45 | 13 |
| BP-SKF order 3 | 1.325 | 0.689 | 39 | 50 | 11 |
| BP-SKF order 4 | 1.298 | 0.687 | 48 | 47 | 5 |

Lower GOSPA is better. It accounts for position errors, missed targets and
false tracks. The ID columns compare dominant assignments on scans 5–14
and 91–100. They count outcomes per trial. Temporary ID changes between the
windows can go undetected.

The order-4 mean was 2.5 cm lower than BP-EKF. Its paired 95% interval
for the difference ran from −6.4 to +0.2 cm, so an advantage is uncertain.
The higher-order trackers retried invalid hit updates at order 2 in 8.1% of
order-3 attempts and 25.4% of order-4 attempts. All variants retain the
Gaussian BP association likelihood. See the [paired analysis](experiment/README.md)
for how these choices affect interpretation.

![Paired GOSPA differences and identity outcomes for the parallel walk](experiment/comparison.png)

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
computes paired bootstrap intervals and draws both figures. Start with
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

The original [head-on experiment](experiment/passing/README.md) is available
with `--scenario passing` in both the replay and experiment commands.

## Use the trackers

```python
from skf_bp import BPEKF, BPSKF
from skf_bp.scenario import parallel

baseline = BPEKF()
candidate = BPSKF(order=3)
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
