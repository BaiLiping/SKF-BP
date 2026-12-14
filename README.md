# SKF-BP

Does a Score Kalman filter (SKF) help belief propagation keep track of two
targets as they pass each other? We changed the continuous state update in
[BP-EKF](https://github.com/BaiLiping/BP_Filters/tree/9a58d9dec143a4dabb202907fe31ba9e06210f7e)
and ran the same shuffled detections through four trackers.

**The swap did not improve tracking in this experiment.** All four methods
had the same post-crossing identity outcome on every paired trial. The
higher-order variants took more CPU time and had slightly higher mean errors.
All four paired 95% intervals for the higher-order differences near the
crossing include zero.

[Methods and limitations](experiment/README.md) · [Tracker](skf_bp/tracker.py) ·
[Summary CSV](experiment/summary.csv) · [Score Kalman tutorial](https://bailiping.com/score-kalman-filter/) ·
[MIT license](LICENSE)

![Crossing GOSPA differences with paired confidence intervals and counts of identity outcomes at two speeds](experiment/comparison.png)

## What happened at the crossing?

Each target moves at the stated speed in the opposite direction at scan 50.
The table reports mean GOSPA in metres over scans 45–55. Lower is better.
Each row uses 100 simulated trials. Seeds 100–199 are shared across speeds.

| Speed per target | BP-EKF | BP-SKF order 2 | BP-SKF order 3 | BP-SKF order 4 | Persistent swaps, each method |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.0 m/s | 1.4313 | 1.4313 | 1.4324 | 1.4314 | 1 of 100 |
| 0.4 m/s | 1.4330 | 1.4330 | 1.4342 | 1.4342 | 8 swaps, 86 kept, 6 unresolved |

Order 2 is the control. Cartesian position measurements and the
constant-velocity model make each Gaussian update linear. The largest
single-scan GOSPA difference between BP-EKF and order 2 was
1.76 × 10⁻¹³ m over 20,200 paired scans.

**Orders 3 and 4 use a safeguard.** When a higher-order hit update fails a
numerical or moment-validity check, that hypothesis is recomputed at order 2.
This happened for 6.9% and 15.7% of the respective higher-order attempts across
both speeds. Every higher-order trial needed at least one such retry. The
results describe these guarded implementations. The association likelihood
remains Gaussian in all four methods.

## How can the positions look right after a swap?

The dashed lines show the true paths projected onto the x-axis. Follow the
blue track through scan 50. It starts with target A and ends following target
B. The set of estimated positions can still be close to the truth. GOSPA
measures that set error without penalizing a label swap, so the experiment
also checks the persistent IDs before and after the crossing.

![A persistent identity swap in both BP-EKF and order-4 BP-SKF on seed 111](experiment/encounter.png)

## Replay the pass

Use Python 3.10 or later and Git. The install pins the shared
[Bayesian Filter implementation](https://github.com/BaiLiping/Bayesian_Filter/tree/f67b5e467a68a1a4e53833695c144d09e9533cf3).

```bash
git clone https://github.com/BaiLiping/SKF-BP.git
cd SKF-BP
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,plot]"
python -m skf_bp.replay --seed 111 --speed 0.4 --order 4
```

Move the slider from scan 40 to 59 to follow the same example in 2D.
The axes follow the targets using truth only for visualization. The tracker
receives detections alone. On a headless machine add
`--scan 59 --output results/frame.png` to save a still.

## Reproduce the comparison

The first command generates new data. The second calculates the paired
differences, checks the scores and draws the figures. Start with `--trials 2`
for a short run.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m skf_bp.experiment --speed 1.0 0.4 --seed 100 --trials 100 --workers 6 --output results
python -m skf_bp.report results --plot
```

To regenerate the figures from the published results without rerunning the trackers,

```bash
mkdir -p results/saved
cp experiment/trials.csv experiment/scans.csv.gz results/saved/
python -m skf_bp.report results/saved --plot
```

## Use the trackers

```python
from skf_bp import BPEKF, BPSKF
from skf_bp.scenario import passing

baseline = BPEKF()
candidate = BPSKF(order=3)
for frame in passing(seed=111, speed=0.4):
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
This repository tests a separate BP integration on synthetic Cartesian tracks.
