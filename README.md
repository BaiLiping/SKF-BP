# SKF-BP

Two people walk side by side, **1 m apart**, at **1.30 and 1.32 m/s**.
Over 100 seconds the faster walker gains 2 m. We track the same two
people with belief propagation (BP) using an extended Kalman filter
(BP-EKF), a Score Kalman filter (BP-SKF) and a particle filter (BP-PF).

[Frame-by-frame data](experiment/localization_common.csv) · [Methods](experiment/README.md) ·
[Replay](#replay-the-walk) · [Results CSV](experiment/summary.csv)

## Localization error per frame

**The three trackers localized the walkers about equally well.** With
1,024 particles per track, BP-PF used about one twentieth of the CPU time
of order-4 BP-SKF. BP-EKF was the fastest.

![Position RMSE for BP-EKF, order-4 BP-SKF and BP-PF by frame. The lower bars show the particle filter’s error minus the score filter’s error.](experiment/localization-common.png)

Each point pools matched positions at one frame across 100 paired trials.
The bars below show **BP-PF minus order-4 BP-SKF**. Orange favors BP-SKF.
Purple favors BP-PF. The axes change scale at frame 10. Frame 0 is blank
because no tracker reported a match.

| Tracker | Along path RMSE (m) | Across path RMSE (m) | 2D RMSE (m) | Mean GOSPA (m) | CPU ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| BP-EKF | 0.6231 | 0.6086 | **0.8710** | 1.3229 | **1.91** |
| BP-SKF order 4 | 0.6238 | 0.6102 | 0.8726 | **1.2979** | 96.82 |
| BP-PF (1,024) | 0.6270 | 0.6131 | 0.8769 | 1.3051 | 4.66 |

All position errors use the same **19,048 walker positions** matched by
every method on frames 5–100, including the two lower-order controls.
BP-PF’s 2D root mean square error (RMSE) was 4.32 mm higher than order-4
BP-SKF’s. The paired 95% interval was −2.14 to +10.36 mm. These trials
show no clear localization advantage for either filter.

**Why the spike at frame 71?** On seed 188, BP-EKF and order-4 BP-SKF
put walker B about 7.6 m from the truth. BP-PF localized B within 0.33 m
but missed A. Only B contributes to the common localization score on that
trial and frame. The missed walker still incurs a GOSPA penalty.

<details>
<summary>Lower-order controls and pairwise localization plots</summary>

On the same common positions, order 2 matched BP-EKF to numerical precision.
Order 3 also had 0.8710 m RMSE to four decimals.
[All five configurations and intervals](experiment/localization_common_summary.csv)

These two-filter plots use the matches shared by the indicated pair, so
their RMSEs can differ slightly from the common comparison above.

![BP-EKF and order-4 BP-SKF on their pairwise matches](experiment/localization-bp-skf4.png)
![BP-EKF and order-3 BP-SKF on their pairwise matches](experiment/localization-bp-skf3.png)

[Pairwise data](experiment/localization.csv) · [Pairwise intervals](experiment/localization_summary.csv)

</details>

## Misses, false tracks and identity

GOSPA accounts for localization error, missed walkers and extra tracks.
Lower is better. BP-PF missed the fewest walkers. Order-4 BP-SKF produced
the fewest false reports. Their mean GOSPA differed by 7.24 mm, with a
paired 95% interval from −11.34 to +28.23 mm for BP-PF minus BP-SKF.

| Tracker | Misses | False reports | IDs kept | Reversed | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: |
| BP-EKF | 122 | 148 | 42 | 45 | 13 |
| BP-SKF order 4 | 108 | 122 | 48 | 47 | 5 |
| BP-PF (1,024) | **95** | 132 | 47 | 46 | 7 |

Misses and false reports are totals over 9,600 frames after startup.
The ID columns count trials by comparing dominant assignments on frames
5–14 and 91–100. A position match can be accurate even when labels reverse.
All methods overestimated the distance between walkers. Their estimates
averaged about 2 m against a true average of 1.51 m on frames with two matches.

![True and estimated distance between the two walkers](experiment/walk.png)

**What differs between trackers?** [BP-PF](skf_bp/_bp/filters/bp_pf.py)
averages detection likelihoods over predicted particles. BP-EKF and
[BP-SKF](skf_bp/tracker.py) score associations with a Gaussian approximation.
The BP message solver and track management are shared. Order 4 retried
25.4% of its higher-order hit updates at order 2 after a numerical or
moment-validity check failed. The results describe these implementations
and this particle count.

[Paired analysis](experiment/README.md) · [GOSPA and identity figure](experiment/comparison.png)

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

![BP-EKF, BP-SKF and BP-PF replay showing parallel paths at scan 50, seed 100](experiment/replay.png)

Change the particle count, or save a still on a headless machine.

```bash
python -m skf_bp.replay --order 4 --particles 2048
python -m skf_bp.replay --seed 100 --scan 50 --output results/frame.png
```

## Reproduce the comparison

The first command runs all five tracker configurations. The second audits the results,
computes paired bootstrap intervals and draws the comparison figures. Start with
`--trials 2` for a short run.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m skf_bp.experiment --scenario parallel --speed 1.30 --speed-difference 0.02 \
  --spacing 1.0 --particles 1024 --scans 101 --seed 100 --trials 100 --workers 6 --output results/walk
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
from skf_bp import BPEKF, BPPF, BPSKF
from skf_bp.scenario import parallel

baseline = BPEKF()
candidate = BPSKF(order=4)
particle = BPPF(seed=100, num_particles=1024)
for frame in parallel(seed=100):
    ekf_tracks = baseline.step(frame.detections)
    skf_tracks = candidate.step(frame.detections)
    pf_tracks = particle.step(frame.detections)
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
