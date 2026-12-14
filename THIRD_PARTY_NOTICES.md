# Source acknowledgments

The baseline and the shared point-target BP recursion in `skf_bp/_bp/` are
from [BaiLiping/BP_Filters at 9a58d9d](https://github.com/BaiLiping/BP_Filters/tree/9a58d9dec143a4dabb202907fe31ba9e06210f7e/bp_filters)
under the [MIT license](LICENSE), copyright 2022–2026 Liping Bai. The six
files `model.py`, `filters/point.py`, `filters/bp_ekf.py`, `filters/bp_pf.py`,
`util/association.py` and `util/kinematics.py` are unchanged. Package initializers in the snapshot
are empty. The two-target simulator adapts the midpoint construction in
[simulation/scenarios.py](https://github.com/BaiLiping/BP_Filters/blob/9a58d9dec143a4dabb202907fe31ba9e06210f7e/simulation/scenarios.py).

The [BP-PF backend](skf_bp/_bp/filters/bp_pf.py) builds on the Python
[TrackerBP.py](https://github.com/BaiLiping/BPTargetHandover/blob/d78dbc7835b4c59a64b4db4fa0ccf1dfc22fd4fd/TrackerBP.py)
by Liping Bai (copyright 2025, MIT) and Florian Meyer's
[MTT-PIEEE-18](https://github.com/meyer-ucsd/MTT-PIEEE-18).

The original BP-EKF adapts [TrackerBP_centralized_EKF.py](https://github.com/BaiLiping/BPTargetHandover/blob/d78dbc7835b4c59a64b4db4fa0ccf1dfc22fd4fd/TrackerBP_centralized_EKF.py)
from BPTargetHandover, copyright 2025 Liping Bai, MIT. The association
equations follow [Meyer et al.](https://doi.org/10.1109/JPROC.2018.2789427)
and the [MTT-PIEEE-18 implementation](https://github.com/meyer-ucsd/MTT-PIEEE-18).
The [BP Filters notices](https://github.com/BaiLiping/BP_Filters/blob/9a58d9dec143a4dabb202907fe31ba9e06210f7e/THIRD_PARTY_NOTICES.md)
describe the code history.

[Bayesian Filter at f67b5e4](https://github.com/BaiLiping/Bayesian_Filter/tree/f67b5e467a68a1a4e53833695c144d09e9533cf3)
supplies the score and Gaussian updates, motion, association solver and
GOSPA implementation. Its [notices](https://github.com/BaiLiping/Bayesian_Filter/blob/f67b5e467a68a1a4e53833695c144d09e9533cf3/THIRD_PARTY_NOTICES.md)
cover the MIT-licensed score filter companion and other upstream work.

The score-matching and Stein equations follow Kaito Iwasaki, Anthony Bloch,
Taeyoung Lee and Maani Ghaffari, [The Score Kalman Filter](https://arxiv.org/abs/2605.16644v2).
The BP integration and two-target results are independent experiments.

## Scenario lineage


The planar scenarios, GOSPA implementation, tests, packaging and plotting
workflow adapt [RFS Filters](https://github.com/BaiLiping/RFS_Filters/tree/917907794d6a62484ca12aa8d18f3ce591d93402)
(Copyright © 2022–2026 Liping Bai, MIT). The 3D trajectories and scoring
also follow the [spatial RFS scenarios](https://github.com/BaiLiping/RFS_Filters/tree/d3385123b78e9f7b09f10db572a28b0ef04fa35b).
The [project license](LICENSE) contains the MIT terms.

### MATLAB tracking reference

The original RFS Filters project credited Ángel F. García-Fernández's
[MTT](https://github.com/Agarciafernandez/MTT) for its MATLAB-to-Python
translation. We retain the [upstream notice](https://github.com/Agarciafernandez/MTT/blob/master/license.txt)
here to acknowledge that lineage.

```text
Copyright (c) 2019, Angel F. Garcia-Fernandez
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in
      the documentation and/or other materials provided with the distribution

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```
