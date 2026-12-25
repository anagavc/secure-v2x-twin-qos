"""Items 5 and 6 on the run behind the E1 tables (runs-v3/e1-rescored 20261029-231237_0).

5: the example vehicle of Fig. e1-example (fig_example.pick_car: the car with the most PDR < 1
   windows in the main test rows of the first run at h = 1): observed mean delay over the
   plotted test block, and over the three loss episodes; also the upper end of the plotted
   90% interval (M1, split CQR), since the figure shows both.
6: E1 test windows per target and horizon (main test rows of one model, no calibration).
"""

import sys

import numpy as np
from _common import HOME, write

sys.path.insert(0, str(HOME / "paper1-jtit-wt/scripts/figures"))
from fig_example import pick_car  # noqa: E402

from qostwin.eval.figures import central_band, load_run  # noqa: E402

RUN = HOME / "runs-v3/e1-rescored/e1/20261029-231237_0"
_, p = load_run(str(RUN))
run_id, car = pick_car(p, 1)
d = p[
    (p.target == "delay_ms")
    & (p.model == "M1")
    & (p.calibration == "split_cqr")
    & (p.subset == "main")
    & (p.h == 1)
    & (p.run_id == run_id)
    & (p.car_id == car)
]
d = d.drop_duplicates("t").sort_values("t")
d = d.assign(t=d.t + 1)  # target time t + h, as plotted (h = 1)
lo90, hi90 = central_band(d, 0.9)
pdr = p[
    (p.target == "pdr")
    & (p.model == "M1-2P")
    & (p.calibration == "parts")
    & (p.subset == "main")
    & (p.h == 1)
    & (p.run_id == run_id)
    & (p.car_id == car)
]
loss_t = sorted((pdr.drop_duplicates("t").query("y < 1").t + 1).astype(int).tolist())
episodes = [(524, 534), (554, 562), (587, 600)]  # as stated in 05-results.tex
ep = {f"{a}-{b}": float(d[(d.t >= a) & (d.t <= b)].y.max()) for a, b in episodes}

m = p[(p.subset == "main") & (p.calibration == "none") & (p.model == "M1")]
counts = m.groupby(["target", "h"]).size()
write(
    "a5_a6_e1_example_and_windows.json",
    {
        "run": str(RUN),
        "item5_example_vehicle": {
            "run_id": run_id,
            "car": str(car),
            "target_time_range": [float(d.t.min()), float(d.t.max())],
            "loss_windows_target_time": loss_t,
            "observed_delay_ms_max_in_block": float(d.y.max()),
            "observed_delay_ms_max_per_stated_episode": ep,
            "observed_delay_ms_median_outside_episodes": float(
                d[~d.t.isin([t for a, b in episodes for t in range(a, b + 1)])].y.median()
            ),
            "upper_90pct_bound_ms_max_in_block": float(np.max(hi90)),
        },
        "item6_test_windows": {
            "per_target_min_max": {
                t: [int(c.min()), int(c.max())] for t, c in counts.groupby(level=0)
            },
            "per_target_h": {f"{t}/h{h}": int(n) for (t, h), n in counts.items()},
        },
    },
)
