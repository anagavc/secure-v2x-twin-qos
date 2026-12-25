"""Item 1: UDP payload size per vehicle flow over the 10-car runs, seeds 1-10.

The pilot (ns3-rt-mobility pilot-sionna-example.cc) draws one payload size per vehicle,
uePktSize[i] = pktsize * N(m_g, s_g) with pktsize = 0.6 * 1500 B at hour 08 and (m_g, s_g)
depending on the vehicle's mobility group, and logs it in the PacketSize column of every row of
that flow. One value per (run, FlowId) is therefore the vehicle's payload size.
"""

import numpy as np
from _common import load_world, world_flowmonitor_csvs, write

d = load_world()
per_flow = d.groupby(["run", "FlowId"])["PacketSize"].agg(["min", "max"])
assert (per_flow["min"] == per_flow["max"]).all(), "PacketSize varies within a flow"
size = per_flow["min"].to_numpy()
rate = size * 8 * 100 / 1e6  # 100 packets per second
write(
    "a1_packet_sizes.json",
    {
        "item": "Packet sizes per vehicle flow, 10-car runs, seeds 1-10",
        "derivation": "one PacketSize value per (run, FlowId) from the FlowMonitor CSVs; it is the "
        "UDP payload set per vehicle by the pilot (uePktSize), constant within a flow",
        "inputs": world_flowmonitor_csvs(),
        "n_flows": int(len(size)),
        "bytes": {
            "min": int(size.min()),
            "p5": float(np.percentile(size, 5)),
            "p95": float(np.percentile(size, 95)),
            "max": int(size.max()),
            "median": float(np.median(size)),
        },
        "n_below_220": int((size < 220).sum()),
        "n_above_770": int((size > 770).sum()),
        "offered_load_mbps": {
            "min": float(rate.min()),
            "p5": float(np.percentile(rate, 5)),
            "p95": float(np.percentile(rate, 95)),
            "max": float(rate.max()),
        },
        "per_flow": {f"{r}/flow{fid}": int(v) for (r, fid), v in per_flow["min"].items()},
    },
)
