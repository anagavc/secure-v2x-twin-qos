"""Item 2: share of PDR < 1 windows that are delay bursts rather than losses.

Windows are the per-second FlowMonitor rows of the ten 10-car runs with DeltaTxPackets > 0, the
same windows as the setup statistics (5.5% with raw PDR > 1, handover PDR 0.60 vs 0.81). Raw PDR
= DeltaRxPackets / DeltaTxPackets; a window has PDR < 1 when rx < tx in it. 'next' is the
row of the same (run, flow) logged one second later; windows whose next second has no row
(the logger skips some seconds) have no next window and are left out.

Definitions (all among windows with PDR < 1 that have a next window):
- A (coordinator's): rx(t+1) > tx(t+1), i.e. some packets arrived late into the next window;
- B: the next window's excess covers the whole deficit, rx(t+1) - tx(t+1) >= tx(t) - rx(t);
- C (packet-weighted): share of the missing packets of PDR < 1 windows that the next window's
  excess makes up, sum(min(max(excess, 0), deficit)) / sum(deficit).
"""

from _common import load_world, world_flowmonitor_csvs, write

d = load_world()
d = d.sort_values(["run", "FlowId", "Time"]).reset_index(drop=True)
nxt = d[["run", "FlowId", "Time", "DeltaTxPackets", "DeltaRxPackets"]].rename(
    columns={"DeltaTxPackets": "next_tx", "DeltaRxPackets": "next_rx"}
)
nxt["Time"] = nxt["Time"] - 1  # the row logged one second later
d = d.merge(nxt, on=["run", "FlowId", "Time"], how="left")
d = d[d["DeltaTxPackets"] > 0]  # the windows of the setup statistics
raw = d["DeltaRxPackets"] / d["DeltaTxPackets"]
below = raw < 1
low = d[below & d["next_tx"].notna()]
deficit = low["DeltaTxPackets"] - low["DeltaRxPackets"]
excess = low["next_rx"] - low["next_tx"]
a = excess > 0
b = excess >= deficit
made_up = excess.clip(lower=0).combine(deficit, min)
write(
    "a2_delay_bursts.json",
    {
        "item": "Delay-burst share among PDR < 1 windows, 10-car runs, seeds 1-10, all windows",
        "inputs": world_flowmonitor_csvs(),
        "n_windows": int(len(d)),
        "share_raw_pdr_above_1": float((raw > 1).mean()),
        "n_pdr_below_1": int(below.sum()),
        "n_pdr_below_1_with_next": int(len(low)),
        "A_next_rx_exceeds_next_tx": {
            "definition": "rx(t+1) > tx(t+1)",
            "share": float(a.mean()),
            "n": int(a.sum()),
        },
        "B_next_excess_covers_deficit": {
            "definition": "rx(t+1) - tx(t+1) >= tx(t) - rx(t)",
            "share": float(b.mean()),
            "n": int(b.sum()),
        },
        "C_packet_weighted": {
            "definition": "sum(min(max(rx(t+1)-tx(t+1), 0), tx(t)-rx(t))) / sum(tx(t)-rx(t))",
            "share": float(made_up.sum() / deficit.sum()),
            "missing_packets": int(deficit.sum()),
            "made_up": int(made_up.sum()),
        },
        "paper_states": "about 8% (04-setup.tex)",
    },
)
