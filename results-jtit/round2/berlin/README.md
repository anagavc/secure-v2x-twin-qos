# Berlin V2X real-data check (round 2, comment 1)

Run in the cloud on 2026-12-05 with `scripts/realdata/berlin_check.py` (m7-security af90376) on
`cellular_dataframe.parquet` from IEEE DataPort (owner's download). The parquet is not committed.

- delay_ms: ping RTT, 21 streams (device/measurement/operator), 76,961 stream-seconds.
- datarate_mbps: iperf downlink, 17 streams, 64,626 stream-seconds.
- Learner: B2 (gradient-boosted quantiles, measurement-only, no twin). Per-stream time split 60/20/20.
- `calibration.json`: CRPS and coverage per h, calibration, subset. Subsets: all; has_last, the
  rows persistence can forecast, which is the fair comparison with persistence; weak/normal by the
  last RSRP (weak = below the 20th percentile of the calibration rows, or missing).
- `summary.json`: D1 on real GPS (false-alarm sweep; S1/S2 injected into the test block), and D3 plus
  the ACI guard with 1 in 4 streams sending pessimistic lies.

Learner target (2026-12-05, second run): `fit_learner(mode="auto")` fits B2 on the raw value and on
the change from the last value (log(1 + y) - log(1 + last)), and keeps the one with the lower CRPS on
the last 20% of each training stream (training data only; the test block is not used). The first
run (905d663) used the raw value only. For ping delay that version lost to persistence at every
short horizon, because the test block has 30 s timeouts above anything seen in training. Anchored to
the last value, the learner now beats persistence from h = 2 s on, and is 12% behind at h = 1 s.
