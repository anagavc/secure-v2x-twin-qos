# Integrity-audit numbers (14 Dec 2026)

Each file was computed only from stored outputs on the owner's Mac by the script of the same
name in `scripts/audit/` (run from that folder with the project venv). No world or twin was
rerun, and no existing result file was changed.

| file | item |
|---|---|
| a1_packet_sizes.json | UDP payload size per vehicle flow, 10-car runs, seeds 1-10 |
| a2_delay_bursts.json | share of PDR < 1 windows that are delay bursts, three definitions |
| a3_antenna_mismatch.json | sector-pattern twin vs matched twin: gain differences, strongest-BS changes, status of the 0.01 dB rerun check |
| a4_e1_group_check.json | E1 M1 vs B2 per run group (seeds 1-5 vs 6-10) on the run behind the tables, with block-bootstrap significance |
| a5_a6_e1_example_and_windows.json | example vehicle's delays (Fig. e1-example) and E1 test windows per target and horizon |
| a7_scalability_tables.json | why rev_scalability and r2_fast differ for per-horizon low-B tracing |
| a8_setup_facts.json | setup facts a-k: no-path share, vehicle-seconds and samples, PDR = 1 shares, handover PDR, 60 s validation, run times, E5 new-site check, D1 NIS, CRPS weighting, ray-tracing time per forecast, scenario settings |

The small files of the E1-E5 runs behind the paper's tables are in results-jtit/e1-v3, e2-v3, e3-v3 (pointer), e4-v3 and e5-v3.
| a9_remaining.json | twin vs oracle agreement, E4 path shares and errors, latency grid and CQR shift, old vs corrected 1 m runs, tails and 50 ms deadline, fast2 tracks |
| a10_antenna_rerun.json | rerun of the antenna sanity check, first 15 s of seed 1 (twin retraced, isotropic and TR 38.901) |
