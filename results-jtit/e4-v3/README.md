# E4 runs behind table e4_fidelity (seeds 1, 4, 7, sigma_p = 0)

reference/, low-A/, low-B/ from `runs-v3/e4/<level>/e2/*-rescored`. The RT (ms) column is passed to the script by hand
(`--rt-ms reference=34.5 --rt-ms low-A=24.0 --rt-ms low-B=16.4`); these are the medians per forecast (rt_time_ms summed over the
3 eNBs) of runs-scenario-a/twin-e4/{ref-timing,low-A,low-B}/seed{1,4,7}/twinlog.parquet.
`python scripts/figures/fig_e4_fidelity.py --run reference=<..> --run low-A=<..> --run low-B=<..> --rt-ms ... --tables <dir>` regenerates e4_fidelity.tex byte for byte (checked 14 Dec 2026).
