# E2 runs behind table e2_twin_gain (and e3_coverage)

- sigma_p = 0: `runs-v3/sigma0/e2/20261029-163940_0-rescored` -> sigma0/
- sigma_p = 1 m: `runs-jtit/03-e2-sigma1/e2/20261130-191432_0` -> results-jtit/03-e2-sigma1/ (metrics, log, table) and sigma1/config.yaml here

`python scripts/figures/fig_e2_twin_vs_oracle.py --run 0=<sigma0 run> --run 1=<sigma1 run> --tables <dir>` regenerates e2_twin_gain.tex byte for byte (checked 14 Dec 2026).
