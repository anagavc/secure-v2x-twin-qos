# E5 runs behind tables e5_crps, e5_twin_gain (sigma 0) and e5_twin_gain_sigma1

- sigma_p = 0: `runs-v3/sigma0/e5/20261029-182647_0-rescored` -> sigma0/ (e5_crps, e5_twin_gain)
- sigma_p = 1 m: `runs-jtit/04-e5-sigma1/e5/20261130-204819_0` -> results-jtit/04-e5-sigma1/ and sigma1/config.yaml here (e5_twin_gain_sigma1 is e5_twin_gain.tex of this run)

`python scripts/figures/fig_e5_shift.py --run <run> --tables <dir>` regenerates them byte for byte (checked 14 Dec 2026).
