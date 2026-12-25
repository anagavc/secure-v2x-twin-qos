# E3 table e3_coverage

E3 reads the same two E2 runs as e2_twin_gain; their files are in results-jtit/e2-v3/ (sigma 0) and results-jtit/03-e2-sigma1/ (sigma 1 m).
`python scripts/figures/fig_e3_calibration.py --run 0=<sigma0 run> --run 1=<sigma1 run> --tables <dir>` regenerates e3_coverage.tex byte for byte (checked 14 Dec 2026).
With the superseded sigma 1 run runs-v3/sigma1/e2/20261029-172843_0-rescored the sigma 1 columns differ.
