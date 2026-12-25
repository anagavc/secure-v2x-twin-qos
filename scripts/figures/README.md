# Paper figures and tables

One script per figure or table. Each reads one saved E1 run directory (the `metrics.json`
and `predictions.parquet` written by `python -m qostwin.run`) and writes a PDF or `.tex` file.
No figure is made by hand. The numbers they draw are computed in `qostwin.eval.figures`
(unit tested in `tests/test_figures.py`).

```
make figures RUN=<work>/runs/e1/<run dir>     # writes paper/figures and paper/tables
```

| script | output | shows |
|---|---|---|
| fig_crps_vs_horizon.py | figures/e1_crps_vs_horizon.pdf | CRPS per horizon, every model, 95% CI |
| fig_twin_gain.py | figures/e1_twin_gain.pdf, tables/e1_twin_gain.csv | paired CRPS change from the twin features |
| fig_coverage.py | figures/e1_coverage.pdf | 90% coverage per horizon, before and after calibration |
| fig_pit.py | figures/e1_pit.pdf | PIT histograms |
| fig_p1_reliability.py | figures/e1_p1_reliability.pdf | reliability of P(PDR = 1), two-part models |
| fig_example.py | figures/e1_example.pdf | forecast bands against the outcome for one car |
| tab_e1.py | tables/e1_main.tex, e1_two_part.tex, e1_no_path.tex | the E1 tables |
