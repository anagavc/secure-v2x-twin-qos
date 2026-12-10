# Test fixtures

Small, made-up files in the layout of real simulator output. They exist only so the loaders and
converters can be tested without running ns-3 or Sionna; no number in them is a result.

- `twin_log_synthetic.csv`: a twin log (``qostwin.sim.twin_log.TWIN_LOG_COLUMNS``) for one run,
  cars car4 and car5, decision seconds 10 and 11, horizons 1 and 2, two sampled positions per
  forecast and two base stations. Gains follow a simple made-up formula; car5 at t = 11, h = 2
  has no ray path to base station 2 (gain -300 dB).
