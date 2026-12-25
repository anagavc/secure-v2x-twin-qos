# e6r4, first run (v1): D5 standardiser bug

In this run the D5 score standardised each (target, horizon) median difference by 1.4826 MAD
with a floor of 1e-12. For PDR the twin and fallback medians are both 1 on most calibration
rows, so the MAD is 0 and any PDR difference gave a score of about 1e11 (see the D5 thresholds
in thresholds.json). D5 then detected only 4-6% of attack episodes and added false alarms
without new detections. The fix (scale falls back to the standard deviation when MAD = 0) was
made after seeing these results; it is a correction of a degenerate scale, not a tuned choice.
D1+D2, D2c and the soft gate do not use D5 and are unaffected. The corrected run is in ../e6r4.
