.PHONY: install test lint format paper figures figures-e2 figures-e3 figures-e5

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

format:
	ruff format src tests scripts
	ruff check --fix src tests scripts

paper:
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex

# Every E1 figure and table from one saved run: make figures RUN=runs/e1/<timestamp>_<seed>
FIG_OUT ?= paper/figures
TAB_OUT ?= paper/tables
figures:
	@test -n "$(RUN)" || (echo "usage: make figures RUN=<E1 run directory>" && exit 1)
	python scripts/figures/fig_crps_vs_horizon.py --run $(RUN) --out $(FIG_OUT)
	python scripts/figures/fig_twin_gain.py --run $(RUN) --out $(FIG_OUT) --tables $(TAB_OUT)
	python scripts/figures/fig_coverage.py --run $(RUN) --out $(FIG_OUT)
	python scripts/figures/fig_pit.py --run $(RUN) --out $(FIG_OUT)
	python scripts/figures/fig_p1_reliability.py --run $(RUN) --out $(FIG_OUT)
	python scripts/figures/fig_example.py --run $(RUN) --out $(FIG_OUT)
	python scripts/figures/tab_e1.py --run $(RUN) --out $(TAB_OUT)

# E2 figure from one run per trajectory-noise level:
#   make figures-e2 RUN0=runs/e2/<sigma0 run> RUN1=runs/e2/<sigma1 run>
figures-e2:
	@test -n "$(RUN0)" -a -n "$(RUN1)" || (echo "usage: make figures-e2 RUN0=<run> RUN1=<run>" && exit 1)
	python scripts/figures/fig_e2_twin_vs_oracle.py --run 0=$(RUN0) --run 1=$(RUN1) \
		--out $(FIG_OUT) --tables $(TAB_OUT)

# E3 figure and tables from the same two E2 runs:
#   make figures-e3 RUN0=runs/e2/<sigma0 run> RUN1=runs/e2/<sigma1 run>
figures-e3:
	@test -n "$(RUN0)" -a -n "$(RUN1)" || (echo "usage: make figures-e3 RUN0=<run> RUN1=<run>" && exit 1)
	python scripts/figures/fig_e3_calibration.py --run 0=$(RUN0) --run 1=$(RUN1) \
		--out $(FIG_OUT) --tables $(TAB_OUT)

# E5 figure and tables from one E5 run: make figures-e5 RUN=runs/e5/<timestamp>_<seed>
figures-e5:
	@test -n "$(RUN)" || (echo "usage: make figures-e5 RUN=<E5 run directory>" && exit 1)
	python scripts/figures/fig_e5_shift.py --run $(RUN) --out $(FIG_OUT) --tables $(TAB_OUT)
