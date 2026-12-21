PYTHON ?= python
TECTONIC ?= tectonic
PAPER = research/walking-time
LAB = data/track_lab
export OPENBLAS_NUM_THREADS = 1

.PHONY: check assets paper example refit
check: assets
	sha256sum --check SHA256SUMS
	$(PYTHON) -m pytest -q $(LAB)
	$(PYTHON) $(LAB)/example.py
assets:
	$(PYTHON) -I $(PAPER)/scripts/build_all.py
paper: assets
	mkdir -p $(PAPER)/build
	cd $(PAPER) && $(TECTONIC) -X compile paper.tex --outdir build --keep-logs
example:
	$(PYTHON) $(LAB)/example.py
refit:
	$(PYTHON) $(LAB)/refit.py
