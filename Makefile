# Two commands from a clean clone:  make setup  &&  make bench
#
# Paths assume a POSIX layout (.venv/bin). On Windows use .venv\Scripts and run
# the three setup steps by hand; everything else is platform-independent.

PYTHON  ?= python3
VENV    := .venv
VENV_ABS := $(abspath $(VENV))
VENV_PY := $(VENV)/bin/python
MATURIN := $(VENV_ABS)/bin/maturin

.PHONY: all setup bench calibrate test lint clean

all: bench

## setup: create the venv, install requirements, build the Rust extension
setup:
	@command -v cargo >/dev/null 2>&1 || { \
		echo "error: cargo not found. Install the Rust toolchain first:"; \
		echo "  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y"; \
		echo "  source \"$$HOME/.cargo/env\""; \
		exit 1; }
	$(PYTHON) -m venv $(VENV)
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -r requirements.txt
	cd native_impl && VIRTUAL_ENV=$(VENV_ABS) $(MATURIN) develop --release
	@echo
	@echo "setup complete. Next:  make bench"

## bench: calibrate N for this machine if needed, then run the benchmark
bench: config.json
	$(VENV_PY) benchmark.py

config.json:
	$(VENV_PY) calibrate.py

## calibrate: force re-calibration (e.g. on new hardware)
calibrate:
	$(VENV_PY) calibrate.py

## test: correctness only, no timing -- fast
test:
	cd native_impl && cargo test --release
	$(VENV_PY) -c "import python_impl, native_primes; \
		assert python_impl.count_primes(1000000) == 78498; \
		assert native_primes.count_primes(1000000) == 78498; \
		print('pi(10^6) == 78498 on both implementations: OK')"

## lint: clippy on the crate
lint:
	cd native_impl && cargo clippy --release --all-targets -- -D warnings

clean:
	rm -rf $(VENV) native_impl/target __pycache__ config.json
	rm -f results/results.json results/results.md
