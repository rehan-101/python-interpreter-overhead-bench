# Pure Python vs. a native extension: the cost of interpreter overhead

This repository measures one thing: how much time CPython spends interpreting a
tight scalar loop, compared to the same loop compiled to machine code. Both
sides count the primes below N by trial division, using the identical algorithm
— same branches, same early exits, same odd-divisor stride — one written in
pure Python, one transliterated line-for-line into Rust and exposed through
PyO3. Both run single-threaded. What is *not* measured: parallelism (no rayon,
no threads, no SIMD intrinsics), algorithmic improvement (neither side uses a
sieve), I/O, allocation, or library overhead. The only variable is whether the
loop is interpreted or compiled.

## Results

Measured on a **Dell Latitude E5440 — Intel Core i3-4010U @ 1.70 GHz** (Haswell
ULV, 2 physical / 4 logical cores), Ubuntu 24.04.3, CPython 3.12.3, rustc 1.95.0.

| Implementation | Median | Min | Max | Runs |
|---|---|---|---|---|
| Pure Python (stdlib only) | **46.274 s** | 45.239 s | 51.773 s | 3 |
| Native extension (Rust + PyO3, release) | **1.874 s** | 1.783 s | 2.190 s | 7 |

**Speedup (median ÷ median): 24.7×**, at N = 3,516,000 (π(N) = 251,207,
identical from both implementations).

Full raw data, including every repetition and the machine metadata, is in
[`results/results.json`](results/results.json); a summary table is in
[`results/results.md`](results/results.md).

One caveat on the numbers above, stated plainly: this machine had a browser and
an editor running during the measurement (1-minute load average ≈ 5.0 at the
start of the first run). The harness detected the resulting run-to-run spread
(1.14× on the Python side, 1.23× on the native side) and printed a noise
warning. Because runs are interleaved, that interference does not
systematically favour either implementation — an independent interleaved run on
the same machine at a different N produced 24.8×, so the figure is stable to
about ±0.5× — but a quiet machine would produce a tighter measurement. Re-run
`make bench` with other applications closed if you want the cleaner number.

## Prerequisites

- **Python 3.9+** with `venv` (Ubuntu/Debian: `sudo apt install python3-venv`).
- **A C linker** — `cc`, already present on any normal Linux/macOS toolchain.
- **Rust 1.83 or newer.** PyO3 0.29 requires it. If `cargo` is missing, install
  the toolchain with:

  ```sh
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  source "$HOME/.cargo/env"
  ```

  Note for Debian/Ubuntu users: the distro package `rustc` in
  Ubuntu 24.04 is **1.75**, which is too old, and `/usr/bin/cargo` will shadow a
  rustup install if `/usr/bin` comes first in `PATH`. Check with `cargo
  --version` and put `~/.cargo/bin` ahead of `/usr/bin` if needed. `make setup`
  fails with a clear message rather than a mysterious compile error if the
  toolchain is missing entirely.

`maturin` is *not* a prerequisite — it is installed into the project venv by
`make setup`.

## Setup and build

Two commands from a clean clone:

```sh
make setup    # create .venv, install maturin, build the Rust extension (release)
make bench    # calibrate N for this machine if needed, then run the benchmark
```

`make setup` runs `maturin develop --release`, which builds the crate and
installs it into the venv as an editable extension module. Other targets:

| Target | What it does |
|---|---|
| `make test` | Correctness only, no timing: `cargo test` plus a π(10⁶) check on both implementations |
| `make lint` | `cargo clippy --release --all-targets -- -D warnings` |
| `make calibrate` | Force re-calibration (use when moving to different hardware) |
| `make clean` | Remove the venv, the Rust target directory, `config.json` and generated results |

## Methodology

**Identical algorithm on both sides.** [`python_impl.py`](python_impl.py) and
[`native_impl/src/lib.rs`](native_impl/src/lib.rs) contain the same two
functions with the same control flow. `is_prime` rejects even numbers, then
trial-divides by successive odd divisors while `divisor * divisor <= candidate`
and returns on the first factor found. `count_primes` counts 2 explicitly and
then tests every odd candidate. The Rust side uses `u64`; for every N used here
(≤ 10⁷) all intermediate values, including `divisor * divisor`, stay far below
2⁶⁴, so the two implementations are numerically identical over the tested
domain. Neither side uses a sieve, and clippy's suggestion to replace
`candidate % divisor == 0` with `is_multiple_of` is explicitly suppressed with
a comment, because the two sources must keep reading identically side by side.

**Single-threaded.** No `rayon`, no SIMD intrinsics, no `multiprocessing`, no
threads doing work on either side. The Rust hot loop runs inside
`py.detach(...)`, which releases the GIL — the method was called
`Python::allow_threads` up to PyO3 0.25 and was renamed in 0.26; it is the same
operation. Releasing the GIL changes nothing for this benchmark, which only
ever calls the function from one thread. It is there because it is what would
let a real deployment run this work on every core simultaneously, and the code
comment says so.

**Timing.** `time.perf_counter()` exclusively. 3 timed runs of pure Python, 7 of
the native extension. The **median** of each is the headline; min and max are
always printed alongside, so a reader sees the spread instead of a
hand-picked best run.

**Warm-up.** One native run is discarded before timing, to pay the dynamic
loader and first-call costs of the extension module. The pure-Python side gets
no warm-up: CPython does not JIT-compile this code, so there is no warmed state
to reach and an extra 45-second run would buy nothing.

**Interleaved run order.** The runs alternate (`py nat nat py nat nat py nat nat
nat`) rather than running all of one implementation and then all of the other.
On an SMT machine, a background process sharing a physical core costs roughly
20%; if the phases were sequential, that penalty would land entirely on
whichever side happened to be running at the time. Interleaving spreads it. The
harness records the 1-minute load average before every run in `results.json`,
computes the max/min spread for each side, and prints a warning if either
exceeds 1.10×.

**The optimizer cannot delete the loop.** The count is returned across the FFI
boundary and asserted on by the harness before any timing is reported. A
compiler that elided the loop would produce a wrong count and fail the run.

**Compiler flags** ([`native_impl/Cargo.toml`](native_impl/Cargo.toml)):

| Flag | Why |
|---|---|
| `opt-level = 3` | Full scalar optimisation of the trial-division loop |
| `lto = "fat"` | Cross-crate inlining, so `is_prime` folds into `count_primes` |
| `codegen-units = 1` | No parallel-codegen boundaries limiting optimisation |
| `panic = "abort"` | No unwind tables or landing pads around the hot loop |

**Calibration** ([`calibrate.py`](calibrate.py)) picks an N that puts the
pure-Python run in the 40–45 s window on the machine it runs on. Total
trial-division work grows as roughly N^1.5 — there are O(N/log N) primes, each
costing O(√N) divisions — so the calibrator times a doubling sequence of small
probes (best of two runs each, since a probe can only ever be slowed by
interference, never sped up), least-squares fits the growth exponent in log-log
space, and extrapolates. It then **verifies its own answer by measuring once at
full size** and correcting if the result misses the window: the exponent is only
locally constant and drifts upward with N, so a pure extrapolation across a
decade reads 10–20% low. On this machine it fitted 1.471, guessed 3,107,000,
measured 35.97 s, refit to 1.348 and confirmed 42.55 s at 3,516,000. Finally, if
a value from the π(x) table is within 20% of the chosen N, it snaps to that
value so the answer stays externally checkable. The result is written to
[`config.json`](config.json).

## How to verify this independently

1. **Check the arithmetic against a published source.** The harness asserts
   against known values of π(x): π(10⁶) = 78,498, π(2×10⁶) = 148,933,
   π(5×10⁶) = 348,513, π(10⁷) = 664,579. When calibration lands on an N that is
   not in that table (as it did here — 3,516,000 is 30% away from the nearest
   entry, outside the 20% snap tolerance), the harness runs an additional
   **untimed anchor check** at π(10⁶) and requires both implementations to
   reproduce 78,498. That check is verification only; it is excluded from every
   reported timing. The run exits non-zero if any correctness assertion fails,
   before any speedup is printed.
2. **Check both implementations against each other.** Every repetition returns a
   count; all of them must be identical across all runs of both implementations.
   All ten counts are recorded in `results.json`.
3. **Re-run the correctness checks alone**, without waiting for a benchmark:
   `make test`.
4. **Re-calibrate on your own hardware:** `make calibrate` (or delete
   `config.json` and run `make bench`). N is machine-specific by design — it is
   chosen so the Python side takes 40–45 s *on your CPU*.
5. **Read the raw data.** `results/results.json` holds every individual timing,
   every returned count, the run order, the load average before each run, the
   CPU model, core counts, frequency governor, OS, Python, rustc and cargo
   versions, and the git commit the code was at.

## How to read these numbers

This is a synthetic microbenchmark of a tight scalar loop. It is close to the
**upper bound** of what porting a hot path to a native extension can achieve —
integer arithmetic in a small loop with no allocation, no I/O and no library
calls is the case that favours compiled code most.

Real application code typically sees smaller gains. Actual workloads mix in I/O,
memory-bound access patterns, object allocation, and calls into libraries that
are already written in C. Amdahl's law does the rest: if the interpreted loop is
30% of your runtime, removing all of its overhead cannot make the program more
than about 1.4× faster, no matter how good the Rust is.

Code that is already vectorized through NumPy, pandas, PyTorch or similar is
unlikely to see anything close to this, because that work is *already* running
in compiled code. Rewriting a NumPy pipeline in Rust usually competes against
well-tuned C and BLAS, not against the interpreter.

The honest general claim this artifact supports is narrow and specific:
**pure-Python scalar loops carry interpreter overhead in this order of
magnitude — roughly 20–30× on this hardware — and moving that specific loop to
compiled code removes it.** It does not support any claim about how much faster
a whole application becomes.

A methodological note in the same spirit: the speedup ratio is not a constant of
the language pair. It depends on the CPU, the Python version, and N. Wider
N means larger divisors, which changes the mix of integer-division cost against
interpreter dispatch cost on each side differently. Quote the number with the
machine and N attached, as the table above does.

## Repository layout

```
.
├── python_impl.py        # pure-Python reference: stdlib only, no numpy
├── native_impl/          # maturin/PyO3 crate
│   ├── Cargo.toml        # release profile: opt-level 3, fat LTO, 1 CGU, panic=abort
│   ├── pyproject.toml    # maturin build backend
│   └── src/lib.rs        # line-for-line transliteration of python_impl.py
├── benchmark.py          # harness: correctness, timing, report, JSON/Markdown output
├── calibrate.py          # picks N for the 40-45 s window on this machine
├── config.json           # {"n", "calibrated_on", "calibrated_at"} - gitignored,
│                         #   generated per machine by calibrate.py
├── Makefile              # make setup / make bench
├── requirements.txt      # maturin only; the benchmark itself is stdlib-only
├── results/              # gitignored except .gitkeep
└── README.md
```

The Python module built from `native_impl/` is imported as **`native_primes`**,
not `native_impl`. A directory named `native_impl/` in the repository root would
otherwise be picked up as an implicit namespace package and shadow the installed
extension module.

## Constraints honoured

- No numpy, numba, multiprocessing, or any third-party import in
  `python_impl.py`, `calibrate.py` or `benchmark.py` — stdlib only. `maturin` is
  a build tool, never imported at runtime.
- Deterministic: no randomness anywhere; the counts are fixed for a given N.
- No timing figure is hardcoded or targeted. Calibration targets a *duration*
  for the Python baseline, never a speedup, and every number in the report is
  measured on the run that produced it.
- Terminal output degrades gracefully: colour is emitted only when stdout is a
  TTY and `NO_COLOR` is unset (`FORCE_COLOR=1` overrides for capturing output);
  the live progress indicator falls back to one line per run when stdout is
  redirected.
