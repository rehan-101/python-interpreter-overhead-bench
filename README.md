# Pure Python vs. a native extension: the cost of interpreter overhead

This repository measures one thing: how much time CPython spends interpreting a
tight scalar loop, compared to the same loop compiled to machine code. It does
so on **two** CPU-bound workloads whose inner loops cost very different amounts
per iteration, because the answer depends on that: prime counting by trial
division, where each step waits on the hardware integer divider, and Mandelbrot
escape-time counting, where each step is a handful of cheap float multiplies and
adds. Each workload is written twice — once in pure Python, once transliterated
line-for-line into Rust and exposed through PyO3 — with the same branches, the
same early exits, and the same loop order on both sides. Everything runs
single-threaded. What is *not* measured: parallelism (no rayon, no threads, no
SIMD intrinsics), algorithmic improvement (no sieve, no escape-time shortcuts),
I/O, allocation, or library overhead. The only variable is whether the loop is
interpreted or compiled.

## Table of contents

- [Results](#results)
- [Prerequisites](#prerequisites)
- [Setup and build](#setup-and-build)
- [Methodology](#methodology)
- [How to verify this independently](#how-to-verify-this-independently)
- [Why the two numbers differ](#why-the-two-numbers-differ)
- [How to read these numbers](#how-to-read-these-numbers)
- [Repository layout](#repository-layout)
- [Constraints honoured](#constraints-honoured)

## Results

Measured on a **Dell Latitude E5440 — Intel Core i3-4010U @ 1.70 GHz** (Haswell
ULV, 2 physical / 4 logical cores), Ubuntu 24.04.3, CPython 3.12.3, rustc 1.95.0.
Both workloads were measured in the same session, on an idle machine: every
phase reported a run-to-run spread of 1.08× or better.

| Workload | Bound by | Parameters | Pure Python (median) | Native (median) | Speedup |
|---|---|---|---|---|---|
| Prime counting | division-bound | N = 3,800,000 | **37.868 s** | **1.872 s** | **20.2×** |
| Mandelbrot | compute-bound | W = 2,410 (5,808,100 points), max_iter = 100 | **40.454 s** | **1.249 s** | **32.4×** |

Both results were verified before timing: prime counting returned 269,987 from
both implementations and reproduced π(10⁶) = 78,498; Mandelbrot returned
169,612,822 from both implementations and reproduced the committed golden value
116,006. The two figures differ for a concrete reason — see
[Why the two numbers differ](#why-the-two-numbers-differ).

Full raw data, including every repetition and the machine metadata, is written
to `results/results.json` by `make bench`; a summary table goes to
`results/results.md`. Neither is committed (both are machine-specific and
gitignored) — run `make bench` yourself to generate them.

On measurement variance: this repository's own verification run demonstrates
the effect directly. With a browser and an editor running (1-minute load
average 2.2–3.0), the same machine and the same calibrated sizes gave 23.3× for
prime counting and 38.2× for Mandelbrot — the harness flagged the Python-side
spreads as noisy (1.28× and 1.48×). Closing those applications and re-running
on an idle machine (load average 0.33) produced the 20.2× and 32.4× reported
above, with every phase at 1.03× spread or better. Both sides get faster on an
idle machine, but the interpreted side gains more, which moves the ratio by
several units. Treat these numbers as "roughly 20× and roughly 32× on this
hardware", and re-run `make bench` yourself rather than trusting the third
significant figure.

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
make bench    # calibrate any workload this machine lacks, then run both benchmarks
```

`make setup` runs `maturin develop --release`, which builds the crate and
installs it into the venv as an editable extension module. Other targets:

| Target | What it does |
|---|---|
| `make test` | Correctness only, no timing: `cargo test` plus [`verify.py`](verify.py), which checks both workloads against their reference values |
| `make lint` | `cargo clippy --release --all-targets -- -D warnings` |
| `make calibrate` | Force re-calibration of every workload (use when moving to different hardware) |
| `make clean` | Remove the venv, the Rust target directory, `config.json` and generated results |

## Methodology

**Two workloads, run separately.** Each workload is measured on its own, one
after the other; the two are never interleaved with each other. Within a
workload the Python and native runs *are* interleaved (see below). Both use the
same timing policy, the same repetition counts and the same correctness gate.

**Identical algorithm on both sides — prime counting.**
[`python_impl.py`](python_impl.py) and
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

**Identical algorithm on both sides — Mandelbrot.**
[`mandelbrot_impl.py`](mandelbrot_impl.py) and its Rust twin iterate
z ← z² + c from z = 0 over a square grid spanning real [-2.0, 0.5] and
imaginary [-1.25, 1.25], stopping when |z|² exceeds 4.0 or `max_iter`
iterations have run, and sum the per-point iteration counts into a single
integer. Two details matter for fairness:

- **The Python side does not use the `complex` type.** `complex` is a C-level
  type whose arithmetic runs at C speed inside CPython, so `z * z + c` would
  move a meaningful share of the work out of the interpreter and would no
  longer be a line-for-line match for the Rust version's two `f64` locals. The
  Python implementation therefore keeps `zr` and `zi` as separate floats and
  writes the complex multiply out by hand, exactly as the Rust code does. The
  file says so in a comment.
- **The escape test compares squared magnitude against 4.0**, so neither side
  ever calls `sqrt`.

Python floats and Rust `f64` are both IEEE 754 binary64, and neither side is
compiled with fast-math or FP contraction, so every intermediate value is
bit-identical across the two implementations. The summed iteration counts are
therefore exactly comparable, and the harness asserts they are equal.

**Single-threaded.** No `rayon`, no SIMD intrinsics, no `multiprocessing`, no
threads doing work on either side. The Rust hot loop runs inside
`py.detach(...)`, which releases the GIL — the method was called
`Python::allow_threads` up to PyO3 0.25 and was renamed in 0.26; it is the same
operation. Releasing the GIL changes nothing for this benchmark, which only
ever calls the function from one thread. It is there because it is what would
let a real deployment run this work on every core simultaneously, and the code
comment says so.

**Timing.** `time.perf_counter()` exclusively. Per workload: 3 timed runs of
pure Python, 7 of the native extension. The **median** of each is the headline;
min and max are always printed alongside, so a reader sees the spread instead of
a hand-picked best run.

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

**The optimizer cannot delete the loop.** Each kernel's result — the prime
count, the summed iteration count — is returned across the FFI boundary and
asserted on by the harness before any timing is reported. A compiler that elided
either loop would produce a wrong value and fail the run.

**Auto-vectorization is allowed, measured, and disclosed.** The Rust side is not
prevented from using SIMD; it simply does not use SIMD *intrinsics*, and nothing
in the build disables the vectorizer. Because "the compiler was allowed to
vectorize" and "the compiler did vectorize" are different claims, the harness
checks the second one directly: it reads the compile-time target features out of
the extension via a `build_info()` entry point, then disassembles the shipped
`.so` with `objdump` and counts packed-double SIMD instructions in the compiled
kernels. Fat LTO inlines both kernels into their PyO3 trampolines, so they are
identified by instruction mix rather than by symbol name — a heuristic, and
labelled as one in the JSON. The finding is printed in the summary box and
recorded under `native_build` in `results.json`. See
[Why the two numbers differ](#why-the-two-numbers-differ) for what it found on
this machine.

**Compiler flags** ([`native_impl/Cargo.toml`](native_impl/Cargo.toml)):

| Flag | Why |
|---|---|
| `opt-level = 3` | Full scalar optimisation of the hot loops |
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
decade reads 10–20% low. On this machine it fitted 1.478, guessed 3,477,000,
measured 37.55 s, refit to 1.394 and confirmed 43.19 s at 3,800,000. Finally, if
a value from the π(x) table is within 20% of the chosen N, it snaps to that
value so the answer stays externally checkable. The result is written to
[`config.json`](config.json).

The same calibrator handles both workloads and stores one entry per workload,
each with its own growth exponent: N^1.5 for prime counting, W² for Mandelbrot
(total work is proportional to the number of grid points at a fixed `max_iter`,
so only W is scaled). Mandelbrot calibration on this machine fitted an exponent
of 2.012, extrapolated W = 2,410, and confirmed 44.98 s there on the first
verification round. `make bench` calibrates only the workloads a machine does
not already have configured, so recalibration is opt-in. The migration path in
`load_existing_config` exists for exactly this: upgrading an old single-workload
`config.json` carries its already-verified N forward instead of silently
re-calibrating it. On a fresh clone, as measured here, both workloads are
calibrated together from scratch.

## How to verify this independently

1. **Check the prime counts against a published source.** The harness asserts
   against known values of π(x): π(10⁶) = 78,498, π(2×10⁶) = 148,933,
   π(5×10⁶) = 348,513, π(10⁷) = 664,579. When calibration lands on an N that is
   not in that table (as it did here — 3,800,000 is 32% away from the nearest
   entry, outside the 20% snap tolerance), the harness runs an additional
   **untimed anchor check** at π(10⁶) and requires both implementations to
   reproduce 78,498.
2. **Check the Mandelbrot sum against the committed golden value.** There is no
   published table equivalent to π(x) for this quantity, so the repository pins
   a small reference case instead: W = 64, max_iter = 100, summed iterations =
   **116,006**, stored in [`golden_values.json`](golden_values.json) with the
   viewport and escape radius it was generated under. It was generated once from
   the Python implementation and confirmed identical in Rust; both
   implementations are re-checked against it on every run. Like the π(10⁶)
   anchor, this check is untimed and excluded from every reported timing.
3. **Regenerate the golden value yourself** if you do not want to trust it:
   `python -c "import mandelbrot_impl; print(mandelbrot_impl.mandelbrot_iterations(64, 100))"`.
   It is deterministic — no randomness anywhere in this repository.
4. **Check both implementations against each other.** Every repetition returns a
   value; all of them must be identical across all runs of both implementations,
   for both workloads. Every returned value is recorded in `results.json`. Any
   failure exits non-zero *before* a speedup is printed.
5. **Re-run the correctness checks alone**, without waiting for a benchmark:
   `make test`.
6. **Re-calibrate on your own hardware:** `make calibrate` (or delete
   `config.json` and run `make bench`). The sizes are machine-specific by design
   — each is chosen so the Python side takes 40–45 s *on your CPU*.
7. **Read the raw data.** `results/results.json` holds, per workload, every
   individual timing, every returned value, the run order, and the load average
   before each run — plus the shared machine block (CPU model, core counts,
   frequency governor, OS, Python, rustc and cargo versions, git commit) and the
   `native_build` block with the target features and the disassembly scan.

## Why the two numbers differ

Same machine, same harness, same methodology, same 40–45 s Python baseline —
and yet prime counting gives 20.2× while Mandelbrot gives 32.4×. The difference
is not noise, and it is the most useful thing in this repository.

Both workloads report their own iteration counts, so the comparison can be made
per inner-loop iteration rather than in aggregate. At the benchmarked sizes,
prime counting executes 220,851,475 trial-division iterations and Mandelbrot
executes 169,612,822 escape iterations (the latter is literally the value the
workload returns; the former was counted once with an instrumented copy of the
same loop). Dividing the measured medians by those counts, at 1.696 GHz:

| Workload | Python per iteration | Native per iteration | Ratio |
|---|---|---|---|
| Prime counting | 171.5 ns (~290.8 cycles) | 8.48 ns (~14.4 cycles) | 20.2× |
| Mandelbrot | 238.5 ns (~404.6 cycles) | 7.37 ns (~12.5 cycles) | 32.4× |

Two things stand out, and together they explain the gap.

**Trial division is bound by the hardware integer divider.** On Haswell a
64-bit `DIV` is microcoded, costs on the order of tens of cycles, and is not
pipelined the way multiplies and adds are. Every iteration of `is_prime`
performs one, and *both* implementations perform exactly the same number of
them — that is what "line-for-line transliteration" means. That shows up in the
native column above: ~14 cycles per iteration, where the surrounding work
(compare, add 2, branch) would run in a cycle or two on its own. The divide is
the dominant term, and it is a floor neither side can get under — the Rust
version still waits on it. The ratio is therefore roughly
`(interpreter overhead + divide) / (divide)`, and a large, irreducible
denominator compresses it. As an order-of-magnitude counterfactual: if the
divide were free for both sides, the same measurements would imply a ratio in
the hundreds rather than 20.2×. Compiled code cannot pull far ahead of an
expensive primitive it also has to wait on. The disassembly confirms the
primitive is really there — the harness finds hardware integer division
instructions in the compiled trial-division kernel, recorded under
`native_build.instruction_mix.division_kernel` in `results.json`.

**Mandelbrot's inner loop is cheap for the CPU and expensive for the
interpreter.** Each iteration is a handful of double-precision multiplies, adds
and subtracts — a few cycles each, fully pipelined, no microcode. Natively that
comes to ~12.5 cycles per iteration, essentially the latency of the dependency
chain in `z ← z² + c` and nothing more; there is no expensive primitive hiding
in it. The Python side, meanwhile, pays *more* per iteration here than it does
for trial division (~405 cycles vs ~291), because the loop body is a larger
number of interpreted operations: every one of those multiplies and adds costs
a bytecode dispatch, an unbox, a fresh heap-allocated float, and a refcount
update. So the numerator grows while the denominator stays small, and the ratio
opens up. The interpreter is spending roughly 405 cycles per iteration to
perform about a dozen cycles' worth of actual floating-point work.

Put the two together and the pattern is general: the speedup from removing
interpreter overhead is large exactly when the operation being wrapped is cheap,
and shrinks as the wrapped operation gets expensive.

**Did the compiler also vectorize it? On this machine, no — and that is a
measurement, not an assumption.** Auto-vectorization was deliberately left
enabled, so the honest thing is to check whether it actually happened rather
than to assert it either way. The harness disassembles the shipped `.so` and
counts packed-double SIMD instructions in the compiled float kernel. The result
on this build:

- **0** packed-double instructions in the float kernel (indeed, 0 in the entire
  module), against **16** scalar-double instructions.
- The target enables `sse2` only — this is a baseline `x86-64` build, with no
  `-C target-cpu=native` and no `RUSTFLAGS` set — so at most 2-wide `f64` SIMD
  was available in the first place.

The reason is structural: the escape loop breaks on a data-dependent condition
(`|z|² > 4.0`), and each grid point runs a different number of iterations, so
there is no fixed-trip-count loop for LLVM to widen without a restructuring it
will not perform on its own. **The 32.4× figure is therefore interpreter-overhead
removal plus ordinary scalar compiled-code efficiency — it does not include
SIMD.** If you build this on a machine with AVX enabled via
`-C target-cpu=native`, or restructure the kernel into branch-free fixed-width
blocks, vectorization may well contribute; the harness re-runs this check on
every run and will report `auto-vectorized? YES` with an instruction count if it
ever does. Do not carry the 32.4× figure to a machine with different build flags
without re-reading that line.

**Code already vectorized through NumPy or similar will see far smaller gains
than either number here.** A NumPy pipeline's inner loops are already compiled C
running over contiguous buffers, frequently with real SIMD behind them. Porting
that to Rust competes against well-tuned C and BLAS, not against the
interpreter, and the interpreter overhead these two workloads measure has
already been removed. Gains there come from avoiding temporaries and fusing
passes, not from the effects measured here, and they are usually in the tens of
percent rather than multiples.

**What to expect on real CPU-bound application code: between these two figures,
and usually nearer the lower one.** The lower bound of the pair is the case
where each interpreted operation wraps an expensive primitive, which is the
common situation once code touches anything substantial; the upper is the case
where the interpreted operation wraps almost nothing. Real code also mixes in
I/O, allocation, memory-bound access patterns, and calls into libraries that are
already native — none of which this benchmark contains, and all of which pull
the achievable speedup down. Amdahl's law then applies to whatever fraction of
runtime the hot loop actually occupies.

## How to read these numbers

These are synthetic microbenchmarks of tight scalar loops. They sit close to the
**upper bound** of what porting a hot path to a native extension can achieve —
arithmetic in a small loop with no allocation, no I/O and no library calls is
the case that favours compiled code most. The two workloads bracket that upper
bound from either side: one where the interpreted operation wraps an expensive
hardware primitive (20.2×), one where it wraps a cheap one (32.4×).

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
magnitude — roughly 20× to 32× on this hardware, depending on how expensive the
wrapped operation is — and moving that specific loop to compiled code removes
it.** It does not support any claim about how much faster a whole application
becomes.

A methodological note in the same spirit: the speedup ratio is not a constant of
the language pair. It depends on the CPU, the Python version, the build flags,
and the workload — which is exactly why this repository reports two workloads
rather than one, and why it prints the machine, the parameters and the
vectorization finding next to every figure. Quote the numbers with all of that
attached, as the table above does.

## Repository layout

```
.
├── python_impl.py        # workload 1, pure Python: prime counting by trial division
├── mandelbrot_impl.py    # workload 2, pure Python: Mandelbrot escape-time counting
├── workloads.py          # shared workload definitions used by both tools
├── native_impl/          # maturin/PyO3 crate
│   ├── Cargo.toml        # release profile: opt-level 3, fat LTO, 1 CGU, panic=abort
│   ├── pyproject.toml    # maturin build backend
│   └── src/lib.rs        # line-for-line transliterations of both Python kernels
├── benchmark.py          # harness: correctness, timing, reports, JSON/Markdown output
├── calibrate.py          # picks each workload's size for the 40-45 s window here
├── verify.py             # fast correctness check for both workloads (make test)
├── golden_values.json    # committed Mandelbrot reference value - tracked in git
├── config.json           # per-workload sizes - gitignored, generated per machine
├── Makefile              # make setup / make bench
├── requirements.txt      # maturin only; the benchmark itself is stdlib-only
├── results/              # gitignored except .gitkeep
├── README.md
└── LICENSE               # MIT
```

The Python module built from `native_impl/` is imported as **`native_primes`**,
not `native_impl`. A directory named `native_impl/` in the repository root would
otherwise be picked up as an implicit namespace package and shadow the installed
extension module.

## Constraints honoured

- No numpy, numba, multiprocessing, or any third-party import in
  `python_impl.py`, `mandelbrot_impl.py`, `workloads.py`, `calibrate.py`,
  `verify.py` or `benchmark.py` — stdlib only. `maturin` is a build tool, never
  imported at runtime.
- The Mandelbrot Python implementation uses explicit `float` variables, never
  the C-level `complex` type, so the interpreted side really is interpreted.
- Deterministic: no randomness anywhere; every result is fixed for a given size.
- No timing figure is hardcoded or targeted. Calibration targets a *duration*
  for the Python baseline, never a speedup, and every number in the report is
  measured on the run that produced it.
- Terminal output degrades gracefully: colour is emitted only when stdout is a
  TTY and `NO_COLOR` is unset (`FORCE_COLOR=1` overrides for capturing output);
  the live progress indicator falls back to one line per run when stdout is
  redirected.
