#!/usr/bin/env python3
"""Pick an N that makes the pure-Python run land in the 40-45 s window here.

Method: time the pure-Python counter at a doubling sequence of small values of
N (best of two runs at each size), least-squares fit the growth exponent in
log-log space -- total trial-division work grows as roughly N^1.5, since there
are O(N/log N) primes each costing O(sqrt(N)) divisions -- extrapolate to the
target runtime, verify that estimate by measuring once at full size and
correcting it, then snap to a value with a published pi(x) if one is close, so
correctness stays externally verifiable. The result goes to ``config.json``.

Run this once per machine. It costs a couple of minutes: the cheap probes, plus
one or two runs at roughly the target duration to confirm the answer rather
than trusting an extrapolation across a decade of N.
"""

from __future__ import annotations

import json
import math
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import List, Sequence, Tuple

from python_impl import count_primes

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"

TARGET_LOW_S = 40.0
TARGET_HIGH_S = 45.0
TARGET_MID_S = (TARGET_LOW_S + TARGET_HIGH_S) / 2.0

#: Published values of pi(x). Snapping to one of these lets any reader check
#: the benchmark's answer against a source outside this repository.
KNOWN_PI: dict[int, int] = {
    1_000_000: 78_498,
    2_000_000: 148_933,
    5_000_000: 348_513,
    10_000_000: 664_579,
}

#: Nominal exponent of total work vs N; also the clamp range for the measured
#: exponent, which protects the extrapolation from a noisy probe.
NOMINAL_EXPONENT = 1.5
EXPONENT_MIN = 1.30
EXPONENT_MAX = 1.70

#: A probe must run at least this long before its timing is worth fitting.
#: This is set high deliberately. The exponent is only locally constant -- it
#: drifts upward with N as divisors grow and the working set changes -- so an
#: exponent fitted at 200k and extrapolated to 4M lands several seconds off.
#: Probing until a few seconds have elapsed keeps the extrapolation base within
#: roughly an order of magnitude of the target and costs ~20 s once per machine.
MIN_PROBE_SECONDS = 2.50

#: Each probe is run this many times and the fastest run is kept.
PROBE_REPS = 2

#: Probes shorter than this are too close to timer and startup noise to carry
#: weight in the fit.
FIT_MIN_SECONDS = 0.20
PROBE_START_N = 50_000
PROBE_MAX_N = 4_000_000

#: Snap to a pi(x) reference point if it is within this fraction of the
#: extrapolated N.
SNAP_TOLERANCE = 0.20

#: How many verify-and-correct rounds the calibrator may spend at full size.
#: Each round costs one run of roughly the target duration.
REFINE_MAX_ROUNDS = 2


def time_python(limit: int, reps: int = PROBE_REPS) -> Tuple[float, int]:
    """Time ``count_primes(limit)`` and return the fastest of ``reps`` runs.

    The minimum, not the mean, is the right estimator here: a probe can only be
    slowed by interference (frequency scaling, another process, a scheduler
    preemption), never sped up, so the fastest run is the closest available
    estimate of the machine's actual throughput. One stray slow probe would
    otherwise distort the exponent fit and push N out of the target window.

    Args:
        limit: Exclusive upper bound passed to the counter.
        reps: Number of repetitions; the fastest is returned.

    Returns:
        ``(fastest_elapsed_seconds, count)``.
    """
    best = math.inf
    count = 0
    for _ in range(reps):
        start = perf_counter()
        count = count_primes(limit)
        best = min(best, perf_counter() - start)
    return best, count


def collect_probes(min_seconds: float = MIN_PROBE_SECONDS) -> List[Tuple[int, float]]:
    """Time the pure-Python counter at doubling sizes until it runs long enough.

    Args:
        min_seconds: Stop once a probe reaches this duration.

    Returns:
        A list of ``(n, seconds)`` samples in increasing order of ``n``.
    """
    samples: List[Tuple[int, float]] = []
    n = PROBE_START_N
    while True:
        elapsed, _ = time_python(n)
        samples.append((n, elapsed))
        print(f"  probe N={n:>9,}  ->  {elapsed:7.3f} s   (best of {PROBE_REPS})")
        if elapsed >= min_seconds or n >= PROBE_MAX_N:
            return samples
        n *= 2


def fit_exponent(samples: Sequence[Tuple[int, float]]) -> Tuple[float, bool]:
    """Least-squares fit of the work-growth exponent in log-log space.

    Fitting across every usable probe rather than differencing the last two
    keeps a single noisy sample from dominating the result.

    Args:
        samples: ``(n, seconds)`` pairs, in increasing order of ``n``.

    Returns:
        ``(exponent, was_clamped)``. The exponent is clamped into
        [EXPONENT_MIN, EXPONENT_MAX]; a fit outside that range is treated as
        noise and the clamped value is used.
    """
    usable = [(n, t) for n, t in samples if t >= FIT_MIN_SECONDS]
    if len(usable) < 2:
        usable = list(samples[-2:])
    if len(usable) < 2:
        return NOMINAL_EXPONENT, False

    xs = [math.log(n) for n, _ in usable]
    ys = [math.log(t) for _, t in usable]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denominator = sum((x - mean_x) ** 2 for x in xs)
    raw = numerator / denominator if denominator else NOMINAL_EXPONENT
    clamped = min(max(raw, EXPONENT_MIN), EXPONENT_MAX)
    return clamped, clamped != raw


def extrapolate_n(n_ref: int, t_ref: float, exponent: float, target_s: float) -> int:
    """Extrapolate the N whose pure-Python runtime is ``target_s``.

    Args:
        n_ref: Reference problem size.
        t_ref: Measured runtime at ``n_ref`` in seconds.
        exponent: Growth exponent of total work vs N.
        target_s: Desired runtime in seconds.

    Returns:
        The extrapolated N, rounded to a whole thousand (minimum 1000).
    """
    scaled = n_ref * (target_s / t_ref) ** (1.0 / exponent)
    return max(1_000, int(round(scaled / 1_000.0)) * 1_000)


def refine(n: int, n_ref: int, t_ref: float, exponent: float) -> Tuple[int, float, float]:
    """Measure at the candidate N and correct it until it lands in the window.

    Extrapolating from small probes is not enough on its own: the growth
    exponent is only locally constant and drifts upward with N (divisors get
    larger, so each surviving candidate costs more), which leaves a pure
    extrapolation reading low by 10-20% at this distance. Measuring once at the
    candidate and refitting the exponent against that point closes the gap,
    because the fit is then anchored next to the target rather than a decade
    away.

    Args:
        n: Candidate problem size from the initial extrapolation.
        n_ref: Largest probe size.
        t_ref: Runtime at ``n_ref`` in seconds.
        exponent: Initial growth exponent.

    Returns:
        ``(n, measured_seconds, exponent)`` for the final candidate. The
        measurement corresponds to the returned N.
    """
    for round_index in range(1, REFINE_MAX_ROUNDS + 1):
        elapsed, _ = time_python(n, reps=1)
        status = "in window" if TARGET_LOW_S <= elapsed <= TARGET_HIGH_S else "out of window"
        print(f"  refine round {round_index}: N={n:>9,}  ->  {elapsed:6.2f} s   ({status})")
        if TARGET_LOW_S <= elapsed <= TARGET_HIGH_S:
            return n, elapsed, exponent
        if n != n_ref:
            raw = math.log(elapsed / t_ref) / math.log(n / n_ref)
            exponent = min(max(raw, EXPONENT_MIN), EXPONENT_MAX)
            print(f"      refitted exponent from measured points: {exponent:.3f}")
        n_ref, t_ref = n, elapsed
        n = extrapolate_n(n_ref, t_ref, exponent, TARGET_MID_S)
    return n, t_ref * (n / n_ref) ** exponent, exponent


def snap_to_known_pi(n: int, tolerance: float = SNAP_TOLERANCE) -> Tuple[int, bool]:
    """Snap N to the nearest pi(x) reference point if it is close enough.

    Args:
        n: Extrapolated problem size.
        tolerance: Maximum allowed relative distance for a snap.

    Returns:
        ``(n, snapped)`` where ``snapped`` says whether a substitution happened.
    """
    nearest = min(KNOWN_PI, key=lambda k: abs(k - n))
    if abs(nearest - n) <= tolerance * n:
        return nearest, True
    return n, False


def cpu_model() -> str:
    """Return a human-readable CPU model string for provenance.

    Returns:
        The CPU model name, or a platform fallback if it cannot be determined.
    """
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo.read_text(), re.M)
        if match:
            return match.group(1).strip()
    return platform.processor() or platform.machine() or "unknown"


def main() -> int:
    """Run calibration and write ``config.json``.

    Returns:
        Process exit code: 0 on success.
    """
    print("Calibrating pure-Python workload size for this machine")
    print(f"  target window : {TARGET_LOW_S:.0f}-{TARGET_HIGH_S:.0f} s "
          f"(aiming at {TARGET_MID_S:.1f} s)")
    print(f"  cpu           : {cpu_model()}")
    print(f"  python        : {platform.python_implementation()} "
          f"{platform.python_version()}")
    print()

    samples = collect_probes()
    n_ref, t_ref = samples[-1]

    exponent, clamped = fit_exponent(samples)
    print()
    print(f"  fitted exponent: {exponent:.3f}"
          + ("  (clamped; noisy probes)" if clamped else "")
          + f"   [nominal {NOMINAL_EXPONENT}, fitted over "
            f"{len([s for s in samples if s[1] >= FIT_MIN_SECONDS])} points]")

    n_candidate = extrapolate_n(n_ref, t_ref, exponent, TARGET_MID_S)
    print(f"  extrapolated N : {n_candidate:,}")
    print()
    print("  Verifying the extrapolation at full size (this is the expensive part):")
    n_raw, measured, exponent = refine(n_candidate, n_ref, t_ref, exponent)

    n_final, snapped = snap_to_known_pi(n_raw)
    predicted = measured if n_final == n_raw else measured * (n_final / n_raw) ** exponent

    print()
    print(f"  calibrated N   : {n_raw:,}  (measured {measured:.1f} s)")
    if snapped:
        print(f"  snapped to     : {n_final:,}  (pi(N) = {KNOWN_PI[n_final]:,} "
              f"is published, within {int(SNAP_TOLERANCE * 100)}%)")
    else:
        print(f"  no pi(x) reference within {int(SNAP_TOLERANCE * 100)}%; "
              f"keeping {n_final:,}")
        print("  benchmark.py will anchor correctness on pi(1,000,000) instead")
    print(f"  predicted pure-Python runtime: {predicted:.1f} s")

    config = {
        "n": n_final,
        "calibrated_on": cpu_model(),
        "calibrated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n")
    print()
    print(f"Wrote {CONFIG_PATH.name}: {json.dumps(config)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
