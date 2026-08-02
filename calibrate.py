#!/usr/bin/env python3
"""Pick an N that makes the pure-Python run land in the 40-45 s window here.

Method: time the pure-Python counter at two small values of N, fit the growth
exponent empirically (total trial-division work grows as roughly N^1.5, since
there are O(N/log N) primes each costing O(sqrt(N)) divisions), extrapolate to
the target runtime, then snap to a value with a published pi(x) so correctness
stays externally verifiable. The result is written to ``config.json``.

Run this once per machine. It costs a few seconds, not 40.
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
from typing import Tuple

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

#: A probe must run at least this long for its timing to be worth fitting.
MIN_PROBE_SECONDS = 0.40
PROBE_START_N = 50_000
PROBE_MAX_N = 4_000_000

#: Snap to a pi(x) reference point if it is within this fraction of the
#: extrapolated N.
SNAP_TOLERANCE = 0.20


def time_python(limit: int) -> Tuple[float, int]:
    """Time one pure-Python ``count_primes(limit)`` call.

    Args:
        limit: Exclusive upper bound passed to the counter.

    Returns:
        ``(elapsed_seconds, count)`` measured with ``time.perf_counter``.
    """
    start = perf_counter()
    count = count_primes(limit)
    elapsed = perf_counter() - start
    return elapsed, count


def find_probe(min_seconds: float = MIN_PROBE_SECONDS) -> Tuple[int, float]:
    """Grow N until a pure-Python run is long enough to time reliably.

    Args:
        min_seconds: Minimum acceptable probe duration.

    Returns:
        ``(n, elapsed_seconds)`` for the first probe that qualifies.
    """
    n = PROBE_START_N
    while True:
        elapsed, _ = time_python(n)
        print(f"  probe N={n:>9,}  ->  {elapsed:7.3f} s")
        if elapsed >= min_seconds or n >= PROBE_MAX_N:
            return n, elapsed
        n *= 2


def fit_exponent(n1: int, t1: float, n2: int, t2: float) -> Tuple[float, bool]:
    """Fit the work-growth exponent from two (N, time) samples.

    Args:
        n1: Smaller probe size.
        t1: Time for ``n1`` in seconds.
        n2: Larger probe size.
        t2: Time for ``n2`` in seconds.

    Returns:
        ``(exponent, was_clamped)``. The exponent is clamped into
        [EXPONENT_MIN, EXPONENT_MAX]; if the fit falls outside that range it is
        treated as noise and the clamped value is used.
    """
    raw = math.log(t2 / t1) / math.log(n2 / n1)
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

    n1, t1 = find_probe()
    n2 = n1 * 2
    t2, _ = time_python(n2)
    print(f"  probe N={n2:>9,}  ->  {t2:7.3f} s")

    exponent, clamped = fit_exponent(n1, t1, n2, t2)
    print()
    print(f"  fitted exponent: {exponent:.3f}"
          + ("  (clamped; noisy probe)" if clamped else "")
          + f"   [nominal {NOMINAL_EXPONENT}]")

    n_raw = extrapolate_n(n2, t2, exponent, TARGET_MID_S)
    n_final, snapped = snap_to_known_pi(n_raw)
    predicted = t2 * (n_final / n2) ** exponent

    print(f"  extrapolated N : {n_raw:,}")
    if snapped:
        print(f"  snapped to     : {n_final:,}  (pi(N) = {KNOWN_PI[n_final]:,} "
              f"is published, within {int(SNAP_TOLERANCE * 100)}%)")
    else:
        print(f"  no pi(x) reference within {int(SNAP_TOLERANCE * 100)}%; "
              f"keeping {n_final:,}")
        print("  correctness will be checked by Python-vs-native agreement only")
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
