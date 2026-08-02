#!/usr/bin/env python3
"""Pick, per workload, a size that lands the pure-Python run in 40-45 s here.

Method (unchanged from the single-workload version, now driven by the workload
definitions in ``workloads.py``): time the pure-Python implementation at a
doubling sequence of small sizes (best of two runs at each size), least-squares
fit the growth exponent in log-log space, extrapolate to the target runtime,
verify that estimate by measuring once at full size and correcting it, then
apply the workload's snap rule if it has one -- for primes, snapping to a value
with a published pi(x) so correctness stays externally verifiable. The result
goes to ``config.json``.

Run this once per machine. Each workload costs a couple of minutes: the cheap
probes, plus one or two runs at roughly the target duration to confirm the
answer rather than trusting an extrapolation across a decade of sizes.

Usage:
    python calibrate.py                 # calibrate any workload not yet in config
    python calibrate.py --ensure        # same, but silent no-op when complete
    python calibrate.py --force         # recalibrate everything
    python calibrate.py --workload primes
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from workloads import WORKLOADS, Workload, workload_by_key

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"

CONFIG_SCHEMA_VERSION = 2

TARGET_LOW_S = 40.0
TARGET_HIGH_S = 45.0
TARGET_MID_S = (TARGET_LOW_S + TARGET_HIGH_S) / 2.0

#: A probe must run at least this long before its timing is worth fitting.
#: This is set high deliberately. The exponent is only locally constant -- it
#: drifts with size -- so an exponent fitted at tiny sizes and extrapolated a
#: decade out lands several seconds off. Probing until a few seconds have
#: elapsed keeps the extrapolation base within roughly an order of magnitude of
#: the target and costs ~20 s once per machine.
MIN_PROBE_SECONDS = 2.50

#: Each probe is run this many times and the fastest run is kept.
PROBE_REPS = 2

#: Probes shorter than this are too close to timer and startup noise to carry
#: weight in the fit.
FIT_MIN_SECONDS = 0.20

#: How many verify-and-correct rounds the calibrator may spend at full size.
#: Each round costs one run of roughly the target duration.
REFINE_MAX_ROUNDS = 2


def time_python(workload: Workload, size: int, reps: int = PROBE_REPS) -> Tuple[float, int]:
    """Time a workload's pure-Python side and return the fastest of ``reps`` runs.

    The minimum, not the mean, is the right estimator here: a probe can only be
    slowed by interference (frequency scaling, another process, a scheduler
    preemption), never sped up, so the fastest run is the closest available
    estimate of the machine's actual throughput. One stray slow probe would
    otherwise distort the exponent fit and push the size out of the window.

    Args:
        workload: The workload to time.
        size: Value of the workload's size knob.
        reps: Number of repetitions; the fastest is returned.

    Returns:
        ``(fastest_elapsed_seconds, result)``.
    """
    best = math.inf
    result = 0
    for _ in range(reps):
        start = perf_counter()
        result = workload.run_python(size)
        best = min(best, perf_counter() - start)
    return best, result


def collect_probes(
    workload: Workload, min_seconds: float = MIN_PROBE_SECONDS
) -> List[Tuple[int, float]]:
    """Time the pure-Python side at doubling sizes until it runs long enough.

    Args:
        workload: The workload to probe.
        min_seconds: Stop once a probe reaches this duration.

    Returns:
        A list of ``(size, seconds)`` samples in increasing order of size.
    """
    samples: List[Tuple[int, float]] = []
    size = workload.probe_start
    while True:
        elapsed, _ = time_python(workload, size)
        samples.append((size, elapsed))
        print(f"  probe {workload.size_label}={size:>9,}  ->  {elapsed:7.3f} s"
              f"   (best of {PROBE_REPS})")
        if elapsed >= min_seconds or size >= workload.probe_max:
            return samples
        size *= 2


def fit_exponent(
    workload: Workload, samples: Sequence[Tuple[int, float]]
) -> Tuple[float, bool]:
    """Least-squares fit of the work-growth exponent in log-log space.

    Fitting across every usable probe rather than differencing the last two
    keeps a single noisy sample from dominating the result.

    Args:
        workload: The workload being calibrated, for its exponent clamps.
        samples: ``(size, seconds)`` pairs, in increasing order of size.

    Returns:
        ``(exponent, was_clamped)``. The exponent is clamped into the
        workload's bounds; a fit outside that range is treated as noise and the
        clamped value is used.
    """
    usable = [(n, t) for n, t in samples if t >= FIT_MIN_SECONDS]
    if len(usable) < 2:
        usable = list(samples[-2:])
    if len(usable) < 2:
        return workload.nominal_exponent, False

    xs = [math.log(n) for n, _ in usable]
    ys = [math.log(t) for _, t in usable]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denominator = sum((x - mean_x) ** 2 for x in xs)
    raw = numerator / denominator if denominator else workload.nominal_exponent
    clamped = min(max(raw, workload.exponent_min), workload.exponent_max)
    return clamped, clamped != raw


def extrapolate_size(
    workload: Workload, size_ref: int, t_ref: float, exponent: float, target_s: float
) -> int:
    """Extrapolate the size whose pure-Python runtime is ``target_s``.

    Args:
        workload: The workload being calibrated, for its rounding granularity.
        size_ref: Reference size.
        t_ref: Measured runtime at ``size_ref`` in seconds.
        exponent: Growth exponent of total work vs size.
        target_s: Desired runtime in seconds.

    Returns:
        The extrapolated size, rounded to a multiple of the workload's
        granularity (a whole thousand for primes, exactly as before).
    """
    scaled = size_ref * (target_s / t_ref) ** (1.0 / exponent)
    step = workload.size_granularity
    return max(step, int(round(scaled / step)) * step)


def refine(
    workload: Workload, size: int, size_ref: int, t_ref: float, exponent: float
) -> Tuple[int, float, float]:
    """Measure at the candidate size and correct it until it lands in the window.

    Extrapolating from small probes is not enough on its own: the growth
    exponent is only locally constant, which leaves a pure extrapolation
    reading low at this distance. Measuring once at the candidate and refitting
    the exponent against that point closes the gap, because the fit is then
    anchored next to the target rather than a decade away.

    Args:
        workload: The workload being calibrated.
        size: Candidate size from the initial extrapolation.
        size_ref: Largest probe size.
        t_ref: Runtime at ``size_ref`` in seconds.
        exponent: Initial growth exponent.

    Returns:
        ``(size, measured_seconds, exponent)`` for the final candidate. The
        measurement corresponds to the returned size.
    """
    for round_index in range(1, REFINE_MAX_ROUNDS + 1):
        elapsed, _ = time_python(workload, size, reps=1)
        status = "in window" if TARGET_LOW_S <= elapsed <= TARGET_HIGH_S else "out of window"
        print(f"  refine round {round_index}: {workload.size_label}={size:>9,}"
              f"  ->  {elapsed:6.2f} s   ({status})")
        if TARGET_LOW_S <= elapsed <= TARGET_HIGH_S:
            return size, elapsed, exponent
        if size != size_ref:
            raw = math.log(elapsed / t_ref) / math.log(size / size_ref)
            exponent = min(max(raw, workload.exponent_min), workload.exponent_max)
            print(f"      refitted exponent from measured points: {exponent:.3f}")
        size_ref, t_ref = size, elapsed
        size = extrapolate_size(workload, size_ref, t_ref, exponent, TARGET_MID_S)
    return size, t_ref * (size / size_ref) ** exponent, exponent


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


def calibrate_workload(workload: Workload) -> Dict[str, Any]:
    """Calibrate one workload and return its configuration entry.

    Args:
        workload: The workload to calibrate.

    Returns:
        The configuration entry to store under this workload's key.
    """
    print()
    print(f"=== {workload.title} ===")
    print(f"  {workload.characterization}")
    print()

    samples = collect_probes(workload)
    size_ref, t_ref = samples[-1]

    exponent, clamped = fit_exponent(workload, samples)
    fitted_points = len([s for s in samples if s[1] >= FIT_MIN_SECONDS])
    print()
    print(f"  fitted exponent: {exponent:.3f}"
          + ("  (clamped; noisy probes)" if clamped else "")
          + f"   [nominal {workload.nominal_exponent}, fitted over "
            f"{fitted_points} points]")

    candidate = extrapolate_size(workload, size_ref, t_ref, exponent, TARGET_MID_S)
    print(f"  extrapolated {workload.size_label} : {candidate:,}")
    print()
    print("  Verifying the extrapolation at full size (this is the expensive part):")
    raw_size, measured, exponent = refine(workload, candidate, size_ref, t_ref, exponent)

    final_size, snapped, note = workload.snap(raw_size)
    predicted = (measured if final_size == raw_size
                 else measured * (final_size / raw_size) ** exponent)

    print()
    print(f"  calibrated {workload.size_label}   : {raw_size:,}  "
          f"(measured {measured:.1f} s)")
    if snapped:
        print(f"  snapped to     : {final_size:,}  ({note})")
    elif note:
        print(f"  {note}")
    print(f"  predicted pure-Python runtime: {predicted:.1f} s")

    entry: Dict[str, Any] = dict(workload.config_params(final_size))
    entry["calibrated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    entry["measured_python_seconds"] = round(predicted, 3)
    return entry


def load_existing_config() -> Dict[str, Any]:
    """Load ``config.json`` if present, migrating the pre-workload layout.

    The original single-workload file was ``{"n", "calibrated_on",
    "calibrated_at"}``. That N is preserved as the primes entry rather than
    discarded, so adding the second workload does not silently re-calibrate --
    and therefore does not change -- the already-reported primes result.

    Returns:
        The parsed configuration, in the current per-workload layout.
    """
    if not CONFIG_PATH.exists():
        return {"schema_version": CONFIG_SCHEMA_VERSION, "workloads": {}}
    config = json.loads(CONFIG_PATH.read_text())
    if "workloads" in config:
        config.setdefault("schema_version", CONFIG_SCHEMA_VERSION)
        return config

    migrated: Dict[str, Any] = {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "calibrated_on": config.get("calibrated_on", cpu_model()),
        "workloads": {},
    }
    if isinstance(config.get("n"), int):
        migrated["workloads"]["primes"] = {
            "n": config["n"],
            "calibrated_at": config.get("calibrated_at", "unknown"),
            "migrated_from_schema_version": 1,
        }
        print("Migrated the existing primes N from the pre-workload config layout.")
    return migrated


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument vector, or None to read ``sys.argv``.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workload", choices=[w.key for w in WORKLOADS] + ["all"],
                        default="all", help="which workload to calibrate")
    parser.add_argument("--force", action="store_true",
                        help="recalibrate even if the workload is already configured")
    parser.add_argument("--ensure", action="store_true",
                        help="exit quietly when every workload is already configured")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Calibrate the requested workloads and write ``config.json``.

    Args:
        argv: Argument vector, or None to read ``sys.argv``.

    Returns:
        Process exit code: 0 on success.
    """
    args = parse_args(argv)
    config = load_existing_config()
    entries: Dict[str, Any] = config.setdefault("workloads", {})

    selected = (WORKLOADS if args.workload == "all"
                else [workload_by_key(args.workload)])
    pending = [w for w in selected if args.force or w.key not in entries]

    if not pending:
        message = "config.json already covers every workload; nothing to calibrate."
        print(message if not args.ensure else f"{message} (--ensure)")
        return 0

    print("Calibrating pure-Python workload sizes for this machine")
    print(f"  target window : {TARGET_LOW_S:.0f}-{TARGET_HIGH_S:.0f} s "
          f"(aiming at {TARGET_MID_S:.1f} s)")
    print(f"  cpu           : {cpu_model()}")
    print(f"  python        : {platform.python_implementation()} "
          f"{platform.python_version()}")
    print(f"  to calibrate  : {', '.join(w.key for w in pending)}")

    for workload in pending:
        entries[workload.key] = calibrate_workload(workload)

    config["schema_version"] = CONFIG_SCHEMA_VERSION
    config["calibrated_on"] = cpu_model()
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n")
    print()
    print(f"Wrote {CONFIG_PATH.name}:")
    for key, entry in entries.items():
        params = {k: v for k, v in entry.items() if not k.startswith(("calibrated", "measured", "migrated"))}
        print(f"  {key:<12} {json.dumps(params)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
