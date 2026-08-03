"""Workload definitions shared by ``calibrate.py`` and ``benchmark.py``.

Each workload pairs a pure-Python implementation with its line-for-line native
transliteration, and carries the metadata both tools need: how its cost grows
with its size knob (so the calibrator can extrapolate), how to anchor its
correctness against a value fixed outside the timing path, and how to describe
itself in a report.

Adding this module is a pure refactor of harness code. The prime-counting
algorithm, its timing methodology and its reported results are unchanged: the
values below (the pi(x) table, the pi(10^6) anchor, the 20% snap tolerance, the
1.5 nominal exponent and the 50,000-point probe start) are exactly those the
primes benchmark already used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import mandelbrot_impl
import python_impl

ROOT = Path(__file__).resolve().parent
GOLDEN_PATH = ROOT / "golden_values.json"

try:
    import native_primes

    NATIVE_AVAILABLE = True
    NATIVE_IMPORT_ERROR: Optional[str] = None
except ImportError as exc:  # pragma: no cover - environment guard
    native_primes = None  # type: ignore[assignment]
    NATIVE_AVAILABLE = False
    NATIVE_IMPORT_ERROR = str(exc)

#: Published values of pi(x), used as an external correctness reference.
KNOWN_PI: Dict[int, int] = {
    1_000_000: 78_498,
    2_000_000: 148_933,
    5_000_000: 348_513,
    10_000_000: 664_579,
}

#: When the calibrated N has no published pi(N), both implementations are also
#: run at this anchor -- the cheapest tabulated reference point.
PI_ANCHOR_N = 1_000_000

#: Snap to a pi(x) reference point if it is within this fraction of N.
SNAP_TOLERANCE = 0.20

#: Mandelbrot has no published table to check against, so a small reference
#: case is pinned in the repository instead. These are its parameters; the
#: expected sum lives in golden_values.json.
MANDELBROT_GOLDEN_WIDTH = 64
MANDELBROT_GOLDEN_MAX_ITER = 100

#: max_iter is held fixed and only the grid width is scaled during calibration,
#: which keeps total work cleanly proportional to width^2.
MANDELBROT_MAX_ITER = 100


@dataclass(frozen=True)
class Anchor:
    """An untimed correctness check against a value fixed outside the run."""

    description: str
    expected: int
    run_python: Callable[[], int]
    run_native: Callable[[], int]
    params: Dict[str, int]


def load_golden_values() -> Dict[str, Dict[str, int]]:
    """Load the committed golden reference values from ``golden_values.json``."""
    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(
            f"{GOLDEN_PATH.name} is missing; it is committed to the repository "
            "and is required to verify the Mandelbrot workload."
        )
    return json.loads(GOLDEN_PATH.read_text())


class Workload:
    """One benchmarked task: a Python implementation and its native twin."""

    def __init__(
        self,
        key: str,
        title: str,
        characterization: str,
        characterization_short: str,
        algorithm: str,
        size_label: str,
        nominal_exponent: float,
        exponent_min: float,
        exponent_max: float,
        probe_start: int,
        probe_max: int,
        size_granularity: int,
    ) -> None:
        # size_granularity: calibrated sizes are rounded to a multiple of this,
        # so a configured size reads as a deliberate choice rather than noise.
        self.key = key
        self.title = title
        self.characterization = characterization
        self.characterization_short = characterization_short
        self.algorithm = algorithm
        self.size_label = size_label
        self.nominal_exponent = nominal_exponent
        self.exponent_min = exponent_min
        self.exponent_max = exponent_max
        self.probe_start = probe_start
        self.probe_max = probe_max
        self.size_granularity = size_granularity

    # -- execution ---------------------------------------------------------

    def run_python(self, size: int) -> int:
        """Run the pure-Python implementation at ``size``."""
        raise NotImplementedError

    def run_native(self, size: int) -> int:
        """Run the native implementation at ``size``."""
        raise NotImplementedError

    # -- calibration hooks -------------------------------------------------

    def snap(self, size: int) -> Tuple[int, bool, str]:
        """Optionally adjust a calibrated size to a more verifiable value.

        Returns ``(size, snapped, note)``.
        """
        return size, False, ""

    def config_params(self, size: int) -> Dict[str, int]:
        """Render the size knob as the parameters stored in ``config.json``."""
        raise NotImplementedError

    def size_from_params(self, params: Dict[str, int]) -> int:
        """Recover the size knob from parameters produced by :meth:`config_params`."""
        raise NotImplementedError

    def describe_params(self, size: int) -> str:
        """Describe the run parameters for a report row."""
        raise NotImplementedError

    # -- correctness -------------------------------------------------------

    def validate_params(self, params: Dict[str, int]) -> None:
        """Raise ``ValueError`` if stored configuration cannot be run as written."""
        return None

    def known_value(self, size: int) -> Optional[int]:
        """Return a published expected result for this size, or None."""
        return None

    def anchor(self, size: int) -> Optional[Anchor]:
        """Return an untimed correctness anchor for this run, if needed."""
        return None


class PrimesWorkload(Workload):
    """Prime counting below N by trial division: bound by integer division."""

    def __init__(self) -> None:
        super().__init__(
            key="primes",
            title="PRIME COUNTING BY TRIAL DIVISION",
            characterization="division-bound (64-bit integer DIV latency)",
            characterization_short="division-bound",
            algorithm=("count primes below N by trial division (odd divisors, "
                       "early exit) - identical code path on both sides"),
            size_label="N",
            nominal_exponent=1.5,
            exponent_min=1.30,
            exponent_max=1.70,
            probe_start=50_000,
            probe_max=4_000_000,
            # Unchanged from the single-workload version: the primes
            # calibrator has always rounded to the nearest thousand.
            size_granularity=1_000,
        )

    def run_python(self, size: int) -> int:
        return python_impl.count_primes(size)

    def run_native(self, size: int) -> int:
        return native_primes.count_primes(size)

    def snap(self, size: int) -> Tuple[int, bool, str]:
        nearest = min(KNOWN_PI, key=lambda k: abs(k - size))
        if abs(nearest - size) <= SNAP_TOLERANCE * size:
            return nearest, True, (f"pi(N) = {KNOWN_PI[nearest]:,} is published, "
                                   f"within {int(SNAP_TOLERANCE * 100)}%")
        return size, False, (f"no pi(x) reference within {int(SNAP_TOLERANCE * 100)}%; "
                             "benchmark.py will anchor on pi(1,000,000) instead")

    def config_params(self, size: int) -> Dict[str, int]:
        return {"n": size}

    def size_from_params(self, params: Dict[str, int]) -> int:
        return int(params["n"])

    def describe_params(self, size: int) -> str:
        return f"N = {size:,}"

    def known_value(self, size: int) -> Optional[int]:
        return KNOWN_PI.get(size)

    def anchor(self, size: int) -> Optional[Anchor]:
        """Anchor on pi(10^6) when N itself is not tabulated."""
        if size in KNOWN_PI:
            return None
        return Anchor(
            description=f"pi({PI_ANCHOR_N:,})",
            expected=KNOWN_PI[PI_ANCHOR_N],
            run_python=lambda: python_impl.count_primes(PI_ANCHOR_N),
            run_native=lambda: native_primes.count_primes(PI_ANCHOR_N),
            params={"n": PI_ANCHOR_N},
        )


class MandelbrotWorkload(Workload):
    """Mandelbrot escape-time counting: bound by cheap float multiply/add."""

    def __init__(self) -> None:
        # Total work is proportional to width^2 for a fixed max_iter, so the
        # nominal exponent is 2.0; the clamp range brackets it loosely enough
        # to absorb the mild drift caused by the escape-test early exit.
        super().__init__(
            key="mandelbrot",
            title="MANDELBROT ESCAPE-TIME COUNTING",
            characterization="compute-bound (cheap f64 multiply/add per step)",
            characterization_short="compute-bound",
            algorithm=("sum escape iterations over a W x W grid, |z|^2 > 4.0, "
                       "explicit float pairs - identical code path on both sides"),
            size_label="W",
            nominal_exponent=2.0,
            exponent_min=1.80,
            exponent_max=2.20,
            probe_start=200,
            probe_max=8_000,
            size_granularity=10,
        )

    def run_python(self, size: int) -> int:
        return mandelbrot_impl.mandelbrot_iterations(size, MANDELBROT_MAX_ITER)

    def run_native(self, size: int) -> int:
        return native_primes.mandelbrot_iterations(size, MANDELBROT_MAX_ITER)

    def config_params(self, size: int) -> Dict[str, int]:
        return {"width": size, "max_iter": MANDELBROT_MAX_ITER}

    def size_from_params(self, params: Dict[str, int]) -> int:
        return int(params["width"])

    def describe_params(self, size: int) -> str:
        points = size * size
        return (f"W = {size:,} ({points:,} points), max_iter = "
                f"{MANDELBROT_MAX_ITER}")

    def validate_params(self, params: Dict[str, int]) -> None:
        # max_iter is fixed rather than calibrated, so a stored value that
        # disagrees with the constant would silently benchmark something
        # other than what config.json claims.
        stored = int(params.get("max_iter", MANDELBROT_MAX_ITER))
        if stored != MANDELBROT_MAX_ITER:
            raise ValueError(
                f"config.json sets mandelbrot max_iter={stored}, but this build "
                f"is fixed at {MANDELBROT_MAX_ITER}. Re-run: "
                "python calibrate.py --workload mandelbrot --force"
            )

    def anchor(self, size: int) -> Optional[Anchor]:
        """Anchor on the committed golden value for the pinned small case.

        There is no published table for this quantity, so the repository pins
        a small reference case instead. Always checked, regardless of the
        calibrated size, and always outside the timed section.
        """
        golden = load_golden_values()["mandelbrot"]
        width = int(golden["width"])
        max_iter = int(golden["max_iter"])
        return Anchor(
            description=f"golden W={width}, max_iter={max_iter}",
            expected=int(golden["total_iterations"]),
            run_python=lambda: mandelbrot_impl.mandelbrot_iterations(width, max_iter),
            run_native=lambda: native_primes.mandelbrot_iterations(width, max_iter),
            params={"width": width, "max_iter": max_iter},
        )


#: The workloads in the order they are calibrated and benchmarked. They are run
#: one after another, never interleaved with each other.
WORKLOADS: List[Workload] = [PrimesWorkload(), MandelbrotWorkload()]


def workload_by_key(key: str) -> Workload:
    """Look up a workload by its identifier, raising ``KeyError`` if unknown."""
    for workload in WORKLOADS:
        if workload.key == key:
            return workload
    raise KeyError(f"unknown workload: {key}")
