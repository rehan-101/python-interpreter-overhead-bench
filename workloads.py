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
    """An untimed correctness check against a value fixed outside the run.

    Attributes:
        description: Human-readable name of the reference, e.g. ``pi(1,000,000)``.
        expected: The value both implementations must reproduce.
        run_python: Callable returning the pure-Python result.
        run_native: Callable returning the native result.
        params: Parameters of the reference case, for the JSON record.
    """

    description: str
    expected: int
    run_python: Callable[[], int]
    run_native: Callable[[], int]
    params: Dict[str, int]


def load_golden_values() -> Dict[str, Dict[str, int]]:
    """Load the committed golden reference values.

    Returns:
        The parsed contents of ``golden_values.json``.

    Raises:
        FileNotFoundError: If the golden file is missing from the checkout.
    """
    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(
            f"{GOLDEN_PATH.name} is missing; it is committed to the repository "
            "and is required to verify the Mandelbrot workload."
        )
    return json.loads(GOLDEN_PATH.read_text())


class Workload:
    """One benchmarked task: a Python implementation and its native twin.

    Attributes:
        key: Stable identifier used in ``config.json`` and ``results.json``.
        title: Display title for the report box.
        characterization: One-line summary of what bounds the task.
        characterization_short: Two-word form used in the summary table.
        algorithm: Description of the algorithm for the report.
        size_label: Name of the scalar knob calibration scales.
        nominal_exponent: Expected growth exponent of work vs the size knob.
        exponent_min: Lower clamp for a fitted exponent.
        exponent_max: Upper clamp for a fitted exponent.
        probe_start: Smallest size the calibrator probes.
        probe_max: Largest size the calibrator will probe.
    """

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
        """Store the workload's descriptive and calibration metadata.

        Args:
            key: Stable identifier.
            title: Display title.
            characterization: One-line bound summary.
            characterization_short: Two-word form used in the summary table.
            algorithm: Algorithm description.
            size_label: Name of the size knob.
            nominal_exponent: Expected growth exponent.
            exponent_min: Lower clamp for the fitted exponent.
            exponent_max: Upper clamp for the fitted exponent.
            probe_start: Smallest probe size.
            probe_max: Largest probe size.
            size_granularity: Calibrated sizes are rounded to a multiple of
                this, so a configured size reads as a deliberate choice rather
                than noise.
        """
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
        """Run the pure-Python implementation.

        Args:
            size: Value of the size knob.

        Returns:
            The workload's integer result.
        """
        raise NotImplementedError

    def run_native(self, size: int) -> int:
        """Run the native implementation.

        Args:
            size: Value of the size knob.

        Returns:
            The workload's integer result.
        """
        raise NotImplementedError

    # -- calibration hooks -------------------------------------------------

    def snap(self, size: int) -> Tuple[int, bool, str]:
        """Optionally adjust a calibrated size to a more verifiable value.

        Args:
            size: The calibrated size knob.

        Returns:
            ``(size, snapped, note)``.
        """
        return size, False, ""

    def config_params(self, size: int) -> Dict[str, int]:
        """Render the size knob as the parameters stored in ``config.json``.

        Args:
            size: Value of the size knob.

        Returns:
            Mapping of parameter names to values.
        """
        raise NotImplementedError

    def size_from_params(self, params: Dict[str, int]) -> int:
        """Recover the size knob from stored configuration parameters.

        Args:
            params: Mapping as produced by :meth:`config_params`.

        Returns:
            The size knob.
        """
        raise NotImplementedError

    def describe_params(self, size: int) -> str:
        """Describe the run parameters for a report row.

        Args:
            size: Value of the size knob.

        Returns:
            Human-readable parameter description.
        """
        raise NotImplementedError

    # -- correctness -------------------------------------------------------

    def validate_params(self, params: Dict[str, int]) -> None:
        """Check stored configuration against this build's fixed constants.

        Args:
            params: Mapping as produced by :meth:`config_params`.

        Raises:
            ValueError: If the stored configuration cannot be run as written.
        """
        return None

    def known_value(self, size: int) -> Optional[int]:
        """Return a published expected result for this size, if one exists.

        Args:
            size: Value of the size knob.

        Returns:
            The expected result, or None when nothing is published for it.
        """
        return None

    def anchor(self, size: int) -> Optional[Anchor]:
        """Return an untimed correctness anchor for this run, if needed.

        Args:
            size: Value of the size knob.

        Returns:
            An :class:`Anchor`, or None when the run is already checkable
            against a published value at its own size.
        """
        return None


class PrimesWorkload(Workload):
    """Prime counting below N by trial division: bound by integer division."""

    def __init__(self) -> None:
        """Configure the primes workload with its original constants."""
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
        """Count primes below ``size`` in pure Python.

        Args:
            size: Exclusive upper bound N.

        Returns:
            The number of primes below N.
        """
        return python_impl.count_primes(size)

    def run_native(self, size: int) -> int:
        """Count primes below ``size`` in the native extension.

        Args:
            size: Exclusive upper bound N.

        Returns:
            The number of primes below N.
        """
        return native_primes.count_primes(size)

    def snap(self, size: int) -> Tuple[int, bool, str]:
        """Snap N to the nearest pi(x) reference point if it is close enough.

        Args:
            size: The calibrated N.

        Returns:
            ``(size, snapped, note)``.
        """
        nearest = min(KNOWN_PI, key=lambda k: abs(k - size))
        if abs(nearest - size) <= SNAP_TOLERANCE * size:
            return nearest, True, (f"pi(N) = {KNOWN_PI[nearest]:,} is published, "
                                   f"within {int(SNAP_TOLERANCE * 100)}%")
        return size, False, (f"no pi(x) reference within {int(SNAP_TOLERANCE * 100)}%; "
                             "benchmark.py will anchor on pi(1,000,000) instead")

    def config_params(self, size: int) -> Dict[str, int]:
        """Store N.

        Args:
            size: The calibrated N.

        Returns:
            ``{"n": size}``.
        """
        return {"n": size}

    def size_from_params(self, params: Dict[str, int]) -> int:
        """Read N back from configuration.

        Args:
            params: Stored parameters.

        Returns:
            The configured N.
        """
        return int(params["n"])

    def describe_params(self, size: int) -> str:
        """Describe N for the report.

        Args:
            size: The configured N.

        Returns:
            Formatted parameter string.
        """
        return f"N = {size:,}"

    def known_value(self, size: int) -> Optional[int]:
        """Return the published pi(N) when N is tabulated.

        Args:
            size: The configured N.

        Returns:
            pi(N), or None.
        """
        return KNOWN_PI.get(size)

    def anchor(self, size: int) -> Optional[Anchor]:
        """Anchor on pi(10^6) when N itself is not tabulated.

        Args:
            size: The configured N.

        Returns:
            An anchor, or None if pi(N) is already published for this N.
        """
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
        """Configure the Mandelbrot workload.

        Total work is proportional to width^2 for a fixed ``max_iter``, so the
        nominal exponent is 2.0 and the clamp range brackets it loosely enough
        to absorb the mild drift caused by the escape-test early exit.
        """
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
        """Sum escape iterations over a ``size`` x ``size`` grid in Python.

        Args:
            size: Grid width W.

        Returns:
            Total iterations across the grid.
        """
        return mandelbrot_impl.mandelbrot_iterations(size, MANDELBROT_MAX_ITER)

    def run_native(self, size: int) -> int:
        """Sum escape iterations over a ``size`` x ``size`` grid natively.

        Args:
            size: Grid width W.

        Returns:
            Total iterations across the grid.
        """
        return native_primes.mandelbrot_iterations(size, MANDELBROT_MAX_ITER)

    def config_params(self, size: int) -> Dict[str, int]:
        """Store the grid width and the fixed iteration cap.

        Args:
            size: Grid width W.

        Returns:
            ``{"width": size, "max_iter": MANDELBROT_MAX_ITER}``.
        """
        return {"width": size, "max_iter": MANDELBROT_MAX_ITER}

    def size_from_params(self, params: Dict[str, int]) -> int:
        """Read the grid width back from configuration.

        Args:
            params: Stored parameters.

        Returns:
            The configured grid width.
        """
        return int(params["width"])

    def describe_params(self, size: int) -> str:
        """Describe the grid for the report.

        Args:
            size: Grid width W.

        Returns:
            Formatted parameter string.
        """
        points = size * size
        return (f"W = {size:,} ({points:,} points), max_iter = "
                f"{MANDELBROT_MAX_ITER}")

    def validate_params(self, params: Dict[str, int]) -> None:
        """Reject a configuration whose max_iter this build cannot honour.

        ``max_iter`` is fixed rather than calibrated, so a stored value that
        disagrees with the constant would silently benchmark something other
        than what ``config.json`` claims.

        Args:
            params: Stored parameters.

        Raises:
            ValueError: If the stored ``max_iter`` is not the fixed constant.
        """
        stored = int(params.get("max_iter", MANDELBROT_MAX_ITER))
        if stored != MANDELBROT_MAX_ITER:
            raise ValueError(
                f"config.json sets mandelbrot max_iter={stored}, but this build "
                f"is fixed at {MANDELBROT_MAX_ITER}. Re-run: "
                "python calibrate.py --workload mandelbrot --force"
            )

    def anchor(self, size: int) -> Optional[Anchor]:
        """Anchor on the committed golden value for the pinned small case.

        There is no published table for this quantity, so the repository pins a
        small reference case instead. It is always checked, regardless of the
        calibrated size, and always outside the timed section.

        Args:
            size: The configured grid width (unused; the anchor is fixed).

        Returns:
            The golden-value anchor.

        Raises:
            KeyError: If the golden file lacks the Mandelbrot entry.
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
    """Look up a workload by its identifier.

    Args:
        key: The workload key.

    Returns:
        The matching workload.

    Raises:
        KeyError: If no workload has that key.
    """
    for workload in WORKLOADS:
        if workload.key == key:
            return workload
    raise KeyError(f"unknown workload: {key}")
