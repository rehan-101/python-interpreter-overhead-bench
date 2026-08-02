#!/usr/bin/env python3
"""Benchmark harness: pure Python vs native (Rust/PyO3) on two CPU-bound tasks.

Each workload defined in ``workloads.py`` is measured the same way: the same
algorithm implemented twice -- once in pure Python, once in Rust -- at the size
chosen by ``calibrate.py``. Correctness is asserted before any timing is
reported: the two implementations must agree with each other, and must agree
with a value fixed outside the timing path (a published pi(x) for primes, a
committed golden value for Mandelbrot).

Timing policy, unchanged from the single-workload version: ``time.perf_counter``
exclusively, 3 timed runs of pure Python and 7 of the native extension per
workload, headline figure is the *median* of each, min and max always printed
alongside. Runs within a workload are interleaved so interference cannot land
on one implementation only; the two workloads are run one after another and are
never interleaved with each other.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import textwrap
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import workloads as workloads_module
from workloads import WORKLOADS, Anchor, Workload

if not workloads_module.NATIVE_AVAILABLE:  # pragma: no cover - environment guard
    sys.stderr.write(
        f"error: the native extension is not importable "
        f"({workloads_module.NATIVE_IMPORT_ERROR}).\n"
        "       Build it first:  make setup\n"
    )
    raise SystemExit(2)

native_primes = workloads_module.native_primes

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
RESULTS_DIR = ROOT / "results"

RESULTS_SCHEMA_VERSION = 2

PYTHON_REPS = 3
NATIVE_REPS = 7

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
INNER = 74  # printable columns between the box borders

#: A phase whose slowest run exceeds its fastest by more than this was
#: competing with something else on the machine, and the run should be repeated
#: on an idle system before the number is quoted.
SPREAD_WARN_RATIO = 1.10


# --------------------------------------------------------------------------
# terminal styling
# --------------------------------------------------------------------------

class Style:
    """256-color-safe ANSI styling that degrades to plain text.

    Color is emitted only when stdout is a TTY, ``NO_COLOR`` is unset and
    ``TERM`` is not ``dumb``. Setting ``FORCE_COLOR`` overrides the TTY test
    (useful when piping the output into a file for a screenshot).
    """

    def __init__(self, enabled: bool) -> None:
        """Initialise the palette.

        Args:
            enabled: Whether ANSI sequences should be emitted at all.
        """
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        """Wrap ``text`` in an SGR sequence when styling is enabled.

        Args:
            code: The SGR parameter string, e.g. ``"1;38;5;45"``.
            text: The text to wrap.

        Returns:
            The styled string, or ``text`` unchanged when disabled.
        """
        return f"\x1b[{code}m{text}\x1b[0m" if self.enabled else text

    def bold(self, text: str) -> str:
        """Render ``text`` bold.

        Args:
            text: Input text.

        Returns:
            Styled text.
        """
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        """Render ``text`` dim.

        Args:
            text: Input text.

        Returns:
            Styled text.
        """
        return self._wrap("2", text)

    def fg(self, color: int, text: str, bold: bool = False) -> str:
        """Render ``text`` in a 256-color foreground.

        Args:
            color: xterm-256 color index.
            text: Input text.
            bold: Whether to also embolden.

        Returns:
            Styled text.
        """
        return self._wrap(f"{'1;' if bold else ''}38;5;{color}", text)

    def banner(self, text: str) -> str:
        """Render ``text`` as high-contrast reversed video.

        Args:
            text: Input text.

        Returns:
            Styled text.
        """
        return self._wrap("1;38;5;231;48;5;22", text)


def visible_len(text: str) -> int:
    """Length of ``text`` ignoring ANSI escape sequences.

    Args:
        text: Possibly styled text.

    Returns:
        Number of printable columns.
    """
    return len(ANSI_RE.sub("", text))


# --------------------------------------------------------------------------
# progress indicator
# --------------------------------------------------------------------------

class Progress:
    """Live progress line so a 40 s run does not look like a hung terminal.

    A daemon thread repaints an elapsed-time counter every 0.5 s. It wakes
    twice a second and does almost nothing, so its effect on the timed Python
    run (two GIL handoffs per second against a multi-second workload) is far
    below measurement noise; during native runs the GIL is released anyway. On
    a non-TTY stdout it degrades to one line before and after each run.
    """

    FRAMES = "-\\|/"

    def __init__(self, label: str, interactive: bool, expected_s: Optional[float] = None) -> None:
        """Configure the indicator.

        Args:
            label: Short description of the running work.
            interactive: Whether stdout can be repainted with ``\\r``.
            expected_s: Optional expected duration, shown as context.
        """
        self.label = label
        self.interactive = interactive
        self.expected_s = expected_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start = 0.0

    def _run(self) -> None:
        """Repaint the progress line until stopped."""
        i = 0
        while not self._stop.wait(0.5):
            elapsed = time.perf_counter() - self._start
            hint = ""
            if self.expected_s:
                pct = min(99, int(100 * elapsed / self.expected_s))
                hint = f"  ~{pct:2d}%"
            sys.stdout.write(
                f"\r  {self.FRAMES[i % len(self.FRAMES)]} {self.label}  "
                f"{elapsed:6.1f} s{hint}   "
            )
            sys.stdout.flush()
            i += 1

    def __enter__(self) -> "Progress":
        """Start the indicator.

        Returns:
            This instance.
        """
        self._start = time.perf_counter()
        if self.interactive:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        else:
            sys.stdout.write(f"  {self.label} ... ")
            sys.stdout.flush()
        return self

    def __exit__(self, *exc: Any) -> None:
        """Stop the indicator and clear the line."""
        elapsed = time.perf_counter() - self._start
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            sys.stdout.write("\r" + " " * 60 + "\r")
        else:
            sys.stdout.write(f"{elapsed:.3f} s\n")
        sys.stdout.flush()


# --------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------

def time_call(fn: Callable[[int], int], size: int) -> Tuple[float, int]:
    """Time a single call with ``time.perf_counter``.

    Args:
        fn: Callable taking the size knob and returning the workload's result.
        size: Value of the size knob.

    Returns:
        ``(elapsed_seconds, returned_value)``.
    """
    start = time.perf_counter()
    value = fn(size)
    return time.perf_counter() - start, value


def interleaved_schedule(py_reps: int, native_reps: int) -> List[str]:
    """Order the runs so both implementations are spread over the whole session.

    Running one implementation to completion and then the other makes the
    measurement vulnerable to anything that changes during the session -- on an
    SMT machine, a background process sharing a physical core costs ~20% and
    would land entirely on whichever side happened to be running. Interleaving
    distributes such interference across both sides instead of biasing one.

    Args:
        py_reps: Number of pure-Python repetitions.
        native_reps: Number of native repetitions.

    Returns:
        A list of ``"python"`` / ``"native"`` labels in execution order.
    """
    total = py_reps + native_reps
    schedule: List[str] = []
    py_done = native_done = 0
    for slot in range(total):
        py_target = (slot + 1) * py_reps / total
        if py_done < py_target and py_done < py_reps:
            schedule.append("python")
            py_done += 1
        elif native_done < native_reps:
            schedule.append("native")
            native_done += 1
        else:
            schedule.append("python")
            py_done += 1
    return schedule


def load_average() -> Optional[float]:
    """Return the 1-minute load average, if the platform exposes one.

    Returns:
        The load average, or None.
    """
    try:
        return os.getloadavg()[0]
    except (OSError, AttributeError):
        return None


def run_interleaved(
    workload: Workload, size: int, interactive: bool
) -> Tuple[List[float], List[int], List[float], List[int], List[Dict[str, Any]]]:
    """Execute the interleaved measurement schedule for one workload.

    Args:
        workload: The workload to measure.
        size: Value of the workload's size knob.
        interactive: Whether the terminal supports a live progress line.

    Returns:
        ``(py_timings, py_values, native_timings, native_values, run_log)``,
        where ``run_log`` records every run in execution order.
    """
    implementations: Dict[str, Callable[[int], int]] = {
        "python": workload.run_python,
        "native": workload.run_native,
    }
    totals = {"python": PYTHON_REPS, "native": NATIVE_REPS}
    timings: Dict[str, List[float]] = {"python": [], "native": []}
    values: Dict[str, List[int]] = {"python": [], "native": []}
    run_log: List[Dict[str, Any]] = []
    expected: Dict[str, Optional[float]] = {"python": None, "native": None}

    for position, name in enumerate(interleaved_schedule(PYTHON_REPS, NATIVE_REPS), 1):
        done = len(timings[name]) + 1
        label = f"{'pure Python' if name == 'python' else 'native'} run {done}/{totals[name]}"
        load_before = load_average()
        with Progress(label, interactive, expected[name]):
            elapsed, value = time_call(implementations[name], size)
        timings[name].append(elapsed)
        values[name].append(value)
        expected[name] = expected[name] or elapsed
        run_log.append({
            "position": position,
            "implementation": name,
            "repetition": done,
            "seconds": elapsed,
            "value": value,
            "loadavg_1min_before": load_before,
        })

    return (timings["python"], values["python"],
            timings["native"], values["native"], run_log)


def run_anchor(anchor: Anchor, interactive: bool) -> Dict[str, Any]:
    """Verify both implementations against a value fixed outside the run.

    This runs outside the timed section and its duration is deliberately not
    reported anywhere.

    Args:
        anchor: The anchor to check.
        interactive: Whether the terminal supports a live progress line.

    Returns:
        Mapping describing the anchor check and whether it passed.
    """
    with Progress(f"verifying against {anchor.description}", interactive):
        python_value = anchor.run_python()
        native_value = anchor.run_native()
    return {
        "description": anchor.description,
        "params": anchor.params,
        "expected": anchor.expected,
        "python_value": python_value,
        "native_value": native_value,
        "ok": python_value == anchor.expected and native_value == anchor.expected,
    }


def summarize(timings: Sequence[float]) -> Dict[str, float]:
    """Summarise a series of timings.

    Args:
        timings: Measured durations in seconds.

    Returns:
        Mapping with median, min, max, mean and the max/min spread.
    """
    return {
        "median": statistics.median(timings),
        "min": min(timings),
        "max": max(timings),
        "mean": statistics.fmean(timings),
        "spread_max_over_min": max(timings) / min(timings),
    }


# --------------------------------------------------------------------------
# machine and build metadata
# --------------------------------------------------------------------------

def _read(path: str) -> Optional[str]:
    """Read a small text file, returning None if unavailable.

    Args:
        path: Filesystem path.

    Returns:
        Stripped file contents, or None.
    """
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _command(args: Sequence[str]) -> Optional[str]:
    """Run a command and return its first line of output.

    Args:
        args: Argument vector.

    Returns:
        First stdout line, or None if the command is missing or fails.
    """
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=15, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip().splitlines()[0] if out.stdout.strip() else None


def cpu_model() -> str:
    """Return the CPU model name.

    Returns:
        Model string, or a platform fallback.
    """
    info = _read("/proc/cpuinfo")
    if info:
        match = re.search(r"^model name\s*:\s*(.+)$", info, re.M)
        if match:
            return match.group(1).strip()
    if platform.system() == "Darwin":
        brand = _command(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            return brand
    return platform.processor() or platform.machine() or "unknown"


def core_counts() -> Tuple[Optional[int], Optional[int]]:
    """Return physical and logical core counts.

    Returns:
        ``(physical, logical)``; either may be None if undeterminable.
    """
    logical = os.cpu_count()
    physical: Optional[int] = None
    info = _read("/proc/cpuinfo")
    if info:
        pairs = set()
        phys_id = core_id = None
        for line in info.splitlines():
            if line.startswith("physical id"):
                phys_id = line.split(":", 1)[1].strip()
            elif line.startswith("core id"):
                core_id = line.split(":", 1)[1].strip()
            elif not line.strip():
                if phys_id is not None and core_id is not None:
                    pairs.add((phys_id, core_id))
                phys_id = core_id = None
        if phys_id is not None and core_id is not None:
            pairs.add((phys_id, core_id))
        if pairs:
            physical = len(pairs)
    elif platform.system() == "Darwin":
        value = _command(["sysctl", "-n", "hw.physicalcpu"])
        physical = int(value) if value and value.isdigit() else None
    return physical, logical


def os_description() -> str:
    """Return an OS name and version string.

    Returns:
        Human-readable OS description.
    """
    system = platform.system()
    if system == "Linux":
        try:
            pretty = platform.freedesktop_os_release().get("PRETTY_NAME")
        except (OSError, AttributeError):
            pretty = None
        return f"{pretty or 'Linux'} (kernel {platform.release()})"
    if system == "Darwin":
        return f"macOS {platform.mac_ver()[0]} (Darwin {platform.release()})"
    return f"{system} {platform.release()}"


def cpu_frequency_policy() -> Dict[str, Optional[str]]:
    """Return CPU frequency scaling context, if the kernel exposes it.

    Returns:
        Mapping with ``governor`` and ``max_mhz`` (either may be None).
    """
    governor = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    max_khz = _read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
    max_mhz = f"{int(max_khz) / 1000:.0f}" if max_khz and max_khz.isdigit() else None
    return {"governor": governor, "max_mhz": max_mhz}


def git_commit() -> Optional[str]:
    """Return the current git commit hash, if this is a git checkout.

    Returns:
        Full commit SHA, or None.
    """
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def machine_info() -> Dict[str, Any]:
    """Collect machine and toolchain metadata for the report.

    Returns:
        Mapping of provenance fields.
    """
    physical, logical = core_counts()
    return {
        "cpu_model": cpu_model(),
        "cores_physical": physical,
        "cores_logical": logical,
        "cpu_freq": cpu_frequency_policy(),
        "os": os_description(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_compiler": platform.python_compiler(),
        "python_executable": sys.executable,
        "rustc_version": _command(["rustc", "--version"]),
        "cargo_version": _command(["cargo", "--version"]),
        "git_commit": git_commit(),
    }


# --------------------------------------------------------------------------
# native build introspection: did the compiler actually vectorize?
# --------------------------------------------------------------------------

#: Packed (SIMD) double-precision arithmetic. Their presence is what "the
#: compiler auto-vectorized this loop" actually looks like in the binary.
PACKED_DOUBLE_RE = re.compile(r"^v?(mul|add|sub|div)pd$|^vfmadd[0-9]*pd$")

#: Scalar double-precision arithmetic: one lane at a time, not vectorized.
SCALAR_DOUBLE_RE = re.compile(r"^v?(mul|add|sub|div)sd$")

#: Hardware integer division. `divsd` is float and does not match.
INTEGER_DIV_RE = re.compile(r"^i?div[qlwb]?$")


def native_library_path() -> Optional[Path]:
    """Locate the compiled extension module on disk.

    Returns:
        Path to the shared object, or None if it cannot be found.
    """
    module_file = getattr(native_primes, "__file__", None)
    if not module_file:
        return None
    path = Path(module_file)
    if path.suffix in {".so", ".pyd", ".dylib"}:
        return path
    for pattern in ("*.so", "*.pyd", "*.dylib"):
        candidates = sorted(path.parent.glob(pattern))
        if candidates:
            return candidates[0]
    return None


def scan_instruction_mix() -> Dict[str, Any]:
    """Disassemble the extension and classify its hot kernels.

    Fat LTO inlines both kernels into their PyO3 trampolines, so the original
    function symbols are gone from the binary. The kernels are therefore
    identified by instruction mix rather than by name: the function with the
    most scalar/packed double-precision arithmetic is the Mandelbrot kernel,
    and the one with hardware integer division is the trial-division kernel.
    This is a heuristic, and it is reported as one -- but it answers the
    question that matters directly from the shipped binary: are there packed
    SIMD instructions in the float kernel, or not?

    Returns:
        Mapping describing what was found, including an ``available`` flag.
    """
    library = native_library_path()
    if library is None:
        return {"available": False, "reason": "compiled extension not found on disk"}
    objdump = shutil.which("objdump")
    if objdump is None:
        return {"available": False, "reason": "objdump not installed (binutils)"}

    try:
        out = subprocess.run(
            [objdump, "-d", "--no-show-raw-insn", str(library)],
            capture_output=True, text=True, timeout=180, check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "reason": f"objdump failed: {exc}"}

    counts: Dict[str, Dict[str, int]] = {}
    current = ""
    label_re = re.compile(r"^[0-9a-f]+ <(.+)>:$")
    for line in out.stdout.splitlines():
        label = label_re.match(line)
        if label:
            current = label.group(1)
            continue
        if not current or "\t" not in line:
            continue
        mnemonic = line.split("\t")[-1].split()[0] if line.split("\t")[-1].strip() else ""
        if not mnemonic:
            continue
        bucket = counts.setdefault(
            current, {"packed_double": 0, "scalar_double": 0, "integer_div": 0})
        if PACKED_DOUBLE_RE.match(mnemonic):
            bucket["packed_double"] += 1
        elif SCALAR_DOUBLE_RE.match(mnemonic):
            bucket["scalar_double"] += 1
        elif INTEGER_DIV_RE.match(mnemonic):
            bucket["integer_div"] += 1

    # Both kernels are reachable only through PyO3's entry points and are
    # inlined into them, so restrict the search there. Without this, unrelated
    # integer division inside the Rust standard library's own machinery (the
    # backtrace and demangling code linked into every extension) outranks the
    # trial-division kernel and gets misreported as it.
    candidates = {sym: mix for sym, mix in counts.items()
                  if "pyo3" in sym.lower() or "trampoline" in sym.lower()}

    def pick(metric: str) -> Optional[Dict[str, Any]]:
        """Return the PyO3 entry point with the highest count of ``metric``.

        Args:
            metric: Key to maximise.

        Returns:
            A record for the winning function, or None if none contain it.
        """
        best = max(candidates.items(), key=lambda kv: kv[1][metric], default=None)
        if best is None or best[1][metric] == 0:
            return None
        symbol, mix = best
        return {"symbol": symbol[:80], **mix}

    float_kernel = pick("scalar_double")
    div_kernel = pick("integer_div")
    packed_total = sum(mix["packed_double"] for mix in counts.values())

    return {
        "available": True,
        "library": str(library),
        "method": ("heuristic: kernels are inlined into PyO3 trampolines by fat "
                   "LTO, so they are identified by instruction mix, not symbol name"),
        "float_kernel": float_kernel,
        "division_kernel": div_kernel,
        "packed_double_instructions_in_module": packed_total,
        "float_kernel_vectorized": bool(float_kernel and float_kernel["packed_double"] > 0),
    }


def native_build_info() -> Dict[str, Any]:
    """Collect what the extension was compiled with and what it compiled to.

    Returns:
        Mapping with the compile-time target features and a disassembly scan.
    """
    try:
        features = dict(native_primes.build_info())
    except (AttributeError, TypeError) as exc:  # pragma: no cover - old build
        features = {"error": f"build_info() unavailable: {exc}"}
    return {
        "target_features": features,
        "rustflags_env": os.environ.get("RUSTFLAGS"),
        "instruction_mix": scan_instruction_mix(),
    }


def vectorization_verdict(build: Dict[str, Any]) -> Tuple[str, str]:
    """Summarise the auto-vectorization finding for display.

    Args:
        build: Mapping as returned by :func:`native_build_info`.

    Returns:
        ``(verdict, detail)`` -- a short verdict and a one-line explanation.
    """
    mix = build.get("instruction_mix", {})
    if not mix.get("available"):
        return "unknown", str(mix.get("reason", "disassembly unavailable"))
    features = build.get("target_features", {})
    allowed = [name for name in ("sse2", "sse4.2", "avx", "avx2", "fma")
               if features.get(name)]
    kernel = mix.get("float_kernel") or {}
    if mix.get("float_kernel_vectorized"):
        return "yes", (f"{kernel.get('packed_double', 0)} packed-double instructions "
                       f"in the float kernel; target enables {', '.join(allowed)}")
    return "no", (f"0 packed-double vs {kernel.get('scalar_double', 0)} scalar-double "
                  f"in the float kernel; target enables {', '.join(allowed) or 'nothing'}")


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------

def box_top(style: Style) -> str:
    """Return the top border of a report box.

    Args:
        style: Active style.

    Returns:
        Rendered line.
    """
    return style.fg(240, "┌" + "─" * (INNER + 2) + "┐")


def box_bottom(style: Style) -> str:
    """Return the bottom border of a report box.

    Args:
        style: Active style.

    Returns:
        Rendered line.
    """
    return style.fg(240, "└" + "─" * (INNER + 2) + "┘")


def box_rule(style: Style) -> str:
    """Return an internal horizontal rule.

    Args:
        style: Active style.

    Returns:
        Rendered line.
    """
    return style.fg(240, "├" + "─" * (INNER + 2) + "┤")


def box_row(style: Style, content: str = "") -> str:
    """Return one padded row of a report box.

    Content wider than the box is truncated rather than allowed to break the
    border, which can only happen for unstyled text (styled values are short
    by construction).

    Args:
        style: Active style.
        content: Possibly styled row content.

    Returns:
        Rendered line, padded or truncated to the box width.
    """
    if visible_len(content) > INNER and not ANSI_RE.search(content):
        content = content[:INNER - 1] + "…"
    pad = INNER - visible_len(content)
    bar = style.fg(240, "│")
    return f"{bar} {content}{' ' * max(0, pad)} {bar}"


def box_banner(style: Style, content: str) -> str:
    """Return a full-width, high-contrast banner row.

    Args:
        style: Active style.
        content: Plain (unstyled) content, centred within the box.

    Returns:
        Rendered line.
    """
    bar = style.fg(240, "│")
    return f"{bar}{style.banner(content.center(INNER + 2))}{bar}"


def section(style: Style, title: str) -> str:
    """Return a section heading row.

    Args:
        style: Active style.
        title: Heading text.

    Returns:
        Rendered line.
    """
    return box_row(style, style.fg(45, title.upper(), bold=True))


def field(style: Style, key: str, value: str, key_width: int = 25) -> str:
    """Return a ``key: value`` row, wrapping the value if it is too wide.

    Wrapping is applied only to unstyled values; styled ones are short status
    words that always fit, and rewrapping them would split escape sequences.

    Args:
        style: Active style.
        key: Field label.
        value: Field value.
        key_width: Column width reserved for the label.

    Returns:
        One or more rendered lines separated by newlines.
    """
    label = key.ljust(key_width) if len(key) < key_width else key + " "
    avail = INNER - 2 - len(label)
    if visible_len(value) > avail and not ANSI_RE.search(value):
        chunks = textwrap.wrap(value, avail) or [""]
    else:
        chunks = [value]
    rows = [box_row(style, f"  {style.dim(label)}{chunks[0]}")]
    rows += [box_row(style, f"  {' ' * len(label)}{chunk}") for chunk in chunks[1:]]
    return "\n".join(rows)


def fmt_seconds(value: float) -> str:
    """Format a duration with a fixed number of significant digits.

    Args:
        value: Duration in seconds.

    Returns:
        Formatted string with unit.
    """
    if value >= 1.0:
        return f"{value:.3f} s"
    return f"{value * 1000:.2f} ms"


def spread_note(style: Style, ratio: float) -> str:
    """Render a run-to-run spread with a quality verdict.

    Args:
        style: Active style.
        ratio: Slowest run divided by fastest run.

    Returns:
        Styled string stating the ratio and whether it is acceptable.
    """
    if ratio <= SPREAD_WARN_RATIO:
        return f"{ratio:.3f}x  " + style.fg(46, "(quiet machine)")
    return f"{ratio:.3f}x  " + style.fg(214, "(NOISY - see note below)")


def render_workload_report(style: Style, entry: Dict[str, Any], machine: Dict[str, Any]) -> str:
    """Render the boxed report for one workload.

    Args:
        style: Active style.
        entry: One workload's results mapping.
        machine: Machine metadata mapping.

    Returns:
        The complete multi-line report.
    """
    corr = entry["correctness"]
    py = entry["python"]["summary"]
    nat = entry["native"]["summary"]
    ok_mark = (style.fg(46, "PASS", bold=True) if corr["all_ok"]
               else style.fg(196, "FAIL", bold=True))

    lines: List[str] = [
        box_top(style),
        box_row(style, style.bold(f"  {entry['title']}")),
        box_row(style, style.dim(f"  {entry['characterization']}")),
        box_rule(style),
        section(style, "workload"),
        field(style, "algorithm", entry["algorithm"]),
        field(style, "parameters", entry["parameters_description"]),
        field(style, "threading", "single-threaded on both sides; no SIMD intrinsics, "
                                  "no rayon"),
        field(style, "repetitions", f"{PYTHON_REPS}x pure Python, {NATIVE_REPS}x native, "
                                    f"interleaved (+1 discarded native warm-up)"),
        box_rule(style),
        section(style, "correctness"),
        field(style, "pure Python result", f"{corr['python_value']:,}"),
        field(style, "native result", f"{corr['native_value']:,}"),
        field(style, "implementations agree",
              style.fg(46, "yes") if corr["values_match"] else style.fg(196, "NO")),
    ]

    if corr["known_value"] is not None:
        lines.append(field(style, "published reference", f"{corr['known_value']:,}"))
        lines.append(field(
            style, "matches published",
            style.fg(46, "yes") if corr["matches_known_value"] else style.fg(196, "NO")))
    else:
        anchor = corr["anchor"]
        if anchor is not None:
            lines.append(field(style, "anchor check (untimed)",
                               f"{anchor['description']} = {anchor['expected']:,}"))
            lines.append(field(
                style, "  reproduced by both",
                style.fg(46, "yes") if anchor["ok"] else style.fg(196, "NO")))
    lines.append(field(style, "verification", ok_mark))

    lines += [
        box_rule(style),
        section(style, "pure python  (stdlib only)"),
        field(style, "median", style.fg(214, fmt_seconds(py["median"]), bold=True)),
        field(style, "min / max", f"{fmt_seconds(py['min'])}  /  {fmt_seconds(py['max'])}"),
        field(style, "spread (max/min)", spread_note(style, py["spread_max_over_min"])),
        field(style, "all runs", "  ".join(fmt_seconds(t) for t in entry["python"]["timings"])),
        box_rule(style),
        section(style, "native extension  (rust + pyo3, release)"),
        field(style, "median", style.fg(51, fmt_seconds(nat["median"]), bold=True)),
        field(style, "min / max", f"{fmt_seconds(nat['min'])}  /  {fmt_seconds(nat['max'])}"),
        field(style, "spread (max/min)", spread_note(style, nat["spread_max_over_min"])),
        field(style, "all runs", "  ".join(fmt_seconds(t) for t in entry["native"]["timings"])),
        box_rule(style),
        box_banner(style, ""),
        box_banner(style, f"NATIVE IS {entry['speedup_median_over_median']:.1f}x FASTER"),
        box_banner(style, "median pure Python / median native"),
        box_banner(style, ""),
        box_rule(style),
    ]

    noisy = max(py["spread_max_over_min"], nat["spread_max_over_min"]) > SPREAD_WARN_RATIO
    if noisy:
        lines += [
            box_row(style, style.fg(214, "  NOTE: run-to-run spread exceeded "
                                         f"{SPREAD_WARN_RATIO:.2f}x.", bold=True)),
            box_row(style, style.dim("  Something else was using the machine. The runs are "
                                     "interleaved, so this")),
            box_row(style, style.dim("  does not systematically favour either side, but is "
                                     "less precise")),
            box_row(style, style.dim("  than it looks. Re-run on an idle system before "
                                     "quoting the figure.")),
            box_rule(style),
        ]

    lines += [
        section(style, "machine"),
        field(style, "cpu", machine["cpu_model"]),
        field(style, "cores",
              f"{machine['cores_physical']} physical / {machine['cores_logical']} logical"),
        field(style, "os", machine["os"]),
        field(style, "python",
              f"{machine['python_implementation']} {machine['python_version']}"),
        field(style, "rustc", machine["rustc_version"] or "unknown"),
    ]
    if machine["git_commit"]:
        lines.append(field(style, "git commit", machine["git_commit"][:12]))
    lines.append(box_bottom(style))
    return "\n".join(lines)


def render_summary(style: Style, report: Dict[str, Any]) -> str:
    """Render the combined side-by-side summary box.

    Args:
        style: Active style.
        report: The full results mapping.

    Returns:
        The complete multi-line summary.
    """
    header = f"  {'WORKLOAD':<12}{'BOUND BY':<17}{'PYTHON':>12}{'NATIVE':>12}{'SPEEDUP':>11}"
    lines: List[str] = [
        box_top(style),
        box_row(style, style.bold("  SUMMARY: BOTH WORKLOADS, SAME MACHINE, SAME METHOD")),
        box_rule(style),
        box_row(style, style.fg(45, header, bold=True)),
    ]
    for entry in report["workloads"].values():
        py = entry["python"]["summary"]["median"]
        nat = entry["native"]["summary"]["median"]
        row = (f"  {entry['key']:<12}{entry['characterization_short']:<17}"
               f"{fmt_seconds(py):>12}{fmt_seconds(nat):>12}"
               f"{entry['speedup_median_over_median']:>10.1f}x")
        lines.append(box_row(style, row))

    verdict, detail = vectorization_verdict(report["native_build"])
    lines += [
        box_rule(style),
        field(style, "auto-vectorized?", (style.fg(214, "YES") if verdict == "yes"
                                          else style.fg(46, "NO") if verdict == "no"
                                          else style.dim("unknown"))),
        field(style, "  evidence", detail),
        box_bottom(style),
    ]
    return "\n".join(lines)


def render_markdown(report: Dict[str, Any]) -> str:
    """Render the human-readable Markdown summary.

    Args:
        report: The full results mapping.

    Returns:
        Markdown document text.
    """
    m = report["machine"]
    verdict, detail = vectorization_verdict(report["native_build"])

    rows = []
    for entry in report["workloads"].values():
        py = entry["python"]["summary"]
        nat = entry["native"]["summary"]
        rows.append(
            f"| {entry['key']} | {entry['characterization_short']} | "
            f"{entry['parameters_description']} | **{py['median']:.3f} s** | "
            f"**{nat['median']:.3f} s** | **{entry['speedup_median_over_median']:.1f}x** |")

    sections = [
        "# Benchmark results",
        "",
        f"Generated: {report['timestamp']}",
        "",
        "## Summary",
        "",
        "| Workload | Bound by | Parameters | Python median | Native median | Speedup |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        f"Auto-vectorization of the float kernel: **{verdict}** ({detail}).",
        "",
    ]

    for entry in report["workloads"].values():
        py = entry["python"]["summary"]
        nat = entry["native"]["summary"]
        corr = entry["correctness"]
        order = " ".join(e["implementation"][:3] for e in entry["run_log"])
        sections += [
            f"## {entry['title'].title()}",
            "",
            f"**Algorithm:** {entry['algorithm']}",
            "",
            f"**Parameters:** {entry['parameters_description']}",
            "",
            "| Implementation | Median | Min | Max | Spread (max/min) | Runs |",
            "|---|---|---|---|---|---|",
            (f"| Pure Python (stdlib) | **{py['median']:.3f} s** | {py['min']:.3f} s | "
             f"{py['max']:.3f} s | {py['spread_max_over_min']:.3f}x | "
             f"{len(entry['python']['timings'])} |"),
            (f"| Native (Rust + PyO3) | **{nat['median']:.6f} s** | {nat['min']:.6f} s | "
             f"{nat['max']:.6f} s | {nat['spread_max_over_min']:.3f}x | "
             f"{len(entry['native']['timings'])} |"),
            "",
            f"Runs were interleaved (`{order}`), so interference during the session",
            "cannot land on one implementation only.",
            "",
            f"**Speedup (median / median): {entry['speedup_median_over_median']:.1f}x**",
            "",
            "| Check | Value | Result |",
            "|---|---|---|",
            f"| pure-Python result | {corr['python_value']:,} | - |",
            (f"| native result | {corr['native_value']:,} | "
             f"{'match' if corr['values_match'] else 'MISMATCH'} |"),
        ]
        if corr["known_value"] is not None:
            sections.append(
                f"| published reference | {corr['known_value']:,} | "
                f"{'match' if corr['matches_known_value'] else 'MISMATCH'} |")
        if corr["anchor"] is not None:
            anchor = corr["anchor"]
            sections.append(
                f"| anchor {anchor['description']}, untimed | {anchor['expected']:,} | "
                f"{'both implementations match' if anchor['ok'] else 'MISMATCH'} |")
        sections.append("")

    sections += [
        "## Machine",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| CPU | {m['cpu_model']} |",
        f"| Cores | {m['cores_physical']} physical / {m['cores_logical']} logical |",
        (f"| CPU max freq | {m['cpu_freq']['max_mhz'] or 'unknown'} MHz "
         f"(governor: {m['cpu_freq']['governor'] or 'unknown'}) |"),
        f"| OS | {m['os']} |",
        f"| Python | {m['python_implementation']} {m['python_version']} |",
        f"| rustc | {m['rustc_version'] or 'unknown'} |",
        f"| cargo | {m['cargo_version'] or 'unknown'} |",
        f"| git commit | {m['git_commit'] or 'not a git checkout'} |",
        "",
        "Raw timings, including every repetition, are in `results.json`.",
        "",
    ]
    return "\n".join(sections)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def load_config() -> Dict[str, Any]:
    """Load ``config.json`` and validate it covers every workload.

    Returns:
        Mapping of workload key to its stored parameters.

    Raises:
        SystemExit: If the file is missing, malformed, or incomplete.
    """
    if not CONFIG_PATH.exists():
        sys.stderr.write("error: config.json not found. Run:  python calibrate.py\n")
        raise SystemExit(2)
    config = json.loads(CONFIG_PATH.read_text())
    entries = config.get("workloads")
    if not isinstance(entries, dict):
        sys.stderr.write("error: config.json has no 'workloads' section. Run:  "
                         "python calibrate.py\n")
        raise SystemExit(2)

    resolved: Dict[str, Any] = {}
    for workload in WORKLOADS:
        params = entries.get(workload.key)
        if not isinstance(params, dict):
            sys.stderr.write(
                f"error: config.json has no entry for '{workload.key}'. Run:  "
                f"python calibrate.py --workload {workload.key}\n")
            raise SystemExit(2)
        try:
            workload.validate_params(params)
            size = workload.size_from_params(params)
        except (KeyError, ValueError) as exc:
            sys.stderr.write(f"error: config.json entry for '{workload.key}' is unusable: "
                             f"{exc}\n")
            raise SystemExit(2) from exc
        if size < 1:
            sys.stderr.write(f"error: config.json size for '{workload.key}' is invalid.\n")
            raise SystemExit(2)
        resolved[workload.key] = {"size": size, "params": params}
    return resolved


def benchmark_workload(
    workload: Workload, size: int, params: Dict[str, Any], style: Style, interactive: bool
) -> Dict[str, Any]:
    """Measure one workload end to end.

    Args:
        workload: The workload to measure.
        size: Value of its size knob.
        params: The stored configuration parameters.
        style: Active style, for the progress header.
        interactive: Whether the terminal supports a live progress line.

    Returns:
        The workload's results mapping.
    """
    print()
    print(style.bold(f"[{workload.key}] {workload.describe_params(size)}  "
                     f"({PYTHON_REPS} pure-Python runs, {NATIVE_REPS} native runs)"))
    print(style.dim("The pure-Python phase is expected to take tens of seconds per run."))
    print()

    # Warm-up: one native run, discarded. It pays the dynamic-loader/first-call
    # costs of the extension module. The pure-Python side gets no warm-up run
    # because CPython does not JIT-compile this code -- there is no warmed state
    # to reach, and an extra 40 s run would buy nothing.
    with Progress("native warm-up (discarded)", interactive):
        workload.run_native(size)

    # Correctness anchoring against a value fixed outside the run. Untimed, and
    # excluded from every reported figure.
    anchor = workload.anchor(size)
    anchor_result = run_anchor(anchor, interactive) if anchor is not None else None

    py_timings, py_values, nat_timings, nat_values, run_log = run_interleaved(
        workload, size, interactive)

    python_value = py_values[0]
    native_value = nat_values[0]
    values_match = (
        len(set(py_values)) == 1
        and len(set(nat_values)) == 1
        and python_value == native_value
    )
    known = workload.known_value(size)
    matches_known = (known is None) or (python_value == known and native_value == known)
    anchor_ok = anchor_result["ok"] if anchor_result is not None else True
    all_ok = values_match and matches_known and anchor_ok

    py_summary = summarize(py_timings)
    nat_summary = summarize(nat_timings)

    entry: Dict[str, Any] = {
        "key": workload.key,
        "title": workload.title,
        "characterization": workload.characterization,
        "characterization_short": workload.characterization_short,
        "algorithm": workload.algorithm,
        "size": size,
        "parameters": params,
        "parameters_description": workload.describe_params(size),
        "config": params,
        "method": {
            "timer": "time.perf_counter",
            "python_reps": PYTHON_REPS,
            "native_reps": NATIVE_REPS,
            "native_warmup_runs_discarded": 1,
            "python_warmup_runs_discarded": 0,
            "headline_statistic": "median",
            "threads": 1,
            "run_order": "interleaved (python and native runs alternate)",
        },
        "run_log": run_log,
        "correctness": {
            "python_value": python_value,
            "native_value": native_value,
            "python_values_all_runs": py_values,
            "native_values_all_runs": nat_values,
            "values_match": values_match,
            "known_value": known,
            "matches_known_value": matches_known if known is not None else None,
            "anchor": anchor_result,
            "all_ok": all_ok,
        },
        "python": {"timings": py_timings, "summary": py_summary},
        "native": {"timings": nat_timings, "summary": nat_summary},
        "speedup_median_over_median": py_summary["median"] / nat_summary["median"],
    }

    # The primes entry additionally keeps its original "n" key so anything
    # reading the pre-Mandelbrot results schema still finds it.
    if workload.key == "primes":
        entry["n"] = size
        entry["correctness"]["python_count"] = python_value
        entry["correctness"]["native_count"] = native_value
        entry["correctness"]["counts_match"] = values_match
        entry["correctness"]["known_pi"] = known
        entry["correctness"]["matches_known_pi"] = (
            matches_known if known is not None else None)

    return entry


def main() -> int:
    """Run every workload end to end.

    Returns:
        Process exit code: 0 if all correctness checks pass, 1 otherwise.
    """
    config = load_config()

    interactive = sys.stdout.isatty()
    color = bool(os.environ.get("FORCE_COLOR")) or (
        interactive and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"
    )
    style = Style(color)

    machine = machine_info()
    build = native_build_info()

    print()
    print(style.bold(f"Benchmarking {len(WORKLOADS)} workloads on "
                     f"{machine['cpu_model']}"))
    print(style.dim("Workloads run one after another; runs within a workload are "
                    "interleaved."))

    entries: Dict[str, Any] = {}
    for workload in WORKLOADS:
        resolved = config[workload.key]
        entries[workload.key] = benchmark_workload(
            workload, resolved["size"], resolved["params"], style, interactive)

    report: Dict[str, Any] = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": machine,
        "native_build": build,
        "workloads": entries,
    }

    for entry in entries.values():
        print()
        print(render_workload_report(style, entry, machine))
    print()
    print(render_summary(style, report))
    print()

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (RESULTS_DIR / "results.md").write_text(render_markdown(report))
    print(style.dim(f"Wrote {RESULTS_DIR.name}/results.json and {RESULTS_DIR.name}/results.md"))

    failed = [key for key, entry in entries.items() if not entry["correctness"]["all_ok"]]
    if failed:
        sys.stderr.write(
            f"error: correctness assertions FAILED for: {', '.join(failed)}; "
            "timings above are not valid.\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
