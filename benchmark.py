#!/usr/bin/env python3
"""Benchmark harness: pure-Python vs native (Rust/PyO3) prime counting.

Measures the same trial-division algorithm implemented twice -- once in pure
Python, once in Rust -- on the N chosen by ``calibrate.py``. Correctness is
asserted before any timing is reported: the two implementations must agree with
each other, and must agree with the published pi(N) when N is a value for which
pi(N) is tabulated here.

Timing policy: ``time.perf_counter`` only, 3 timed runs of pure Python and 7 of
the native extension, headline figure is the *median* of each. Min and max are
printed as well, so a reader can see the spread rather than a chosen best run.
"""

from __future__ import annotations

import json
import os
import platform
import re
import statistics
import subprocess
import sys
import textwrap
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import python_impl

try:
    import native_primes
except ImportError as exc:  # pragma: no cover - environment guard
    sys.stderr.write(
        f"error: the native extension is not importable ({exc}).\n"
        "       Build it first:  make setup\n"
    )
    raise SystemExit(2) from exc

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
RESULTS_DIR = ROOT / "results"

PYTHON_REPS = 3
NATIVE_REPS = 7

#: Published values of pi(x), used as an external correctness reference.
KNOWN_PI: Dict[int, int] = {
    1_000_000: 78_498,
    2_000_000: 148_933,
    5_000_000: 348_513,
    10_000_000: 664_579,
}

#: When the calibrated N has no published pi(N), both implementations are also
#: run at this anchor -- the cheapest tabulated reference point -- so the run
#: still carries a check against a value from outside this repository. The
#: anchor is verification only: it is never timed and never enters the report.
ANCHOR_N = 1_000_000

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
INNER = 74  # printable columns between the box borders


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

def time_call(fn: Callable[[int], int], limit: int) -> Tuple[float, int]:
    """Time a single call with ``time.perf_counter``.

    Args:
        fn: Callable taking the limit and returning a prime count.
        limit: Exclusive upper bound.

    Returns:
        ``(elapsed_seconds, returned_count)``.
    """
    start = time.perf_counter()
    count = fn(limit)
    return time.perf_counter() - start, count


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
    limit: int, interactive: bool
) -> Tuple[List[float], List[int], List[float], List[int], List[Dict[str, Any]]]:
    """Execute the interleaved measurement schedule.

    Args:
        limit: Exclusive upper bound passed to both implementations.
        interactive: Whether the terminal supports a live progress line.

    Returns:
        ``(py_timings, py_counts, native_timings, native_counts, run_log)``,
        where ``run_log`` records every run in execution order.
    """
    implementations: Dict[str, Callable[[int], int]] = {
        "python": python_impl.count_primes,
        "native": native_primes.count_primes,
    }
    totals = {"python": PYTHON_REPS, "native": NATIVE_REPS}
    timings: Dict[str, List[float]] = {"python": [], "native": []}
    counts: Dict[str, List[int]] = {"python": [], "native": []}
    run_log: List[Dict[str, Any]] = []
    expected: Dict[str, Optional[float]] = {"python": None, "native": None}

    for position, name in enumerate(interleaved_schedule(PYTHON_REPS, NATIVE_REPS), 1):
        done = len(timings[name]) + 1
        label = f"{'pure Python' if name == 'python' else 'native'} run {done}/{totals[name]}"
        load_before = load_average()
        with Progress(label, interactive, expected[name]):
            elapsed, count = time_call(implementations[name], limit)
        timings[name].append(elapsed)
        counts[name].append(count)
        expected[name] = expected[name] or elapsed
        run_log.append({
            "position": position,
            "implementation": name,
            "repetition": done,
            "seconds": elapsed,
            "count": count,
            "loadavg_1min_before": load_before,
        })

    return (timings["python"], counts["python"],
            timings["native"], counts["native"], run_log)


def anchor_check(interactive: bool) -> Dict[str, Any]:
    """Verify both implementations against a published pi(x) value.

    Used when the calibrated N is not itself tabulated. This runs outside the
    timed section and its duration is deliberately not reported anywhere.

    Args:
        interactive: Whether the terminal supports a live progress line.

    Returns:
        Mapping describing the anchor check and whether it passed.
    """
    expected = KNOWN_PI[ANCHOR_N]
    with Progress(f"verifying against published pi({ANCHOR_N:,})", interactive):
        py_count = python_impl.count_primes(ANCHOR_N)
        nat_count = native_primes.count_primes(ANCHOR_N)
    return {
        "n": ANCHOR_N,
        "expected": expected,
        "python_count": py_count,
        "native_count": nat_count,
        "ok": py_count == expected and nat_count == expected,
    }


def summarize(timings: Sequence[float]) -> Dict[str, float]:
    """Summarise a series of timings.

    Args:
        timings: Measured durations in seconds.

    Returns:
        Mapping with ``median``, ``min``, ``max`` and ``mean`` in seconds.
    """
    return {
        "median": statistics.median(timings),
        "min": min(timings),
        "max": max(timings),
        "mean": statistics.fmean(timings),
        "spread_max_over_min": max(timings) / min(timings),
    }


# --------------------------------------------------------------------------
# machine metadata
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
        pretty = None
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
# rendering
# --------------------------------------------------------------------------

def box_top(style: Style) -> str:
    """Return the top border of the report box.

    Args:
        style: Active style.

    Returns:
        Rendered line.
    """
    return style.fg(240, "┌" + "─" * (INNER + 2) + "┐")


def box_bottom(style: Style) -> str:
    """Return the bottom border of the report box.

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
    """Return one padded row of the report box.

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


#: A phase whose slowest run exceeds its fastest by more than this was
#: competing with something else on the machine, and the run should be repeated
#: on an idle system before the number is quoted.
SPREAD_WARN_RATIO = 1.10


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


def render_report(style: Style, report: Dict[str, Any]) -> str:
    """Render the full terminal report.

    Args:
        style: Active style.
        report: The assembled results mapping.

    Returns:
        The complete multi-line report.
    """
    n = report["n"]
    corr = report["correctness"]
    py = report["python"]["summary"]
    nat = report["native"]["summary"]
    machine = report["machine"]
    ok_mark = style.fg(46, "PASS", bold=True) if corr["all_ok"] else style.fg(196, "FAIL", bold=True)

    lines: List[str] = [
        box_top(style),
        box_row(style, style.bold("  PURE PYTHON vs NATIVE EXTENSION  (Rust + PyO3)")),
        box_row(style, style.dim(f"  {report['timestamp']}")),
        box_rule(style),
        section(style, "workload"),
        field(style, "algorithm", "count primes below N by trial division (odd divisors, "
                                  "early exit) - identical code path on both sides"),
        field(style, "N", f"{n:,}"),
        field(style, "threading", "single-threaded on both sides; no SIMD, no rayon"),
        field(style, "repetitions", f"{PYTHON_REPS}x pure Python, {NATIVE_REPS}x native, "
                                    f"interleaved (+1 discarded native warm-up)"),
        box_rule(style),
        section(style, "correctness"),
        field(style, "pure Python count", f"{corr['python_count']:,}"),
        field(style, "native count", f"{corr['native_count']:,}"),
        field(style, "implementations agree",
              style.fg(46, "yes") if corr["counts_match"] else style.fg(196, "NO")),
    ]

    if corr["known_pi"] is not None:
        lines.append(field(style, f"published pi({n:,})", f"{corr['known_pi']:,}"))
        lines.append(field(
            style, "matches published",
            style.fg(46, "yes") if corr["matches_known_pi"] else style.fg(196, "NO")))
    else:
        lines.append(field(style, f"published pi({n:,})",
                           style.dim("not tabulated for this N")))
        anchor = corr["published_pi_anchor"]
        if anchor is not None:
            lines.append(field(style, "anchor check (untimed)",
                               f"pi({anchor['n']:,}) = {anchor['expected']:,}"))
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
        field(style, "all runs", "  ".join(fmt_seconds(t) for t in report["python"]["timings"])),
        box_rule(style),
        section(style, "native extension  (rust + pyo3, release)"),
        field(style, "median", style.fg(51, fmt_seconds(nat["median"]), bold=True)),
        field(style, "min / max", f"{fmt_seconds(nat['min'])}  /  {fmt_seconds(nat['max'])}"),
        field(style, "spread (max/min)", spread_note(style, nat["spread_max_over_min"])),
        field(style, "all runs", "  ".join(fmt_seconds(t) for t in report["native"]["timings"])),
        box_rule(style),
        box_banner(style, ""),
        box_banner(style, f"NATIVE IS {report['speedup_median_over_median']:.1f}x FASTER"),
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


def render_markdown(report: Dict[str, Any]) -> str:
    """Render the human-readable Markdown summary.

    Args:
        report: The assembled results mapping.

    Returns:
        Markdown document text.
    """
    n = report["n"]
    corr = report["correctness"]
    py = report["python"]["summary"]
    nat = report["native"]["summary"]
    m = report["machine"]
    if corr["known_pi"] is not None:
        pi_row = (f"| published pi({n:,}) | {corr['known_pi']:,} | "
                  f"{'match' if corr['matches_known_pi'] else 'MISMATCH'} |")
    else:
        anchor = corr["published_pi_anchor"]
        pi_row = f"| published pi({n:,}) | not tabulated | n/a |"
        if anchor is not None:
            pi_row += (f"\n| anchor pi({anchor['n']:,}), untimed | "
                       f"{anchor['expected']:,} | "
                       f"{'both implementations match' if anchor['ok'] else 'MISMATCH'} |")

    return f"""# Benchmark results

Generated: {report['timestamp']}

**Workload:** count primes below N = {n:,} by trial division (odd divisors,
early exit on first factor), identical algorithm in pure Python and in Rust.
Single-threaded on both sides.

## Timings

| Implementation | Median | Min | Max | Spread (max/min) | Runs |
|---|---|---|---|---|---|
| Pure Python (stdlib) | **{py['median']:.3f} s** | {py['min']:.3f} s | {py['max']:.3f} s | {py['spread_max_over_min']:.3f}x | {len(report['python']['timings'])} |
| Native (Rust + PyO3) | **{nat['median']:.6f} s** | {nat['min']:.6f} s | {nat['max']:.6f} s | {nat['spread_max_over_min']:.3f}x | {len(report['native']['timings'])} |

Runs were interleaved (`{' '.join(e['implementation'][:3] for e in report['run_log'])}`), so
interference during the session cannot land on one implementation only.

**Speedup (median / median): {report['speedup_median_over_median']:.1f}x**

## Correctness

| Check | Value | Result |
|---|---|---|
| pure-Python count | {corr['python_count']:,} | - |
| native count | {corr['native_count']:,} | {'match' if corr['counts_match'] else 'MISMATCH'} |
{pi_row}

## Machine

| Field | Value |
|---|---|
| CPU | {m['cpu_model']} |
| Cores | {m['cores_physical']} physical / {m['cores_logical']} logical |
| CPU max freq | {m['cpu_freq']['max_mhz'] or 'unknown'} MHz (governor: {m['cpu_freq']['governor'] or 'unknown'}) |
| OS | {m['os']} |
| Python | {m['python_implementation']} {m['python_version']} |
| rustc | {m['rustc_version'] or 'unknown'} |
| cargo | {m['cargo_version'] or 'unknown'} |
| git commit | {m['git_commit'] or 'not a git checkout'} |

Raw timings, including every repetition, are in `results.json`.
"""


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def load_config() -> Dict[str, Any]:
    """Load ``config.json``.

    Returns:
        Parsed configuration mapping.

    Raises:
        SystemExit: If the file is missing or malformed.
    """
    if not CONFIG_PATH.exists():
        sys.stderr.write("error: config.json not found. Run:  python calibrate.py\n")
        raise SystemExit(2)
    config = json.loads(CONFIG_PATH.read_text())
    if not isinstance(config.get("n"), int) or config["n"] < 3:
        sys.stderr.write("error: config.json has no valid 'n'. Re-run calibrate.py\n")
        raise SystemExit(2)
    return config


def main() -> int:
    """Run the benchmark end to end.

    Returns:
        Process exit code: 0 if all correctness checks pass, 1 otherwise.
    """
    config = load_config()
    n = int(config["n"])

    interactive = sys.stdout.isatty()
    color = bool(os.environ.get("FORCE_COLOR")) or (
        interactive and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"
    )
    style = Style(color)

    print()
    print(style.bold(f"Benchmarking N = {n:,}  "
                     f"({PYTHON_REPS} pure-Python runs, {NATIVE_REPS} native runs)"))
    print(style.dim("The pure-Python phase is expected to take tens of seconds per run."))
    print()

    # Warm-up: one native run, discarded. It pays the dynamic-loader/first-call
    # costs of the extension module. The pure-Python side gets no warm-up run
    # because CPython does not JIT-compile this code -- there is no warmed state
    # to reach, and an extra 40 s run would buy nothing.
    with Progress("native warm-up (discarded)", interactive):
        native_primes.count_primes(n)

    # If pi(N) is not published for the calibrated N, anchor correctness on a
    # value that is. Untimed, and excluded from every reported figure.
    anchor = None if n in KNOWN_PI else anchor_check(interactive)

    py_timings, py_counts, nat_timings, nat_counts, run_log = run_interleaved(n, interactive)

    python_count = py_counts[0]
    native_count = nat_counts[0]
    counts_match = (
        len(set(py_counts)) == 1
        and len(set(nat_counts)) == 1
        and python_count == native_count
    )
    known = KNOWN_PI.get(n)
    matches_known = (known is None) or (python_count == known and native_count == known)
    anchor_ok = anchor["ok"] if anchor is not None else True
    all_ok = counts_match and matches_known and anchor_ok

    py_summary = summarize(py_timings)
    nat_summary = summarize(nat_timings)
    speedup = py_summary["median"] / nat_summary["median"]

    report: Dict[str, Any] = {
        "schema_version": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n": n,
        "config": config,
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
            "python_count": python_count,
            "native_count": native_count,
            "python_counts_all_runs": py_counts,
            "native_counts_all_runs": nat_counts,
            "counts_match": counts_match,
            "known_pi": known,
            "matches_known_pi": matches_known if known is not None else None,
            "published_pi_anchor": anchor,
            "all_ok": all_ok,
        },
        "python": {"timings": py_timings, "summary": py_summary},
        "native": {"timings": nat_timings, "summary": nat_summary},
        "speedup_median_over_median": speedup,
        "machine": machine_info(),
    }

    print(render_report(style, report))
    print()

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (RESULTS_DIR / "results.md").write_text(render_markdown(report))
    print(style.dim(f"Wrote {RESULTS_DIR.name}/results.json and {RESULTS_DIR.name}/results.md"))

    if not all_ok:
        sys.stderr.write("error: correctness assertions FAILED; timings above are not valid.\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
