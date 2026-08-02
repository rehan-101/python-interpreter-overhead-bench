#!/usr/bin/env python3
"""Fast correctness check for both workloads, with no timing involved.

Runs each workload's untimed anchor -- the published pi(10^6) for prime
counting, the committed golden value for Mandelbrot -- against both the pure
Python and the native implementation. This is what ``make test`` runs; it takes
seconds, not minutes, and is the quickest way for a reader to confirm the two
implementations agree before trusting any benchmark number.
"""

from __future__ import annotations

import sys

from workloads import WORKLOADS, NATIVE_AVAILABLE, NATIVE_IMPORT_ERROR


def main() -> int:
    """Check every workload's anchor against both implementations.

    Returns:
        Process exit code: 0 if every check passes, 1 otherwise.
    """
    if not NATIVE_AVAILABLE:
        sys.stderr.write(
            f"error: the native extension is not importable ({NATIVE_IMPORT_ERROR}).\n"
            "       Build it first:  make setup\n")
        return 2

    failures = 0
    for workload in WORKLOADS:
        # Size 0 is a placeholder: every anchor is a fixed reference case and
        # ignores the calibrated size.
        anchor = workload.anchor(0)
        if anchor is None:
            print(f"{workload.key:<12} no anchor defined; skipped")
            continue
        python_value = anchor.run_python()
        native_value = anchor.run_native()
        ok = python_value == anchor.expected == native_value
        status = "OK" if ok else "FAILED"
        print(f"{workload.key:<12} {anchor.description:<32} expected "
              f"{anchor.expected:>10,}  python {python_value:>10,}  "
              f"native {native_value:>10,}  {status}")
        if not ok:
            failures += 1

    if failures:
        sys.stderr.write(f"error: {failures} workload(s) failed verification.\n")
        return 1
    print("all workloads verified against their reference values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
