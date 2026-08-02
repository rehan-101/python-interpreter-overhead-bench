"""Pure-Python reference implementation of Mandelbrot escape-time counting.

Stdlib only: no numpy, no numba, no multiprocessing. Like ``python_impl.py``,
this is the *baseline* of a benchmark, so it is written the way an ordinary
scalar Python loop is written. The Rust implementation in
``native_impl/src/lib.rs`` is a line-for-line transliteration of the function
below; if you change one, change the other or the benchmark is invalid.

Why explicit float variables instead of Python's ``complex`` type
----------------------------------------------------------------
``complex`` is a C-level type: ``z * z + c`` on two complex objects performs
its multiply-add inside CPython's C implementation, with the real and imaginary
components living in a C struct. Using it here would move a meaningful part of
the arithmetic out of the interpreter and into compiled code, so the "pure
Python" side would no longer be pure Python -- and, worse, it would no longer
be a line-for-line match for the Rust version's two ``f64`` locals. This file
therefore keeps ``zr`` and ``zi`` as separate Python floats and writes the
complex multiply out by hand, exactly as the Rust code does. The comparison is
only meaningful if both sides execute the same operations at the same level.

Note on floating point: Python floats and Rust ``f64`` are both IEEE 754
binary64, and neither side is compiled with fast-math or FP contraction, so
every intermediate value is bit-identical between the two implementations and
the returned integer sums are exactly comparable.
"""

from __future__ import annotations

#: Viewport: the classic Mandelbrot bounding box.
REAL_MIN = -2.0
REAL_MAX = 0.5
IMAG_MIN = -1.25
IMAG_MAX = 1.25

#: Escape test is on squared magnitude, so neither side ever calls sqrt.
ESCAPE_RADIUS_SQUARED = 4.0


def mandelbrot_iterations(width: int, max_iter: int) -> int:
    """Sum the escape-time iteration counts over a ``width`` x ``width`` grid.

    Each grid point c is iterated with z <- z^2 + c starting from z = 0 until
    either |z|^2 exceeds :data:`ESCAPE_RADIUS_SQUARED` or ``max_iter``
    iterations have been performed. The per-point iteration count is summed
    over the whole grid, so the function returns one integer rather than an
    image -- a single value the Rust implementation can be checked against
    exactly.

    Args:
        width: Number of grid points along each axis; the grid is square.
        max_iter: Maximum iterations per point.

    Returns:
        The total number of iterations performed across every grid point.
    """
    real_span = REAL_MAX - REAL_MIN
    imag_span = IMAG_MAX - IMAG_MIN
    # A one-point grid has no span to divide by; keep both sides in step.
    denominator = float(width - 1) if width > 1 else 1.0

    total = 0
    for row in range(width):
        imag = IMAG_MIN + imag_span * row / denominator
        for col in range(width):
            real = REAL_MIN + real_span * col / denominator
            zr = 0.0
            zi = 0.0
            iteration = 0
            while iteration < max_iter:
                zr_sq = zr * zr
                zi_sq = zi * zi
                if zr_sq + zi_sq > ESCAPE_RADIUS_SQUARED:
                    break
                zi = 2.0 * zr * zi + imag
                zr = zr_sq - zi_sq + real
                iteration += 1
            total += iteration
    return total
