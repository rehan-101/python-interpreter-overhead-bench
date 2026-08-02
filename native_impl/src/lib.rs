//! Native (Rust + PyO3) counterpart of `python_impl.py`.
//!
//! These two functions are a line-for-line transliteration of the Python
//! reference: same branches, same early exits, same `divisor * divisor <=
//! candidate` bound, same odd-candidate stride. No sieve, no `rayon`, no SIMD
//! intrinsics, no threads. The benchmark measures interpreter overhead on an
//! identical algorithm; any asymmetry here would invalidate it.

// Clippy prefers `x.is_multiple_of(y)` over `x % y == 0`. Both lower to the
// same instruction sequence, but `%` is what `python_impl.py` says, and the
// value of this artifact rests on the two sources reading identically when
// placed side by side. Fidelity wins over style here.
#![allow(clippy::manual_is_multiple_of)]

use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Trial-division primality test. Transliteration of `python_impl.is_prime`.
fn is_prime(candidate: u64) -> bool {
    if candidate < 2 {
        return false;
    }
    if candidate == 2 {
        return true;
    }
    if candidate % 2 == 0 {
        return false;
    }
    let mut divisor: u64 = 3;
    while divisor * divisor <= candidate {
        if candidate % divisor == 0 {
            return false;
        }
        divisor += 2;
    }
    true
}

/// Count primes strictly below `limit`. Transliteration of
/// `python_impl.count_primes`.
fn count_primes_impl(limit: u64) -> u64 {
    if limit <= 2 {
        return 0;
    }
    let mut count: u64 = 1; // accounts for the only even prime, 2
    let mut candidate: u64 = 3;
    while candidate < limit {
        if is_prime(candidate) {
            count += 1;
        }
        candidate += 2;
    }
    count
}

/// Count the primes strictly below `limit`.
///
/// The hot loop runs inside `py.detach(...)`, which releases the GIL for its
/// duration (this method was named `Python::allow_threads` up to PyO3 0.25 and
/// renamed in 0.26; it is the same operation). It is not what makes this
/// benchmark fast -- the benchmark is strictly single-threaded and calls this
/// function from one thread only -- but it is what lets a real deployment run
/// this work on every core at once, since N Python threads can be inside this
/// function simultaneously with no GIL serialisation.
///
/// The count is returned across the FFI boundary and asserted on by the
/// harness, so the loop is observably used and cannot be optimised away.
#[pyfunction]
fn count_primes(py: Python<'_>, limit: u64) -> u64 {
    py.detach(|| count_primes_impl(limit))
}

// ---------------------------------------------------------------------------
// Workload 2: Mandelbrot escape-time counting
// ---------------------------------------------------------------------------
//
// Transliteration of `mandelbrot_impl.py`: same viewport constants, same loop
// order, same squared-magnitude escape test against 4.0 (no sqrt on either
// side), same early exit, same max_iter semantics, same grid-point arithmetic
// written in the same order so both sides produce bit-identical f64 values.
// f64 throughout, single-threaded, no rayon, no explicit SIMD intrinsics, no
// unsafe. Whatever the compiler chooses to auto-vectorize on its own is left
// alone and disclosed by the harness rather than suppressed.

/// Viewport: the classic Mandelbrot bounding box.
const REAL_MIN: f64 = -2.0;
const REAL_MAX: f64 = 0.5;
const IMAG_MIN: f64 = -1.25;
const IMAG_MAX: f64 = 1.25;

/// Escape test is on squared magnitude, so neither side ever calls sqrt.
const ESCAPE_RADIUS_SQUARED: f64 = 4.0;

/// Sum escape-time iteration counts over a grid. Transliteration of
/// `mandelbrot_impl.mandelbrot_iterations`.
fn mandelbrot_iterations_impl(width: u32, max_iter: u32) -> u64 {
    let real_span = REAL_MAX - REAL_MIN;
    let imag_span = IMAG_MAX - IMAG_MIN;
    // A one-point grid has no span to divide by; keep both sides in step.
    let denominator = if width > 1 {
        (width - 1) as f64
    } else {
        1.0
    };

    let mut total: u64 = 0;
    for row in 0..width {
        let imag = IMAG_MIN + imag_span * row as f64 / denominator;
        for col in 0..width {
            let real = REAL_MIN + real_span * col as f64 / denominator;
            let mut zr: f64 = 0.0;
            let mut zi: f64 = 0.0;
            let mut iteration: u32 = 0;
            while iteration < max_iter {
                let zr_sq = zr * zr;
                let zi_sq = zi * zi;
                if zr_sq + zi_sq > ESCAPE_RADIUS_SQUARED {
                    break;
                }
                zi = 2.0 * zr * zi + imag;
                zr = zr_sq - zi_sq + real;
                iteration += 1;
            }
            total += iteration as u64;
        }
    }
    total
}

/// Sum the escape-time iteration counts over a `width` x `width` grid.
///
/// As with `count_primes`, the hot loop runs inside `py.detach(...)` so the
/// GIL is released for its duration, and the summed count crosses the FFI
/// boundary and is asserted on by the harness, so the loop is observably used
/// and cannot be optimised away.
#[pyfunction]
fn mandelbrot_iterations(py: Python<'_>, width: u32, max_iter: u32) -> u64 {
    py.detach(|| mandelbrot_iterations_impl(width, max_iter))
}

/// Report which SIMD target features this extension was compiled with.
///
/// These are resolved at compile time by `cfg!`, so the returned values
/// describe the binary that is actually loaded, not the CPU it happens to be
/// running on. The harness records them in `results.json` and pairs them with
/// a disassembly scan, because "the compiler was allowed to vectorize" and
/// "the compiler did vectorize" are different claims and the artifact should
/// not blur them.
#[pyfunction]
fn build_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let info = PyDict::new(py);
    info.set_item("target_arch", std::env::consts::ARCH)?;
    info.set_item("target_os", std::env::consts::OS)?;
    info.set_item("sse2", cfg!(target_feature = "sse2"))?;
    info.set_item("sse4.2", cfg!(target_feature = "sse4.2"))?;
    info.set_item("avx", cfg!(target_feature = "avx"))?;
    info.set_item("avx2", cfg!(target_feature = "avx2"))?;
    info.set_item("fma", cfg!(target_feature = "fma"))?;
    info.set_item("debug_assertions", cfg!(debug_assertions))?;
    Ok(info)
}

#[pymodule]
fn native_primes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(count_primes, m)?)?;
    m.add_function(wrap_pyfunction!(mandelbrot_iterations, m)?)?;
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add("__doc__", "Native CPU-bound benchmark kernels (Rust + PyO3).")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{count_primes_impl, mandelbrot_iterations_impl};

    #[test]
    fn matches_known_pi_values() {
        assert_eq!(count_primes_impl(0), 0);
        assert_eq!(count_primes_impl(3), 1);
        assert_eq!(count_primes_impl(100), 25);
        assert_eq!(count_primes_impl(1_000_000), 78_498);
    }

    #[test]
    fn mandelbrot_edge_cases() {
        // Zero iterations allowed: every point contributes nothing.
        assert_eq!(mandelbrot_iterations_impl(64, 0), 0);
        // A single point lands at (REAL_MIN, IMAG_MIN) = -2 - 1.25i, which
        // escapes immediately, so it contributes exactly one iteration.
        assert_eq!(mandelbrot_iterations_impl(1, 100), 1);
        // The origin is in the set and never escapes.
        assert!(mandelbrot_iterations_impl(3, 50) > 0);
    }

    // The cross-language golden value lives in golden_values.json and is
    // checked by the harness against both implementations; see workloads.py.
}
