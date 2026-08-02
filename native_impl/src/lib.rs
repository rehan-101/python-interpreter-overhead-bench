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

#[pymodule]
fn native_primes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(count_primes, m)?)?;
    m.add("__doc__", "Native trial-division prime counter (Rust + PyO3).")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::count_primes_impl;

    #[test]
    fn matches_known_pi_values() {
        assert_eq!(count_primes_impl(0), 0);
        assert_eq!(count_primes_impl(3), 1);
        assert_eq!(count_primes_impl(100), 25);
        assert_eq!(count_primes_impl(1_000_000), 78_498);
    }
}
