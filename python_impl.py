"""Pure-Python reference implementation of prime counting by trial division.

Stdlib only: no numpy, no numba, no multiprocessing, no C accelerators. This
module is the *baseline* of the benchmark, so it is deliberately written the
way an ordinary scalar Python loop is written -- no algorithmic cleverness, no
sieve, no memoisation. The Rust implementation in ``native_impl/src/lib.rs``
is a line-for-line transliteration of the two functions below; if you change
one, change the other or the benchmark is invalid.

Note on integer width: Python integers are arbitrary precision, the Rust side
uses ``u64``. For every N used by this benchmark (N <= 10^7) all intermediate
values -- including ``divisor * divisor`` -- stay far below 2^64, so the two
implementations are numerically identical over the tested domain.
"""

from __future__ import annotations


def is_prime(candidate: int) -> bool:
    """Trial-division primality test: divide by 2, then successive odd
    divisors while ``divisor * divisor <= candidate``, returning as soon as a
    factor is found."""
    if candidate < 2:
        return False
    if candidate == 2:
        return True
    if candidate % 2 == 0:
        return False
    divisor = 3
    while divisor * divisor <= candidate:
        if candidate % divisor == 0:
            return False
        divisor += 2
    return True


def count_primes(limit: int) -> int:
    """Count the primes strictly below ``limit``: pi(limit), since none of the
    reference values in the benchmark's pi(x) table is itself prime."""
    if limit <= 2:
        return 0
    count = 1  # accounts for the only even prime, 2
    candidate = 3
    while candidate < limit:
        if is_prime(candidate):
            count += 1
        candidate += 2
    return count
