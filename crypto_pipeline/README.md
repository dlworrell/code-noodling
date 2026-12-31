<!--
SPDX-FileCopyrightText: 2026 Donovan Worrell

SPDX-License-Identifier: Apache-2.0
Catalyst-File-ID: urn:uuid:b397d269-f6e3-4058-a59b-9bb7ae9e3d10
-->

# Integer multiplication experiments

Inspired by Jack Murtagh's Scientific American article, *Mathematicians still
 don't know the fastest way to multiply numbers* (October 2026), archived in
this directory. The central experiment compares exact full-width multiplication
algorithms and their practical crossover costs.

**Research prototype, not production cryptography.** Arithmetic is checked against
Python integers, but no API is certified constant-time or side-channel resistant.
Legacy `secure_`, `ct_`, and `is_constant_time` names do not establish those properties.

### Two kinds of code, two different standings

- **Arithmetic on secrets is research only.** This covers multiplication,
  Montgomery reduction (including the constant-flow candidate), modular
  exponentiation, the modular inverse and blinding. It must not process keys or
  other secret values. Several of these functions are variable-time by design.
  The constant-flow candidate is not cleared for secret use. Its formal work is
  scoped 16-limb proof fragments and source checks, not an end-to-end or
  compiled-code proof ([proof package](proof/README.md)). It has no timing
  clearance on controlled hardware and no independent review
  ([constant-flow notes](docs/engineering/CRYPTO-CONSTANT-FLOW.md)). Secret
  zeroization, the randomness source and misuse resistance have not been
  assessed. Use a vetted library, such as libsodium, BoringSSL or OpenSSL, for
  anything that handles secrets. Moving this code beyond research would need
  constant-time redesign, timing evidence on controlled hardware, proof or
  large-scale differential testing of the arithmetic, and an independent
  cryptographic audit. None of that is planned.
- **The primality certificate checkers handle only public values.** These are
  Pocklington, ECPP and mixed certificates. A certificate and the prime it
  proves are public, so their variable-time behaviour leaks nothing secret.
  What matters is that an accepted certificate always proves a prime. The
  checking rules have machine-checked proofs ([Lean proofs](proof/lean/README.md);
  the ECPP rule assumes Hasse's theorem), and the checkers are fuzzed and
  tested exhaustively on small numbers
  ([fuzzing notes](docs/engineering/CRYPTO-FUZZING.md)). A cross-check
  against PARI/GP found no certificate for a composite that this checker
  accepts, and found that PARI's own checker before version 2.19.1 accepts some
  ([notes](docs/engineering/CRYPTO-ECPP.md#cross-check-with-parigp)). An
  independent review is still to do. Until then they remain experimental too.

## Scope layout

This directory is the `crypto-pipeline` governed project scope declared in the
repository's [`aes-manifest.yaml`](../aes-manifest.yaml) (Catylist ADR-0004).

| Path | Contents |
|---|---|
| `*.c`, `*.h`, `*.py`, `makefile`, `run_*.sh` | Sources, harnesses and build |
| [`tests/`](tests/) | C and Python tests |
| [`proof/`](proof/) | Scoped formal checks |
| [`ci/`](ci/) | Logic called by the root crypto workflows |
| [`docs/engineering/`](docs/engineering/) | AES-SEC-001 profile, waivers, review ledger, engineering notes and [evidence](docs/engineering/evidence/) |

## Implemented algorithms

- Comba: base-2^64 column multiplication with a three-limb accumulator.
- Karatsuba: recursive three-product identity; midpoint sums retain their carry
  limb, odd sizes are zero-padded, and reconstruction propagates all carries.
- NTT: radix-2 transforms modulo 998244353 and 1004535809, base-2^16 digits,
  exact CRT reconstruction, and carry propagation back to base-2^64.
- Montgomery REDC: preserves the extra high carry and consistently returns
  `T * R^-1 mod m`, where `R = 2^(64*n)`.
- Ordinary modular multiplication: exact product followed by binary long division.
- Modular inverse: variable-time binary extended GCD for odd moduli.
- Blinding: rejection-sampled invertible factor `k`, `a*k mod m`, and ordinary
  modular unblinding. Both the blinded value and `k` are returned.
- Pocklington primality certificates: an unconditional checker for certificate
  trees whose leaves are 64-bit primes (`crypto_pocklington_verify`,
  variable-time), with an untrusted generator in `pocklington_cert.py`. See
  [Pocklington notes](docs/engineering/CRYPTO-POCKLINGTON.md).
- ECPP primality certificates: an unconditional checker for elliptic-curve
  certificate chains (`crypto_ecpp_verify`, variable-time), with an untrusted
  class-number-1 generator and a PARI/GP certificate converter in
  `ecpp_cert.py`. See
  [ECPP notes](docs/engineering/CRYPTO-ECPP.md).
- Mixed primality certificates: Pocklington nodes and ECPP steps in one graph,
  each prime proven by whichever method suits it (`crypto_mixed_verify`,
  variable-time), with an untrusted generator in `mixed_cert.py`. See
  [ECPP notes, "Mixed certificates"](docs/engineering/CRYPTO-ECPP.md#mixed-certificates-slice-3).
- Modular exponentiation: left-to-right square-and-multiply in Montgomery form,
  for odd moduli (`crypto_mod_exp`, variable-time).
- GRH-conditional primality test: Miller–Rabin for every base up to Bach's
  explicit bound 2 (ln N)² (`crypto_is_prime_grh`, variable-time). Composite
  answers are unconditional; prime answers assume the generalized Riemann
  hypothesis for Dirichlet L-functions. See
  [GRH primality notes](docs/engineering/CRYPTO-PRIMALITY-GRH.md).
- Square roots modulo a prime: Tonelli–Shanks with a deterministic
  non-residue search bounded by the same ERH bound (`crypto_mod_sqrt_grh`,
  variable-time). Every returned root is verified by squaring.
- Zeros of the Riemann zeta function: a rigorous check that every zero with
  0 < t ≤ 10^4 lies on the critical line (`zz_verify`, `./zeta_verify`).
  MPFR ball arithmetic encloses every value; Z(t) comes from Euler–Maclaurin
  summation or, with `--rs` (much faster), from Riemann–Siegel with Gabcke's
  remainder bound 0.127 t^(-3/4) (his 1979 dissertation, Satz 3.2.2); sign
  changes on Gram intervals and Turing's method with Trudgian's constants
  give N(100) = 29, N(1000) = 649 and N(10^4) = 10142. Needs MPFR. See
  [zeta-zeros notes](docs/engineering/CRYPTO-ZETA-ZEROS.md).

The bounded NTT is not the Harvey–van der Hoeven algorithm discussed in the
article. Its two-prime reconstruction is valid for this implementation's maximum
of 1024 limbs. It must not be generalized to larger lengths without revisiting
transform order and coefficient bounds.

## Build and verification

Run from `crypto_pipeline/` on Linux with GCC or Clang and Python 3. `make all`
also builds `test_zeta` and `zeta_verify`, which link MPFR and GMP, so it fails
unless their development headers are installed (on Debian or Ubuntu,
`libmpfr-dev`, which pulls in `libgmp-dev`). `make bounds-sanitize` needs them
too, for its zeta step; no other target links them.

```sh
make clean
make shared all
./test_suite
python3 tests/test_arithmetic.py
make bounds-sanitize
./test_prime
python3 tests/test_prime.py
./test_cert
./test_cert_depth
./test_ecpp
./test_mixed
./test_mixed_depth
./test_zeta
python3 tests/test_pocklington.py
python3 tests/test_ecpp.py
python3 tests/test_mixed.py
python3 tests/test_zeta.py
python3 benchmark_multiply.py
bash ci/fuzz.sh exhaustive
bash ci/fuzz.sh smoke
```

`./test_zeta` and `python3 tests/test_zeta.py` need MPFR as above.
`tests/test_zeta.py` runs `./zeta_verify` to T = 10^4 twice; its
Euler–Maclaurin run takes several minutes, its Riemann–Siegel run seconds.
`ci/validate.sh` runs both zeta tests: `./test_zeta` in its `smoke` and
`memcheck` (Valgrind) steps, `tests/test_zeta.py` in `differential`.

Coverage-guided fuzzing (`bash ci/fuzz.sh libfuzzer`, needs clang and the
libFuzzer runtime) and what the fuzz and exhaustive checks do and do not show
are described in the [fuzzing notes](docs/engineering/CRYPTO-FUZZING.md).

The makefile's default optimization flags target GCC. GitHub CI additionally
runs clang-tidy, Valgrind, and sanitizer boundary tests. This project's platform
validation currently covers Linux; the Windows entropy branch is not CI-tested.

`test_arithmetic.py` checks thousands of small inverse cases, seeded random and
adversarial full products, Montgomery carry/borrow regressions, composite
moduli, domain errors, blinding round-trips, and the Python binding. It includes
sizes at recursion/dispatch boundaries and the 1024-limb maximum.

## API contracts and migration

See `crypto_multiplier.h` for capacities, overlap restrictions, and errors.
All limb-array APIs accept 1..1024 little-endian 64-bit limbs. Callers must
provide correctly sized buffers and adequate stack space (the NTT alone uses
up to 96 KiB of transform arrays). Pointer-only APIs cannot verify capacity.

- `crypto_multiply_reduce` retains **Montgomery** semantics, `a*b*R^-1 mod m`.
  Inputs must be reduced and the modulus must be odd and greater than 1.
  Its result buffer holds 2*n limbs; the upper half is cleared.
- `crypto_mod_multiply` computes **ordinary** `a*b mod m`, including even moduli
  greater than 1, with an n-limb output. Inputs need not be reduced.
- `crypto_mod_inverse` returns 0/-1 and sets errno; noninvertible inputs fail
  with EDOM without changing output. The old `ct_mod_inverse_multiprecision`
  entry point delegates to it and is explicitly variable-time.
- `crypto_blind` returns both outputs. The old three-argument
  `execute_blinded_multiplication` fails with ENOTSUP because that ABI cannot
  provide the modulus or return the necessary factor. Migrate callers.
- `execute_unblinding` uses ordinary modular arithmetic, matching `crypto_blind`.
- `linking_ctypes.secure_multiply_wrapper` retains its legacy Python name but
  computes ordinary `(a*b)%m`, encodes every limb, and checks errors.

Automatic dispatch uses Comba below 64 limbs and Karatsuba otherwise. A nonzero
legacy mode flag always selects Comba. NTT remains directly callable for
experiments: the local benchmark found no winning NTT crossover within the
supported range. These thresholds are provisional and should be remeasured on
the target hardware. This is an empirical comparison, not an optimality claim.

See [mathematical notes](docs/engineering/CRYPTO-ARITHMETIC.md) and
[memory review](docs/engineering/CRYPTO-MEMORY-REVIEW.md).

## Separate Montgomery constant-flow candidate

`crypto_montgomery_ct.h` defines a public modulus context and a separate
capacity-checked API for secret reduced operands. It does not call the legacy
variable-time dispatcher. See [scope and evidence](docs/engineering/CRYPTO-CONSTANT-FLOW.md).

**Not cleared for secret use:** an extended local timing test crossed dudect's
threshold at 16 limbs. Constant-flow instrumentation and arithmetic checks do
not settle this timing signal. The PR remains experimental. A 2026-11-22
run on GitHub-hosted runners, on code identical to `main`, did not reproduce
the 16-limb crossing at O2 or O3, and its deliberate-leak controls fired. One
attempt's input-only control crossed, and shared runners are not controlled
hardware, so this does not clear it
([details](docs/engineering/CRYPTO-CONSTANT-FLOW.md#diagnostic-matrix-2026-11-22-github-hosted-runners)).

## Public-number primality research

See [paper verification and timing](docs/paper-verification-and-timing.md) for the
opt-in AKS test, supplied-factor verifier, and public-input timing comparison.
