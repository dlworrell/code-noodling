<!--
SPDX-FileCopyrightText: 2026 Donovan Worrell
SPDX-License-Identifier: Apache-2.0
Catalyst-File-ID: urn:uuid:26ca95a7-afdb-4dc7-8dcb-5d361f7b2a25
-->

# Public-number primality research

This opt-in tool is a bounded implementation of [AKS primality testing](https://annals.math.princeton.edu/2004/160-2/p12),
a verifier for caller-supplied prime factorizations, and a comparison of two published
leading-term expressions. It is separate from the library and production targets;
it is not constant time and must only be used on public inputs.

```sh
make -C crypto_pipeline check-paper-research
crypto_pipeline/research_paper_checks aks 4093
crypto_pipeline/research_paper_checks verify 221 13 17
crypto_pipeline/research_paper_checks benchmark
crypto_pipeline/research_paper_checks estimate 2048
```

The subcommands are `selftest` (run by `make check-paper-research`),
`aks N` (prints `prime` or `composite`), `verify N P1 [P2 ... P12]`,
`benchmark` and `estimate BITS`. `N` and every factor `P` are at most 4096,
and `verify` takes at most 12 factors, listing a repeated prime once per
occurrence. `estimate` takes `BITS` from 2 to 1000000. A command outside
this form prints the usage text and exits 2.

- **Measure:** Process CPU time per batch for the AKS implementation versus a
  simple exact primality predicate on the same six fixed public inputs. Each
  method gets a warm-up and repeated answer-checked batches. Batch counts
  differ to give the faster reference an adequate sampling window. Record
  the host, compiler and flags when sharing measured results. This does
  not measure factor search, and says nothing about side-channel resistance.
- **Estimate:** The log10 of the leading L-notation terms from the
  [Cogentic preprint](https://github.com/google-research/google-research/blob/master/cogentic_research_papers/integer_factorization/README.md)
  and [Lenstra–Pomerance](https://doi.org/10.1090/S0894-0347-1992-1137100-0).
  These numbers are not measured runtimes, concrete attack costs, or
  proven finite-input guarantees.
- **Verify:** Inputs to AKS and the supplied decomposition verifier are
  bounded to 4096. The tool never searches for a decomposition or a discrete log.
  The self-test compares AKS with a reference sieve. In this input range
  AKS only reaches the polynomial congruence step (step 5) for primes:
  every composite is rejected first as a perfect power or by the gcd step,
  because r exceeds sqrt(n). The self-test therefore also calls the
  congruence step directly, with the r that AKS would choose, and requires
  it to reject Fermat pseudoprimes and Carmichael numbers (341, 561, 1105,
  1729, 2047, 4033) and to accept primes (1021, 4093).
