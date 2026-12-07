/*
 * SPDX-FileCopyrightText: 2026 Donovan Worrell
 *
 * SPDX-License-Identifier: Apache-2.0
 * Catalyst-File-ID: urn:uuid:ceebc096-237f-48d2-af19-361e7d3beefb
 */
/*
 * Reference implementation of the AKS primality decision procedure,
 * with conservative integer bounds and a deliberately small input range.
 * Does not search for factors, discrete logs, or cryptographic keys.
 * Source: Agrawal, Kayal and Saxena, PRIMES is in P, algorithm in Section 4.
 * https://annals.math.princeton.edu/2004/160-2/p12
 */
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_N = 4096 };
enum result { ERROR = -1, COMPOSITE = 0, PRIME = 1 };

static unsigned gcd(unsigned a, unsigned b)
{
    while (b) { unsigned t = a % b; a = b; b = t; }
    return a;
}

static unsigned bit_length(unsigned x)
{
    unsigned b = 0;
    for (; x; x >>= 1) ++b;
    return b;
}

static int perfect_power(unsigned n)
{
    /* Any base of a perfect power with exponent >=2 is <= sqrt(n). */
    for (unsigned b = 2; b <= n / b; ++b) {
        unsigned v = b;
        while (v <= n / b) {
            v *= b;
            if (v == n) return 1;
        }
    }
    return 0;
}

/*
 * Polynomial product used by step 5 of AKS, PRIMES is in P (2004), §4.
 * Multiply r-element coefficient vectors in (Z/nZ)[X]/(X^r-1).
 * out is disjoint from both inputs; the inputs may alias for squaring.
 */
static void poly_mul(unsigned *out, const unsigned *a, const unsigned *b,
                     unsigned r, unsigned n)
{
    for (unsigned i = 0; i < r; ++i) {
        out[i] = 0;
    }
    for (unsigned i = 0; i < r; ++i) {
        if (!a[i]) continue;
        for (unsigned j = 0; j < r; ++j) {
            if (!b[j]) continue;
            unsigned k = i + j;
            if (k >= r) k -= r;
            out[k] = (unsigned)((out[k] + (uint64_t)a[i] * b[j]) % n);
        }
    }
}

/*
 * AKS §4, step 5: check (X + a)^n = X^n + a modulo (X^r - 1, n).
 * Partition the caller's workspace into three disjoint r-element vectors.
 * Only acc and base need initial values: poly_mul initializes every element
 * of tmp before it is read, including after the vectors swap roles.
 */
static int congruence(unsigned *buf, unsigned r, unsigned n, unsigned a)
{
    unsigned *acc = buf, *base = buf + r, *tmp = buf + 2 * r;
    for (unsigned i = 0; i < r; ++i) {
        acc[i] = 0;
        base[i] = 0;
    }
    acc[0] = 1;
    base[0] = a % n;
    base[1] = 1;
    for (unsigned e = n; e; e >>= 1) {
        if (e & 1U) {
            poly_mul(tmp, acc, base, r, n);
            unsigned *swap = acc; acc = tmp; tmp = swap;
        }
        if (e > 1) {
            poly_mul(tmp, base, base, r, n);
            unsigned *swap = base; base = tmp; tmp = swap;
        }
    }
    /* Coefficients of X^n + a, including when both terms land at index 0. */
    for (unsigned i = 0; i < r; ++i) {
        unsigned expected = ((i == n % r) + (i == 0 ? a : 0)) % n;
        if (acc[i] != expected) return 0;
    }
    return 1;
}

/*
 * AKS §4, step 2: the smallest r with ord_r(n) > bits^2, where
 * bits = bit_length(n) >= log2(n), so this order threshold is no weaker
 * than the paper's. Returns 0 if no r <= n^2+1 qualifies; that cap is a
 * resource guard, not an inference about compositeness. In practice the
 * bounded test finds r quickly.
 */
static unsigned aks_r(unsigned n, unsigned bits)
{
    unsigned limit = bits * bits;
    for (unsigned r = 2; r <= n * n + 1; ++r) {
        if (gcd(n, r) != 1) continue;
        unsigned v = 1, k;
        for (k = 1; k <= limit; ++k) {
            v = (unsigned)(((uint64_t)v * n) % r);
            if (v == 1) break;
        }
        if (k > limit) return r;
    }
    return 0;
}

/*
 * Agrawal, Kayal and Saxena, PRIMES is in P (2004), §4, steps 1–6.
 * https://doi.org/10.4007/annals.2004.160.781
 * The input cap, conservative integer rounding and resource guard are local
 * implementation choices. If non-NULL, tested counts polynomial checks.
 */
static enum result aks(unsigned n, unsigned *tested)
{
    if (n < 2 || n > MAX_N) return ERROR;
    if (n == 2) return PRIME;
    if (perfect_power(n)) return COMPOSITE;
    unsigned bits = bit_length(n), r = aks_r(n, bits);
    if (!r) return ERROR;
    for (unsigned a = 2; a <= r && a < n; ++a)
        if (gcd(a, n) != 1) return COMPOSITE;
    if (n <= r) return PRIME;

    unsigned phi = 0, root = 1;
    for (unsigned a = 1; a <= r; ++a) phi += gcd(a, r) == 1;
    while ((uint64_t)root * root < phi) ++root;
    unsigned bound = root * bits; /* Rounds up relative to the paper. */
    /*
     * The preceding return guarantees 2 <= r < n <= MAX_N.
     * Three r-element vectors therefore fit in this fixed-size, call-local
     * workspace. The CLI does not retain it between calls or allocate it
     * on the heap.
     */
    unsigned buf[3 * MAX_N];
    enum result result = PRIME;
    for (unsigned a = 1; a <= bound; ++a) {
        if (tested) ++*tested;
        if (!congruence(buf, r, n, a)) { result = COMPOSITE; break; }
    }
    return result;
}

static int parse(const char *s, unsigned max, unsigned *value)
{
    if (!*s) return 0;
    for (const char *p = s; *p; ++p) if (*p < '0' || *p > '9') return 0;
    char *end;
    errno = 0;
    unsigned long x = strtoul(s, &end, 10);
    if (errno || *end || x > max) return 0;
    *value = (unsigned)x;
    return 1;
}

/*
 * Local verifier, not a factoring algorithm from a paper. Confirm each
 * supplied factor is prime using AKS §4, and divide it out exactly once per
 * occurrence. Accept only if the quotient is 1 after the last factor.
 */
static int verify(unsigned n, const unsigned *factors, size_t count)
{
    if (n < 2 || !count) return 0;
    for (size_t i = 0; i < count; ++i) {
        unsigned p = factors[i];
        if (p < 2 || n % p || aks(p, NULL) != PRIME) return 0;
        n /= p;
    }
    return n == 1;
}

/* log10 of the leading L_N[alpha,c] term, with N approximated as 2^bits. */
static double leading_term(unsigned bits, double alpha, double c)
{
    double ln_n = bits * log(2.0);
    return c * pow(ln_n, alpha) * pow(log(ln_n), 1.0 - alpha) / log(10.0);
}

/*
 * Step 5 on its own. aks() never reaches it for a composite in this input
 * range: r > bits^2 exceeds sqrt(n), so step 3's gcd loop finds a factor
 * first. Call congruence() directly, with the r that aks_r() picks, so the
 * step is seen to reject composites, including Fermat pseudoprimes to base
 * 2 (341, 2047, 4033) and Carmichael numbers (561, 1105, 1729), and to
 * accept primes.
 */
static int selftest_congruence(void)
{
    static const unsigned composite[] = {341, 561, 1105, 1729, 2047, 4033};
    static const unsigned prime[] = {1021, 4093};
    unsigned buf[3 * MAX_N];
    for (size_t i = 0; i < sizeof composite / sizeof composite[0]; ++i) {
        unsigned n = composite[i], r = aks_r(n, bit_length(n));
        if (!r || r >= n) return 0;
        for (unsigned a = 1; a <= 3; ++a)
            if (congruence(buf, r, n, a)) return 0;
    }
    for (size_t i = 0; i < sizeof prime / sizeof prime[0]; ++i) {
        unsigned n = prime[i], r = aks_r(n, bit_length(n));
        if (!r || r >= n) return 0;
        for (unsigned a = 1; a <= 3; ++a)
            if (!congruence(buf, r, n, a)) return 0;
    }
    return 1;
}

static int selftest(void)
{
    unsigned tested = 0;
    unsigned char nonprime[MAX_N + 1] = {0};
    for (unsigned p = 2; p <= MAX_N / p; ++p)
        if (!nonprime[p])
            for (unsigned i = p * p; i <= MAX_N; i += p) nonprime[i] = 1;
    for (unsigned n = 2; n <= 257; ++n)
        if (aks(n, &tested) != (nonprime[n] ? COMPOSITE : PRIME)) return 0;
    const unsigned cases[] = {289, 341, 561, 1021, 2047, 4093, 4096};
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i) {
        unsigned n = cases[i];
        if (aks(n, &tested) != (nonprime[n] ? COMPOSITE : PRIME)) return 0;
    }
    unsigned a[] = {2, 2, 3, 3, 5}, b[] = {9, 20};
    return tested && selftest_congruence() && verify(180, a, 5) && !verify(180, a, 4) &&
           !verify(180, b, 2) && aks(1, NULL) == ERROR &&
           aks(MAX_N + 1, NULL) == ERROR &&
           fabs(leading_term(2048, 0.5, 1) -
                sqrt(2048 * log(2.0) * log(2048 * log(2.0))) / log(10.0)) < 1e-10;
}

/* Independent exact yes/no oracle for the fixed, public benchmark fixtures. */
static enum result division_prime(unsigned n)
{
    for (unsigned d = 2; d <= n / d; ++d)
        if (n % d == 0) return COMPOSITE;
    return PRIME;
}

static enum result aks_public(unsigned n)
{
    return aks(n, NULL);
}

/*
 * Local benchmark harness; this design and its results are not from a paper.
 * CPU time across repeated calls on identical public fixtures. Verify the
 * answers while timing. Volatile input reads prevent compiler hoisting;
 * volatile dispatch keeps both methods behind the same call boundary.
 */
static int measure(enum result (*method)(unsigned), unsigned rounds,
                   double *ticks)
{
    static const volatile unsigned inputs[] = {97, 221, 257, 289, 341, 561};
    static const enum result expected[] = {
        PRIME, COMPOSITE, PRIME, COMPOSITE, COMPOSITE, COMPOSITE
    };
    enum result (*volatile checked)(unsigned) = method;
    clock_t start = clock();
    if (start == (clock_t)-1) return 0;
    for (unsigned r = 0; r < rounds; ++r)
        for (size_t i = 0; i < sizeof expected / sizeof expected[0]; ++i)
            if (checked(inputs[i]) != expected[i]) return 0;
    clock_t end = clock();
    if (end == (clock_t)-1 || end < start) return 0;
    *ticks = (double)end - (double)start;
    return 1;
}

static int benchmark(void)
{
    double a = 0.0, b = 0.0;
    const unsigned aks_rounds = 20, reference_rounds = 100000;
    if (!measure(aks_public, 1, &a) || !measure(division_prime, 1, &b) ||
        !measure(aks_public, aks_rounds, &a) ||
        !measure(division_prime, reference_rounds, &b)) {
        fputs("Benchmark failed or CPU timer unavailable.\n", stderr);
        return 1;
    }
    puts("Process CPU time per six public primality checks, including answer checks:");
    if (a < 10.0) puts("AKS: below timer resolution threshold");
    else printf("AKS: %.3f us/batch\n", a * 1e6 / CLOCKS_PER_SEC / aks_rounds);
    if (b < 10.0) puts("Trial-division reference: below timer resolution threshold");
    else printf("Trial-division reference: %.3f us/batch\n",
                b * 1e6 / CLOCKS_PER_SEC / reference_rounds);
    puts("Public primality tests only; not factoring speed or side-channel evidence.");
    return 0;
}

int main(int argc, char **argv)
{
    unsigned n;
    if (argc == 2 && !strcmp(argv[1], "benchmark")) return benchmark();
    if (argc == 2 && !strcmp(argv[1], "selftest")) {
        int ok = selftest();
        puts(ok ? "Self-tests passed (including the AKS polynomial step on primes and composites)." : "Self-test failed.");
        return ok ? 0 : 1;
    }
    if (argc == 3 && !strcmp(argv[1], "aks") && parse(argv[2], MAX_N, &n)) {
        enum result r = aks(n, NULL);
        if (r == ERROR) { fputs("Input out of range or computation unavailable.\n", stderr); return 2; }
        puts(r == PRIME ? "prime" : "composite");
        return 0;
    }
    if (argc >= 4 && argc <= 15 && !strcmp(argv[1], "verify") &&
        parse(argv[2], MAX_N, &n)) {
        unsigned f[12];
        for (int i = 3; i < argc; ++i) if (!parse(argv[i], MAX_N, &f[i - 3])) return 2;
        int ok = verify(n, f, (size_t)(argc - 3));
        puts(ok ? "valid supplied factorization" : "invalid supplied factorization");
        return ok ? 0 : 1;
    }
    if (argc == 3 && !strcmp(argv[1], "estimate") && parse(argv[2], 1000000, &n) && n >= 2) {
        printf("N approximated as 2^%u; log10 of leading terms only:\n", n);
        /*
         * Cogentic, Unconditional Integer Factorization in Time L_N[1/3, O(1)]:
         * use only the stated leading expected-time parameters (1/3, 105).
         * https://github.com/google-research/google-research/blob/master/cogentic_research_papers/integer_factorization/README.md
         */
        printf("Cogentic L[1/3,105]: %.3f\n", leading_term(n, 1.0 / 3.0, 105));
        /*
         * Lenstra and Pomerance, A Rigorous Time Bound for Factoring Integers
         * (1992), Theorem 10.5: retain (1/2, 1), omitting the o(1) term.
         * https://doi.org/10.1090/S0894-0347-1992-1137100-0
         * Neither estimate implements the corresponding factoring algorithm.
         */
        printf("Lenstra-Pomerance L[1/2,1]: %.3f\n", leading_term(n, 0.5, 1));
        puts("Not measured runtimes, calibrated costs, or finite-input guarantees.");
        return 0;
    }
    fputs("Usage: research_paper_checks selftest | benchmark | aks N | verify N P1 [P2 ... P12] | estimate BITS\n"
          "N and each P are at most 4096; verify takes 1 to 12 factors.\n", stderr);
    return 2;
}
