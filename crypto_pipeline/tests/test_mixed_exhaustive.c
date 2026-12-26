/*
 * SPDX-FileCopyrightText: 2026 Donovan Worrell
 *
 * SPDX-License-Identifier: Apache-2.0
 * Catalyst-File-ID: urn:uuid:eb66a97b-e3a8-45ed-bd57-266dbfd342b8
 */

/* Exhaustive soundness checks of ECPP steps and of links between nodes, on
 * small numbers. test_cert_exhaustive.c does the same for Pocklington nodes.
 *
 * ECPP steps. For every composite N < ECPP_LIMIT with gcd(N, 6) = 1, every a
 * and x, every y up to sign, and every prime q < N, no step may be accepted,
 * with k = 1 (so Q runs over every affine point) or k = 3 (so Q can be the
 * identity modulo one prime factor of N only; the formulas collapse for points
 * of order 2, so k = 2 does not reach that case). For every prime N
 * in [23, ECPP_LIMIT) some step must be accepted, so the search is not vacuous.
 * Smaller primes have no step: their q would have to be N or more.
 *
 * Links. A pool holds nodes that pass their own arithmetic check, including
 * nodes for composite N that rely on a composite q. Only correct link checks
 * reject those. Every certificate of three pool nodes, with every link in
 * [-1, 3], must be accepted exactly when an independent walk says so, and only
 * for a prime root. */

#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>

#ifdef NDEBUG
#error "Test assertions must remain enabled"
#endif
#include "crypto_checks_internal.h"
#include "crypto_mixed.h"

#ifndef ECPP_LIMIT
#define ECPP_LIMIT 56u
#endif
#ifndef LINK_LIMIT
#define LINK_LIMIT 128u
#endif
#define POOL_MAX 64u
#define SLOTS 3

static int is_prime(unsigned n) {
    if (n < 2) return 0;
    for (unsigned d = 2; d * d <= n; ++d) {
        if (n % d == 0) return 0;
    }
    return 1;
}

/* ---- ECPP steps -------------------------------------------------------- */

static unsigned long long steps_checked;

static int step_accepted(unsigned n, unsigned a, unsigned x, unsigned y, unsigned k, unsigned q) {
    limb_t ln[1] = {n}, la[1] = {a}, lx[1] = {x}, ly[1] = {y}, lk[1] = {k}, lq[1] = {q};
    crypto_ecpp_step step = {ln, la, lx, ly, lk, lq, 1};
    size_t failed = 0;
    errno = 0;
    ++steps_checked;
    int rc = crypto_ecpp_verify(&step, 1, 0, &failed);
    if (rc != 0) assert(errno == EINVAL || errno == EDOM);
    return rc == 0;
}

/* Finds an accepted step for n, or returns 0. */
static int find_step(unsigned n) {
    for (unsigned a = 0; a < n; ++a) {
        for (unsigned x = 0; x < n; ++x) {
            for (unsigned y = 0; 2 * y <= n; ++y) {
                for (unsigned q = 2; q < n; ++q) {
                    if (!is_prime(q)) continue;
                    for (unsigned k = 1; k <= 3; k += 2) {
                        if (step_accepted(n, a, x, y, k, q)) {
                            if (!is_prime(n)) {
                                printf("accepted composite N=%u: a=%u P=(%u,%u) k=%u q=%u\n",
                                       n, a, x, y, k, q);
                            }
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

static int check_steps(void) {
    unsigned composites = 0, primes = 0;
    for (unsigned n = 5; n < ECPP_LIMIT; n += 2) {
        if (n % 3 == 0) continue;
        if (!is_prime(n)) {
            if (find_step(n)) return 1;
            ++composites;
        } else if (n >= 23) {
            if (!find_step(n)) {
                printf("no step found for the prime %u\n", n);
                return 1;
            }
            ++primes;
        }
    }
    printf("%llu ECPP steps checked: none of %u composites accepted, all %u primes in [23, %u) proven\n",
           steps_checked, composites, primes, (unsigned)ECPP_LIMIT);
    return 0;
}

/* ---- links ------------------------------------------------------------- */

typedef struct pool_node {
    unsigned kind, n, q;
    limb_t ln[1], la[1], lx[1], ly[1], lk[1], lq[1];
} pool_node;

static pool_node pool[POOL_MAX];
static size_t pool_size;

/* Builds the checker's view of a pool node whose q is proven by `child`. */
static crypto_mixed_node view(const pool_node *p, int32_t child, crypto_pocklington_factor *factor,
                              crypto_pocklington_node *node, crypto_ecpp_step *step) {
    if (p->kind == CRYPTO_MIXED_POCKLINGTON) {
        *factor = (crypto_pocklington_factor){.prime = p->lq, .exponent = 1, .base = p->la,
                                             .child = child};
        *node = (crypto_pocklington_node){.n = p->ln, .limbs = 1, .factors = factor,
                                          .factor_count = 1};
        return (crypto_mixed_node){CRYPTO_MIXED_POCKLINGTON, -1, node, NULL};
    }
    *step = (crypto_ecpp_step){p->ln, p->la, p->lx, p->ly, p->lk, p->lq, 1};
    return (crypto_mixed_node){CRYPTO_MIXED_ECPP, child, NULL, step};
}

/* Adds the node to the pool if its own arithmetic check passes. */
static int offer(unsigned kind, unsigned n, unsigned q, unsigned a, unsigned x, unsigned y) {
    pool_node p = {kind, n, q, {n}, {a}, {x}, {y}, {1}, {q}};
    crypto_pocklington_factor factor;
    crypto_pocklington_node node;
    crypto_ecpp_step step;
    (void)view(&p, 0, &factor, &node, &step);      /* child 0: q is left to the caller */
    uint64_t used = 0;
    int rc = kind == CRYPTO_MIXED_POCKLINGTON ? crypto_pocklington_check_node(&node, &used, 0)
                                              : crypto_ecpp_check_step(&step, &used, 0);
    if (rc != 0) return 0;
    assert(pool_size < POOL_MAX);
    pool[pool_size++] = p;
    return 1;
}

static void offer_pocklington(unsigned n, unsigned q) {
    for (unsigned a = 2; a + 2 <= n; ++a) {
        if (offer(CRYPTO_MIXED_POCKLINGTON, n, q, a, 0, 0)) return;
    }
}

static void offer_ecpp(unsigned n, unsigned q) {
    for (unsigned a = 0; a < n; ++a) {
        for (unsigned x = 0; x < n; ++x) {
            for (unsigned y = 1; 2 * y <= n; ++y) {
                if (offer(CRYPTO_MIXED_ECPP, n, q, a, x, y)) return;
            }
        }
    }
}

/* What the answer should be. A linked q equals a smaller N, so this ends. */
static int proven(const size_t pick[SLOTS], const int32_t link[SLOTS], size_t i) {
    const pool_node *p = &pool[pick[i]];
    if (link[i] == -1) return is_prime(p->q);
    if (link[i] >= SLOTS) return 0;
    size_t child = (size_t)link[i];
    return pool[pick[child]].n == p->q && proven(pick, link, child);
}

static int check_links(void) {
    for (unsigned n = 5; n < LINK_LIMIT; n += 2) {
        for (unsigned q = 5; q < n; q += 2) {
            if ((n - 1) % q == 0) offer_pocklington(n, q);
        }
    }
    /* ECPP nodes for N = 31 that rely on every q they can. */
    for (unsigned q = 9; q < 31; q += 2) offer_ecpp(31, q);

    unsigned composite_n = 0, composite_q = 0, ecpp = 0;
    for (size_t i = 0; i < pool_size; ++i) {
        composite_n += !is_prime(pool[i].n);
        composite_q += !is_prime(pool[i].q);
        ecpp += pool[i].kind == CRYPTO_MIXED_ECPP;
    }
    assert(composite_n && composite_q && ecpp);

    unsigned long long checked = 0, accepted = 0, linked = 0;
    size_t pick[SLOTS];
    int32_t link[SLOTS];
    unsigned long long total = 1;
    for (int s = 0; s < SLOTS; ++s) total *= pool_size * (SLOTS + 2);
    for (unsigned long long code = 0; code < total; ++code) {
        unsigned long long rest = code;
        crypto_pocklington_factor factors[SLOTS];
        crypto_pocklington_node pock[SLOTS];
        crypto_ecpp_step steps[SLOTS];
        crypto_mixed_node nodes[SLOTS];
        for (int s = 0; s < SLOTS; ++s) {
            pick[s] = (size_t)(rest % pool_size);
            rest /= pool_size;
            link[s] = (int32_t)(rest % (SLOTS + 2)) - 1;
            rest /= SLOTS + 2;
            nodes[s] = view(&pool[pick[s]], link[s], &factors[s], &pock[s], &steps[s]);
        }
        size_t failed = 0;
        errno = 0;
        ++checked;
        int ok = crypto_mixed_verify(nodes, SLOTS, 0, 0, 0, &failed) == 0;
        if (!ok) assert(errno == EINVAL || errno == EDOM);
        if (ok != proven(pick, link, 0) || (ok && !is_prime(pool[pick[0]].n))) {
            printf("wrong answer %d for root N=%u q=%u\n", ok, pool[pick[0]].n, pool[pick[0]].q);
            for (int s = 0; s < SLOTS; ++s) {
                printf("  node %d: kind %u N=%u q=%u link %d\n", s, pool[pick[s]].kind,
                       pool[pick[s]].n, pool[pick[s]].q, (int)link[s]);
            }
            return 1;
        }
        accepted += ok;
        linked += ok && link[0] != -1;
    }
    assert(linked > 0);
    printf("%zu pool nodes: %u for a composite N, %u relying on a composite q, %u ECPP\n",
           pool_size, composite_n, composite_q, ecpp);
    printf("%llu three-node certificates checked: %llu accepted, %llu of them through a link\n",
           checked, accepted, linked);
    return 0;
}

int main(void) {
    printf("=== exhaustive ECPP and link soundness ===\n");
    if (check_steps() != 0 || check_links() != 0) return 1;
    printf("=== exhaustive ECPP and link soundness passed ===\n");
    return 0;
}
