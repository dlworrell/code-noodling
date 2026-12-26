/-
SPDX-FileCopyrightText: 2026 Donovan Worrell

SPDX-License-Identifier: Apache-2.0
Catalyst-File-ID: urn:uuid:cfc0830f-f1ea-49eb-8e45-85729ec84595
-/
import CryptoPipelinePocklington
import CryptoPipelineEcpp

/-!
# Whole certificates

`crypto_pocklington_verify`, `crypto_ecpp_verify` and `crypto_mixed_verify`
check each node or step, follow every link to the number it claims is prime,
and refuse cycles. What they accept is therefore a finite derivation built
from the rules below, and `Proven.prime` says that every number derived this
way is prime.

`leaf` stands for `crypto_is_prime_u64`, the 64-bit test at the ends of a
certificate. That it is right for 64-bit numbers rests on a published
computation and is the hypothesis `hleaf`.
-/

namespace CryptoPipeline.Cert

/-- A Pocklington certificate tree (`crypto_pocklington_verify`). -/
inductive PocklingtonProven (leaf : ℕ → Prop) : ℕ → Prop
  | leaf {n : ℕ} : leaf n → PocklingtonProven leaf n
  | node {N : ℕ} {fs : List Pocklington.Factor} :
      Pocklington.Node N fs → (∀ f ∈ fs, PocklingtonProven leaf f.q) → PocklingtonProven leaf N

/-- An accepted Pocklington certificate proves its number prime. Hasse's bound
is not needed. -/
theorem PocklingtonProven.prime {leaf : ℕ → Prop} (hleaf : ∀ n, leaf n → n.Prime) {N : ℕ}
    (h : PocklingtonProven leaf N) : N.Prime := by
  induction h with
  | leaf h => exact hleaf _ h
  | node h _ ih => exact h.prime ih

/-- A mixed certificate (`crypto_mixed_verify`): Pocklington nodes and ECPP
steps in one graph. A plain ECPP chain (`crypto_ecpp_verify`) is the case with
no Pocklington nodes. -/
inductive Proven (leaf : ℕ → Prop) : ℕ → Prop
  | leaf {n : ℕ} : leaf n → Proven leaf n
  | pocklington {N : ℕ} {fs : List Pocklington.Factor} :
      Pocklington.Node N fs → (∀ f ∈ fs, Proven leaf f.q) → Proven leaf N
  | ecpp {N : ℕ} {a x y : ZMod N} {k q : ℕ} :
      Ecpp.Step N a x y k q → Proven leaf q → Proven leaf N

/-- Given Hasse's bound, an accepted mixed certificate proves its number
prime. -/
theorem Proven.prime (hasse : Ecpp.HasseUpperBound) {leaf : ℕ → Prop}
    (hleaf : ∀ n, leaf n → n.Prime) {N : ℕ} (h : Proven leaf N) : N.Prime := by
  induction h with
  | leaf h => exact hleaf _ h
  | pocklington h _ ih => exact h.prime ih
  | ecpp h _ ih => exact h.prime hasse ih

end CryptoPipeline.Cert
