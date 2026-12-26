/-
SPDX-FileCopyrightText: 2026 Donovan Worrell

SPDX-License-Identifier: Apache-2.0
Catalyst-File-ID: urn:uuid:917b2ea6-e3d4-4155-a7b5-1f173fa740c0
-/
import Mathlib

/-!
# Pocklington's criterion, as `crypto_cert.c` checks it

`check_node` in `crypto_cert.c` accepts `N` when, for a list of factors
`(q, e, a)` and `F = ∏ q ^ e`:

* `N` is odd and `N > 2`;
* every `q` is prime (a 64-bit leaf, or a child node);
* `F ∣ N - 1` and `N < F ^ 2`;
* for `x = a ^ ((N - 1) / q) mod N`: `x ^ q mod N = 1` and `gcd (x - 1, N) = 1`.

`Pocklington.Node` states those conditions on natural numbers and
`Pocklington.Node.prime` proves that they make `N` prime. The C code does not
check that the listed `q` are distinct. The theorem does not assume it either.

The correspondence between this model and the C source is by inspection. It is
not proved here.
-/

namespace CryptoPipeline.Pocklington

/-- One entry of a node's factor list. -/
structure Factor where
  q : ℕ
  e : ℕ
  a : ℕ

/-- The factored part `F = ∏ q ^ e` of `N - 1`. -/
def factored (fs : List Factor) : ℕ := (fs.map fun f => f.q ^ f.e).prod

/-- The modular conditions checked for one factor. -/
def Witness (N : ℕ) (f : Factor) : Prop :=
  (f.a ^ ((N - 1) / f.q) % N) ^ f.q % N = 1 ∧
    Nat.Coprime (f.a ^ ((N - 1) / f.q) % N - 1) N

/-- What `check_node` checks, apart from the primality of each `q`. -/
structure Node (N : ℕ) (fs : List Factor) : Prop where
  one_lt : 1 < N
  dvd : factored fs ∣ N - 1
  sq_gt : N < factored fs ^ 2
  witness : ∀ f ∈ fs, Witness N f

/-- Key step: `q` occurs in `p - 1` at least as often as in `N - 1`, for every
prime `p` dividing `N`. -/
theorem factorization_le {N p : ℕ} (hN : 1 < N) (hp : p.Prime) (hpN : p ∣ N) {f : Factor}
    (hq : f.q.Prime) (hqN : f.q ∣ N - 1) (hw : Witness N f) :
    (N - 1).factorization f.q ≤ (p - 1).factorization f.q := by
  haveI : Fact p.Prime := ⟨hp⟩
  obtain ⟨h1, h2⟩ := hw
  set m := (N - 1) / f.q with hm
  have hmq : m * f.q = N - 1 := Nat.div_mul_cancel hqN
  set x := f.a ^ m % N with hx
  -- `x` and `a ^ m` agree modulo `p`.
  have hxp : (x : ZMod p) = (f.a : ZMod p) ^ m := by
    have h := (Nat.mod_modEq (f.a ^ m) N).of_dvd hpN
    have h' := (ZMod.natCast_eq_natCast_iff _ _ _).2 h
    rw [hx, h']; push_cast; rfl
  have hxq : (x : ZMod p) ^ f.q = 1 := by
    have h : x ^ f.q ≡ 1 [MOD N] := by
      unfold Nat.ModEq; rw [h1, Nat.mod_eq_of_lt hN]
    have h' := (ZMod.natCast_eq_natCast_iff _ _ _).2 (h.of_dvd hpN)
    simpa using h'
  have hx0 : x ≠ 0 := by
    rintro h0
    rw [h0, zero_pow hq.ne_zero] at h1
    simp at h1
  have hx1 : (x : ZMod p) ≠ 1 := by
    intro h
    have h' : ((x - 1 : ℕ) : ZMod p) = 0 := by
      rw [Nat.cast_sub (Nat.one_le_iff_ne_zero.2 hx0), h]; simp
    have hd : p ∣ x - 1 := (ZMod.natCast_zmod_eq_zero_iff_dvd _ _).1 h'
    exact hp.one_lt.ne' (Nat.dvd_one.1 (h2 ▸ Nat.dvd_gcd hd hpN))
  set b : ZMod p := (f.a : ZMod p) with hb
  have hbN : b ^ (N - 1) = 1 := by rw [← hmq, pow_mul, ← hxp, hxq]
  have hbm : b ^ m ≠ 1 := by rw [← hxp]; exact hx1
  have hN1 : N - 1 ≠ 0 := by omega
  have hb0 : b ≠ 0 := by
    intro h; rw [h, zero_pow hN1] at hbN; exact zero_ne_one hbN
  have hdN : orderOf b ∣ N - 1 := orderOf_dvd_of_pow_eq_one hbN
  have hdp : orderOf b ∣ p - 1 := orderOf_dvd_of_pow_eq_one (ZMod.pow_card_sub_one_eq_one hb0)
  have hp1 : p - 1 ≠ 0 := by have := hp.two_le; omega
  have hd0 : orderOf b ≠ 0 := fun h => hN1 (by simpa [h] using hdN)
  -- The cofactor of the order in `N - 1` is prime to `q`.
  obtain ⟨c, hc⟩ := hdN
  have hc0 : c ≠ 0 := by rintro rfl; simp at hc; omega
  have hqc : ¬ f.q ∣ c := by
    rintro ⟨d, rfl⟩
    apply hbm
    have : m = orderOf b * d := by
      apply Nat.eq_of_mul_eq_mul_right hq.pos
      rw [hmq, hc]; ring
    rw [this, pow_mul, pow_orderOf_eq_one, one_pow]
  calc (N - 1).factorization f.q
      = (orderOf b).factorization f.q := by
        rw [hc, Nat.factorization_mul hd0 hc0, Finsupp.add_apply,
          Nat.factorization_eq_zero_of_not_dvd hqc, add_zero]
    _ ≤ (p - 1).factorization f.q :=
        (Nat.factorization_le_iff_dvd hd0 hp1).2 hdp f.q

/-- A prime dividing `F` is one of the listed `q`. -/
theorem mem_of_dvd_factored {fs : List Factor} (hq : ∀ f ∈ fs, f.q.Prime) {r : ℕ}
    (hr : r.Prime) (h : r ∣ factored fs) : ∃ f ∈ fs, f.q = r := by
  obtain ⟨y, hy, hry⟩ := (hr.prime.dvd_prod_iff).1 h
  obtain ⟨f, hf, rfl⟩ := List.mem_map.1 hy
  exact ⟨f, hf, ((Nat.prime_dvd_prime_iff_eq hr (hq f hf)).1 (hr.dvd_of_dvd_pow hry)).symm⟩

/-- Every prime factor of `N` is `1` modulo `F`. -/
theorem factored_dvd {N : ℕ} {fs : List Factor} (h : Node N fs) (hq : ∀ f ∈ fs, f.q.Prime)
    {p : ℕ} (hp : p.Prime) (hpN : p ∣ N) : factored fs ∣ p - 1 := by
  have hN1 : N - 1 ≠ 0 := by have := h.one_lt; omega
  have hF0 : factored fs ≠ 0 := fun h0 => hN1 (by simpa [h0] using h.dvd)
  have hp1 : p - 1 ≠ 0 := by have := hp.two_le; omega
  rw [← Nat.factorization_le_iff_dvd hF0 hp1]
  intro r
  by_cases hr : r.Prime
  · by_cases hrF : r ∣ factored fs
    · obtain ⟨f, hf, rfl⟩ := mem_of_dvd_factored hq hr hrF
      exact ((Nat.factorization_le_iff_dvd hF0 hN1).2 h.dvd f.q).trans
        (factorization_le h.one_lt hp hpN hr (hrF.trans h.dvd) (h.witness f hf))
    · simp [Nat.factorization_eq_zero_of_not_dvd hrF]
  · simp [Nat.factorization_eq_zero_of_non_prime _ hr]

/-- **Pocklington's criterion.** A node that passes the checks, with every
listed `q` prime, proves `N` prime. -/
theorem Node.prime {N : ℕ} {fs : List Factor} (h : Node N fs) (hq : ∀ f ∈ fs, f.q.Prime) :
    N.Prime := by
  by_contra hN
  have hN1 := h.one_lt
  have hp : N.minFac.Prime := Nat.minFac_prime hN1.ne'
  have hsq : N.minFac ^ 2 ≤ N := Nat.minFac_sq_le_self (by omega) hN
  have hd := factored_dvd h hq hp N.minFac_dvd
  have hle := Nat.le_of_dvd (by have := hp.two_le; omega) hd
  have hlt : factored fs < N.minFac := by have := hp.two_le; omega
  have := Nat.pow_lt_pow_left hlt (two_ne_zero)
  have := h.sq_gt
  omega

/-- The size condition is needed: `N = 49` with `F = 3` meets every other
condition (the planted bug in `CRYPTO-FUZZING.md`). -/
theorem size_condition_needed :
    ¬ Nat.Prime 49 ∧ factored [⟨3, 1, 18⟩] ∣ 49 - 1 ∧ Witness 49 ⟨3, 1, 18⟩ := by
  refine ⟨by norm_num, by decide, ?_, ?_⟩ <;> norm_num

end CryptoPipeline.Pocklington
