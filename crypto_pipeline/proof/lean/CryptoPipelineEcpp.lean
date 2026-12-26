/-
SPDX-FileCopyrightText: 2026 Donovan Worrell

SPDX-License-Identifier: Apache-2.0
Catalyst-File-ID: urn:uuid:87b61d57-4f3d-4a15-9b4d-d527d8faa49f
-/
import Mathlib

/-!
# The ECPP step, as `crypto_ecpp.c` checks it

`check_step` in `crypto_ecpp.c` works on the curve `y² = x³ + a x + b` modulo
`N`, with `b = y² - x³ - a x` taken from the given point, and computes with
the projective addition formulas of Renes, Costello and Batina (2016,
Algorithm 1). It accepts when

* `N` is odd and `N > 1`;
* `(⌊N^(1/4)⌋ + 2)² ≤ q`;
* `4a³ + 27b²` is a unit modulo `N`;
* `Q = k P` has a unit `Z` coordinate;
* `q Q = (_ : unit : 0)`.

The C code also refuses multiples of 3 and any `a`, `x`, `y`, `k` or `q` that
is not below `N`. The theorem does not need those conditions.

`Ecpp.Step` states those conditions over `ZMod N`, and `Ecpp.Step.prime`
proves that they make `N` prime when `q` is prime. The only unproved input is
Hasse's upper bound, `HasseUpperBound`. It is a hypothesis of the theorem,
never an axiom.

The addition formulas are proved here to compute the group law whenever their
result is not `(0 : 0 : 0)` (`add_rep`), so that property is not assumed. The
Montgomery representation and the limb arithmetic of the C code are not
modelled. The correspondence with the C source is by inspection and tests.
-/

namespace CryptoPipeline.Ecpp

open WeierstrassCurve

/-- Projective coordinates `(X : Y : Z)`. -/
abbrev Coord (R : Type*) := R × R × R

section Formulas

variable {R : Type*} [CommRing R]

/-- `point_add` in `crypto_ecpp.c`, step for step; `b3` is `3b`. -/
def addSteps (a b3 : R) (P Q : Coord R) : Coord R :=
  let (X1, Y1, Z1) := P
  let (X2, Y2, Z2) := Q
  let t0 := X1 * X2; let t1 := Y1 * Y2; let t2 := Z1 * Z2
  let t3 := X1 + Y1; let t4 := X2 + Y2; let t3 := t3 * t4
  let t4 := t0 + t1; let t3 := t3 - t4; let t4 := X1 + Z1
  let t5 := X2 + Z2; let t4 := t4 * t5; let t5 := t0 + t2
  let t4 := t4 - t5; let t5 := Y1 + Z1; let X3 := Y2 + Z2
  let t5 := t5 * X3; let X3 := t1 + t2; let t5 := t5 - X3
  let Z3 := a * t4; let X3 := b3 * t2; let Z3 := X3 + Z3
  let X3 := t1 - Z3; let Z3 := t1 + Z3; let Y3 := X3 * Z3
  let t1 := t0 + t0; let t1 := t1 + t0; let t2 := a * t2
  let t4 := b3 * t4; let t1 := t1 + t2; let t2 := t0 - t2
  let t2 := a * t2; let t4 := t4 + t2; let t2 := t1 * t4
  let Y3 := Y3 + t2; let t2 := t5 * t4; let X3 := t3 * X3
  let X3 := X3 - t2; let t2 := t3 * t1; let Z3 := t5 * Z3
  let Z3 := Z3 + t2
  (X3, Y3, Z3)

/-- The same formulas in closed form. -/
def add (a b : R) (P Q : Coord R) : Coord R :=
  let (X1, Y1, Z1) := P
  let (X2, Y2, Z2) := Q
  let xy := X1 * Y2 + X2 * Y1
  let yz := Y1 * Z2 + Y2 * Z1
  let u := a * (X1 * Z2 + X2 * Z1) + 3 * b * (Z1 * Z2)
  let v := a * (X1 * X2) + 3 * b * (X1 * Z2 + X2 * Z1) - a ^ 2 * (Z1 * Z2)
  let w := 3 * (X1 * X2) + a * (Z1 * Z2)
  (xy * (Y1 * Y2 - u) - yz * v, w * v + (Y1 * Y2 + u) * (Y1 * Y2 - u), yz * (Y1 * Y2 + u) + xy * w)

theorem addSteps_eq (a b : R) (P Q : Coord R) : addSteps a (3 * b) P Q = add a b P Q := by
  obtain ⟨X1, Y1, Z1⟩ := P
  obtain ⟨X2, Y2, Z2⟩ := Q
  simp only [addSteps, add, Prod.mk.injEq]
  refine ⟨?_, ?_, ?_⟩ <;> ring

/-- `scalar_mul`: double, then add `P` when the bit is set, from the top bit
down, starting at `(0 : 1 : 0)`. -/
def smul (a b : R) (P : Coord R) (k : ℕ) : Coord R :=
  if h : k = 0 then (0, 1, 0)
  else
    let D := add a b (smul a b P (k / 2)) (smul a b P (k / 2))
    if k % 2 = 1 then add a b D P else D
termination_by k
decreasing_by all_goals exact Nat.div_lt_self (Nat.pos_of_ne_zero h) one_lt_two

theorem smul_zero (a b : R) (P : Coord R) : smul a b P 0 = (0, 1, 0) := by
  rw [smul]; exact dif_pos rfl

theorem smul_of_ne_zero (a b : R) (P : Coord R) {k : ℕ} (hk : k ≠ 0) :
    smul a b P k =
      if k % 2 = 1 then add a b (add a b (smul a b P (k / 2)) (smul a b P (k / 2))) P
      else add a b (smul a b P (k / 2)) (smul a b P (k / 2)) := by
  rw [smul]; exact dif_neg hk

/-- Apply a ring homomorphism to each coordinate. -/
def mapCoord {S : Type*} [CommRing S] (f : R →+* S) (P : Coord R) : Coord S :=
  (f P.1, f P.2.1, f P.2.2)

variable {S : Type*} [CommRing S] (f : R →+* S)

theorem map_add (a b : R) (P Q : Coord R) :
    mapCoord f (add a b P Q) = add (f a) (f b) (mapCoord f P) (mapCoord f Q) := by
  obtain ⟨X1, Y1, Z1⟩ := P
  obtain ⟨X2, Y2, Z2⟩ := Q
  simp [mapCoord, add, map_ofNat]

theorem map_smul (a b : R) (P : Coord R) (k : ℕ) :
    mapCoord f (smul a b P k) = smul (f a) (f b) (mapCoord f P) k := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    by_cases hk : k = 0
    · subst hk; simp [smul_zero, mapCoord]
    · have h := ih (k / 2) (Nat.div_lt_self (Nat.pos_of_ne_zero hk) one_lt_two)
      rw [smul_of_ne_zero a b P hk, smul_of_ne_zero (f a) (f b) _ hk]
      split_ifs <;> simp only [map_add, h]

theorem add_zero_left (a b : R) (Q : Coord R) : add a b (0, 0, 0) Q = (0, 0, 0) := by
  simp [add]

end Formulas

section Field

variable {F : Type*} [Field F]

/-- The curve `y² = x³ + a x + b`. -/
def curve (a b : F) : Affine F := { a₁ := 0, a₂ := 0, a₃ := 0, a₄ := a, a₆ := b }

/-- `v` is a set of projective coordinates of the point `P`. -/
def Rep {a b : F} : (curve a b).Point → Coord F → Prop
  | .zero, v => v.1 = 0 ∧ v.2.1 ≠ 0 ∧ v.2.2 = 0
  | @Affine.Point.some _ _ _ x y _, v => v.2.2 ≠ 0 ∧ v.1 = x * v.2.2 ∧ v.2.1 = y * v.2.2

theorem rep_zero {a b : F} {v : Coord F} :
    Rep (0 : (curve a b).Point) v ↔ v.1 = 0 ∧ v.2.1 ≠ 0 ∧ v.2.2 = 0 := Iff.rfl

theorem equation_iff {a b x y : F} : (curve a b).Equation x y ↔ y ^ 2 = x ^ 3 + a * x + b := by
  simp [Affine.equation_iff, curve]

/-- The complete addition formulas are right whenever they do not collapse to
`(0 : 0 : 0)`. -/
theorem add_rep (h2 : (2 : F) ≠ 0) {a b : F} {P Q : (curve a b).Point} {v w : Coord F}
    (hP : Rep P v) (hQ : Rep Q w) (h : add a b v w ≠ (0, 0, 0)) :
    Rep (P + Q) (add a b v w) := by
  obtain ⟨X1, Y1, Z1⟩ := v
  obtain ⟨X2, Y2, Z2⟩ := w
  rcases P with _ | @⟨x1, y1, n1⟩ <;> rcases Q with _ | @⟨x2, y2, n2⟩
  · obtain ⟨rfl, hY1, rfl⟩ := hP
    obtain ⟨rfl, hY2, rfl⟩ := hQ
    simp only [Affine.Point.zero_def, add_zero, rep_zero]
    simp only at hY1 hY2
    refine ⟨by simp [add], ?_, by simp [add]⟩
    simp [add, hY1, hY2]
  · obtain ⟨rfl, hY1, rfl⟩ := hP
    obtain ⟨hZ2, hX2, hY2⟩ := hQ
    simp only at hX2 hY2
    subst hX2 hY2
    simp only at hY1 hZ2
    have hy : y2 ≠ 0 := by rintro rfl; apply h; simp [add]
    simp only [Affine.Point.zero_def, zero_add]
    refine ⟨?_, ?_, ?_⟩
    · simp [add, hY1, hZ2, hy]
    · simp only [add]; ring
    · simp only [add]; ring
  · obtain ⟨hZ1, hX1, hY1⟩ := hP
    simp only at hX1 hY1
    subst hX1 hY1
    obtain ⟨rfl, hY2, rfl⟩ := hQ
    simp only at hY2 hZ1
    have hy : y1 ≠ 0 := by rintro rfl; apply h; simp [add]
    simp only [Affine.Point.zero_def, add_zero]
    refine ⟨?_, ?_, ?_⟩
    · simp [add, hY2, hZ1, hy]
    · simp only [add]; ring
    · simp only [add]; ring
  · obtain ⟨hZ1, hX1, hY1⟩ := hP
    simp only at hX1 hY1
    subst hX1 hY1
    obtain ⟨hZ2, hX2, hY2⟩ := hQ
    simp only at hX2 hY2
    subst hX2 hY2
    simp only at hZ1 hZ2 h ⊢
    have e1 := equation_iff.1 n1.1
    have e2 := equation_iff.1 n2.1
    by_cases hxy : x1 = x2 ∧ y1 = (curve a b).negY x2 y2
    · obtain ⟨rfl, hy⟩ := hxy
      rw [Affine.Point.add_of_Y_eq rfl hy, rep_zero]
      have hy' : y1 = -y2 := by simpa [Affine.negY, curve] using hy
      subst hy'
      have hX : (add a b (x1 * Z1, -y2 * Z1, Z1) (x1 * Z2, y2 * Z2, Z2)).1 = 0 := by
        simp only [add]; ring
      have hZ : (add a b (x1 * Z1, -y2 * Z1, Z1) (x1 * Z2, y2 * Z2, Z2)).2.2 = 0 := by
        simp only [add]; ring
      exact ⟨hX, fun hY => h (Prod.ext hX (Prod.ext hY hZ)), hZ⟩
    · have hne : x1 = x2 → y1 ≠ (curve a b).negY x2 y2 := fun hx hy => hxy ⟨hx, hy⟩
      rw [Affine.Point.add_of_imp hne]
      -- Both coordinates are proportional to `Z`, so `Z = 0` would be a collapse.
      suffices H : (add a b (x1 * Z1, y1 * Z1, Z1) (x2 * Z2, y2 * Z2, Z2)).1 =
            (curve a b).addX x1 x2 ((curve a b).slope x1 x2 y1 y2) *
              (add a b (x1 * Z1, y1 * Z1, Z1) (x2 * Z2, y2 * Z2, Z2)).2.2 ∧
          (add a b (x1 * Z1, y1 * Z1, Z1) (x2 * Z2, y2 * Z2, Z2)).2.1 =
            (curve a b).addY x1 x2 y1 ((curve a b).slope x1 x2 y1 y2) *
              (add a b (x1 * Z1, y1 * Z1, Z1) (x2 * Z2, y2 * Z2, Z2)).2.2 by
        refine ⟨fun hZ => h ?_, H.1, H.2⟩
        exact Prod.ext (by rw [H.1, hZ, mul_zero]) (Prod.ext (by rw [H.2, hZ, mul_zero]) hZ)
      by_cases hx : x1 = x2
      · subst hx
        have hy := Affine.Y_eq_of_Y_ne n1.1 n2.1 rfl (hne rfl)
        subst hy
        have hy0 : y1 ≠ 0 := by
          rintro rfl
          exact hne rfl (by simp [Affine.negY, curve])
        -- With the slope `l` as a variable, both claims are polynomial identities.
        obtain ⟨l, hl⟩ : ∃ l, l = (curve a b).slope x1 x1 y1 y1 := ⟨_, rfl⟩
        have hs : l * (2 * y1) = 3 * x1 ^ 2 + a := by
          rw [hl, Affine.slope_of_Y_ne rfl (hne rfl)]
          simp only [Affine.negY, curve]
          rw [show y1 - (-y1 - 0 * x1 - 0) = 2 * y1 by ring, div_mul_cancel₀ _ (mul_ne_zero h2 hy0)]
          ring
        have ha : a = 2 * l * y1 - 3 * x1 ^ 2 := by linear_combination -hs
        have hb : b = y1 ^ 2 - x1 ^ 3 - a * x1 := by linear_combination -e1
        rw [← hl]
        simp only [Affine.addX, Affine.addY, Affine.negAddY, Affine.negY, curve, add]
        clear hl hs
        subst hb ha
        constructor <;> ring
      · have hd : x1 - x2 ≠ 0 := sub_ne_zero.2 hx
        obtain ⟨l, hl⟩ : ∃ l, l = (curve a b).slope x1 x2 y1 y2 := ⟨_, rfl⟩
        have hs : y1 = y2 + l * (x1 - x2) := by
          rw [hl, Affine.slope_of_X_ne hx]; field_simp
        have ha : a = l * (y1 + y2) - (x1 ^ 2 + x1 * x2 + x2 ^ 2) := by
          apply mul_right_cancel₀ hd
          linear_combination e2 - e1 + (y1 + y2) * hs
        have hb : b = y2 ^ 2 - x2 ^ 3 - a * x2 := by linear_combination -e2
        rw [← hl]
        simp only [Affine.addX, Affine.addY, Affine.negAddY, Affine.negY, curve, add]
        rw [hb, ha, hs]
        constructor <;> ring

/-- `scalar_mul` computes `k P` whenever it does not end in `(0 : 0 : 0)`. A
collapse part-way would survive to the end, so none happened. -/
theorem smul_rep (h2 : (2 : F) ≠ 0) {a b : F} {P : (curve a b).Point} {v : Coord F}
    (hP : Rep P v) (k : ℕ) (h : smul a b v k ≠ (0, 0, 0)) :
    Rep (k • P) (smul a b v k) := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    by_cases hk : k = 0
    · subst hk
      rw [smul_zero, _root_.zero_smul, rep_zero]
      simp
    · have hlt := Nat.div_lt_self (Nat.pos_of_ne_zero hk) one_lt_two
      rw [smul_of_ne_zero a b v hk] at h ⊢
      have hD : add a b (smul a b v (k / 2)) (smul a b v (k / 2)) ≠ (0, 0, 0) := by
        intro hD
        rw [hD, add_zero_left] at h
        simp at h
      have hS : smul a b v (k / 2) ≠ (0, 0, 0) := by
        intro hS
        rw [hS, add_zero_left] at hD
        exact hD rfl
      have hR := add_rep h2 (ih _ hlt hS) (ih _ hlt hS) hD
      split_ifs at h ⊢ with hodd
      · have hk' : k • P = (k / 2) • P + (k / 2) • P + P := by
          rw [← add_smul, ← succ_nsmul]
          congr 1; omega
        rw [hk']
        exact add_rep h2 hR hP h
      · have hk' : k • P = (k / 2) • P + (k / 2) • P := by
          rw [← add_smul]
          congr 1; omega
        rw [hk']
        exact hR

theorem curve_Δ (a b : F) : (curve a b).Δ = -16 * (4 * a ^ 3 + 27 * b ^ 2) := by
  simp only [WeierstrassCurve.Δ, WeierstrassCurve.b₂, WeierstrassCurve.b₄, WeierstrassCurve.b₆,
    WeierstrassCurve.b₈, curve]
  ring

instance [Finite F] (a b : F) : Finite (curve a b).Point := by
  haveI := Fintype.ofFinite F
  let g : (curve a b).Point → Option (F × F)
    | .zero => none
    | @Affine.Point.some _ _ _ x y _ => some (x, y)
  refine Finite.of_injective g ?_
  rintro (_ | _) (_ | _) h <;> simp_all [g]

end Field

/-- Hasse's upper bound for the number of points on a nonsingular curve
`y² = x³ + a x + b` over `ZMod p`. Mathlib does not have it, so the theorems
below take it as a hypothesis. -/
def HasseUpperBound : Prop :=
  ∀ (p : ℕ) [Fact p.Prime] (a b : ZMod p), 4 * a ^ 3 + 27 * b ^ 2 ≠ 0 →
    (Nat.card (curve a b).Point : ℝ) ≤ (√(p : ℝ) + 1) ^ 2

/-- What `check_step` checks, apart from the primality of `q`. -/
structure Step (N : ℕ) (a x y : ZMod N) (k q : ℕ) : Prop where
  one_lt : 1 < N
  odd : N % 2 = 1
  size : (N.sqrt.sqrt + 2) ^ 2 ≤ q
  disc : IsUnit (4 * a ^ 3 + 27 * (y ^ 2 - x ^ 3 - a * x) ^ 2)
  proper : IsUnit (smul a (y ^ 2 - x ^ 3 - a * x) (x, y, 1) k).2.2
  zero_z : (smul a (y ^ 2 - x ^ 3 - a * x)
    (smul a (y ^ 2 - x ^ 3 - a * x) (x, y, 1) k) q).2.2 = 0
  unit_y : IsUnit (smul a (y ^ 2 - x ^ 3 - a * x)
    (smul a (y ^ 2 - x ^ 3 - a * x) (x, y, 1) k) q).2.1

/-- Modulo every prime factor `p` of `N`, the checks give a curve with a point
of order `q`. -/
theorem Step.exists_order {N : ℕ} {a x y : ZMod N} {k q : ℕ} (h : Step N a x y k q)
    (hq : q.Prime) {p : ℕ} [Fact p.Prime] (hpN : p ∣ N) :
    ∃ a' b' : ZMod p, 4 * a' ^ 3 + 27 * b' ^ 2 ≠ 0 ∧
      ∃ Q : (curve a' b').Point, addOrderOf Q = q := by
  have hp : p.Prime := Fact.out
  have h2 : (2 : ZMod p) ≠ 0 := by
    intro h0
    have hd : p ∣ 2 := (ZMod.natCast_zmod_eq_zero_iff_dvd 2 p).1 (by exact_mod_cast h0)
    have hp2 := (Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).1 hd
    have h2N : 2 ∣ N := hp2 ▸ hpN
    have := h.odd
    omega
  set b := y ^ 2 - x ^ 3 - a * x with hb
  let f : ZMod N →+* ZMod p := ZMod.castHom hpN (ZMod p)
  have hdisc : 4 * f a ^ 3 + 27 * f b ^ 2 ≠ 0 := by
    have hu := (h.disc.map f).ne_zero
    simpa [map_ofNat, hb] using hu
  have hΔ : (curve (f a) (f b)).Δ ≠ 0 := by
    rw [curve_Δ]
    refine mul_ne_zero ?_ hdisc
    have : (-16 : ZMod p) = -(2 ^ 4) := by norm_num
    rw [this]
    exact neg_ne_zero.2 (pow_ne_zero _ h2)
  have heq : (curve (f a) (f b)).Equation (f x) (f y) := by
    rw [equation_iff, hb]
    simp only [map_sub, map_pow, map_mul]
    ring
  let P : (curve (f a) (f b)).Point :=
    .some ((curve (f a) (f b)).nonsingular_of_Δ_ne_zero heq hΔ)
  have hP : Rep P (mapCoord f (x, y, 1)) := by
    refine ⟨?_, ?_, ?_⟩ <;> simp [mapCoord]
  set Qc := smul a b (x, y, 1) k with hQc
  have hz : (mapCoord f Qc).2.2 ≠ 0 := (h.proper.map f).ne_zero
  have hQ : Rep (k • P) (mapCoord f Qc) := by
    rw [hQc, map_smul] at hz ⊢
    exact smul_rep h2 hP k fun h0 => hz (by rw [h0])
  have hR : Rep (q • k • P) (mapCoord f (smul a b Qc q)) := by
    have hy : (mapCoord f (smul a b Qc q)).2.1 ≠ 0 := (h.unit_y.map f).ne_zero
    rw [map_smul] at hy ⊢
    exact smul_rep h2 hQ q fun h0 => hy (by rw [h0])
  have hRz : (mapCoord f (smul a b Qc q)).2.2 = 0 := by
    show f _ = 0
    rw [h.zero_z, map_zero]
  refine ⟨f a, f b, hdisc, k • P, ?_⟩
  haveI : Fact q.Prime := ⟨hq⟩
  refine addOrderOf_eq_prime ?_ ?_
  · rcases hc : q • k • P with _ | hn
    · rfl
    · rw [hc] at hR
      exact absurd hRz hR.1
  · intro h0
    rw [h0, rep_zero] at hQ
    exact hz hQ.2.2

/-- **Goldwasser–Kilian, as checked in C.** Given Hasse's bound, a step that
passes the checks with `q` prime proves `N` prime. -/
theorem Step.prime (hasse : HasseUpperBound) {N : ℕ} {a x y : ZMod N} {k q : ℕ}
    (h : Step N a x y k q) (hq : q.Prime) : N.Prime := by
  by_contra hN
  have hN1 := h.one_lt
  set p := N.minFac with hpdef
  have hp : p.Prime := Nat.minFac_prime hN1.ne'
  haveI : Fact p.Prime := ⟨hp⟩
  have hsq : p ^ 2 ≤ N := Nat.minFac_sq_le_self (by omega) hN
  obtain ⟨a', b', hd, Q, hQ⟩ := h.exists_order hq (N.minFac_dvd : p ∣ N)
  have hcard : q ≤ Nat.card (curve a' b').Point := by
    rw [← hQ]
    exact Nat.le_of_dvd Nat.card_pos (addOrderOf_dvd_natCard Q)
  have hH := hasse p a' b' hd
  -- `√p < ⌊N^(1/4)⌋ + 1`
  have hps : p ≤ N.sqrt := Nat.le_sqrt'.2 hsq
  have hlt : p < (N.sqrt.sqrt + 1) ^ 2 :=
    lt_of_le_of_lt hps (Nat.lt_succ_sqrt' N.sqrt)
  have hrt : √(p : ℝ) < N.sqrt.sqrt + 1 := by
    rw [Real.sqrt_lt' (by positivity)]
    exact_mod_cast hlt
  have h1 : (√(p : ℝ) + 1) ^ 2 < ((N.sqrt.sqrt : ℝ) + 2) ^ 2 := by
    have := Real.sqrt_nonneg (p : ℝ)
    nlinarith
  have h2 : (((N.sqrt.sqrt + 2) ^ 2 : ℕ) : ℝ) ≤ (q : ℝ) := by exact_mod_cast h.size
  have h3 : (q : ℝ) ≤ Nat.card (curve a' b').Point := by exact_mod_cast hcard
  push_cast at h2
  linarith

/-- The conditions can be met: `N = 23`, `y² = x³ + x + 19`, the point `(2, 11)`
of order `q = 19`. So the theorem is not vacuous. The C checker accepts this step
too: it also needs a, x, y, k and q below N, which holds here (`q = 19 < 23`). -/
theorem step_example : Step 23 1 2 11 1 19 := by
  have hb : (11 : ZMod 23) ^ 2 - 2 ^ 3 - 1 * 2 = 19 := by decide
  have p1 : smul (1 : ZMod 23) 19 (2, 11, 1) 1 = (22, 6, 11) := by
    rw [smul_of_ne_zero _ _ _ (by norm_num), show 1 / 2 = 0 from rfl, smul_zero]; decide
  have q1 : smul (1 : ZMod 23) 19 (22, 6, 11) 1 = (17, 13, 20) := by
    rw [smul_of_ne_zero _ _ _ (by norm_num), show 1 / 2 = 0 from rfl, smul_zero]; decide
  have q2 : smul (1 : ZMod 23) 19 (22, 6, 11) 2 = (21, 4, 11) := by
    rw [smul_of_ne_zero _ _ _ (by norm_num), show 2 / 2 = 1 from rfl, q1]; decide
  have q4 : smul (1 : ZMod 23) 19 (22, 6, 11) 4 = (15, 17, 20) := by
    rw [smul_of_ne_zero _ _ _ (by norm_num), show 4 / 2 = 2 from rfl, q2]; decide
  have q9 : smul (1 : ZMod 23) 19 (22, 6, 11) 9 = (2, 15, 19) := by
    rw [smul_of_ne_zero _ _ _ (by norm_num), show 9 / 2 = 4 from rfl, q4]; decide
  have q19 : smul (1 : ZMod 23) 19 (22, 6, 11) 19 = (0, 13, 0) := by
    rw [smul_of_ne_zero _ _ _ (by norm_num), show 19 / 2 = 9 from rfl, q9]; decide
  have hr : (23 : ℕ).sqrt.sqrt = 2 := by norm_num [Nat.sqrt, Nat.sqrt.iter]
  refine ⟨by norm_num, by norm_num, by rw [hr]; norm_num, ?_, ?_, ?_, ?_⟩
  · rw [hb]; decide
  · rw [hb, p1]; decide
  · rw [hb, p1, q19]
  · rw [hb, p1, q19]; decide

end CryptoPipeline.Ecpp
