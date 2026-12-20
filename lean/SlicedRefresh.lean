import BlindLink33

/-!
# Pointwise finite sliced SIGReg on the product refresh world

Each score uses Chen's two-view alignment and expected per-view empirical
characteristic-function statistic (batch size 128). For finite nonempty
collections of directions we average the scalar objectives with uniform
weights, using the same deterministic row table to evaluate every direction.
This module checks the strict simultaneous descent and every-minimum
background conclusion; attainment/nonconstancy for sphere slicing and
architecture-specific batch normalization are separate questions.
-/
open scoped BigOperators
open Finset
namespace JepaSliced
noncomputable section
variable {A B D P : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype P]
variable [Nonempty A] [Nonempty B] [Nonempty P] [DecidableEq A]
open BlindRow33 (within within_nonneg within_zero choose center background tableReg regularizer)
open BlindLink33 (w g t)

def dot (u x : D → ℝ) : ℝ := ∑ i, u i * x i
def projected (u : D → ℝ) (f : A → B → D → ℝ) : A → B → ℝ :=
  fun a b => dot u (f a b)

def freezeRows {V : Type*} (f : A → B → V) (J : A → B) : A → B → V :=
  fun a _ => f a (J a)

def scalarScore (f : A → B → ℝ) : ℝ := BlindRow33.loss w g t f

/-- Expected score improvement from one uniform row-selection table.
Importantly this is an expectation, not a direction-specific existential. -/
theorem scalar_before_expect (f : A → B → ℝ) (hM : Fintype.card A = 10000) :
    within f / 4000 ≤ scalarScore f - (𝔼 J : A → B, scalarScore (freezeRows f J)) := by
  classical
  have hw : ∀ j, 0 ≤ w j := fun j => BlindAttain33.weight_nonneg j
  have hC := BlindRow33.center_bound (199/200) (98/99) f (by norm_num) (by norm_num)
  have hR := BlindRow33.reg_bound 128 w g t f (by norm_num) hw
  rw [hM, Nat.cast_ofNat] at hC hR
  have hcoef : (1 : ℝ)/4000 ≤ (19/40)*(199/200-98/99+(1-199/200)/10000) -
      (128-1)/(20*10000)*(∑ j, w j * t j ^ 2) := by
    linarith only [BlindLink33.weighted_grid]
  have hprod := mul_le_mul_of_nonneg_right hcoef (within_nonneg f)
  have hFreeze (J : A → B) :
      scalarScore (freezeRows f J) =
        (19/20)*background (199/200) (choose f J) + (1/20)*regularizer 128 w g t (choose f J) :=
    BlindRow33.loss_background w g t (choose f J)
  simp only [hFreeze, expect_add_distrib, ← mul_expect]
  unfold scalarScore BlindRow33.loss
  nlinarith only [hC, hR, hprod]

def slicedScore (dirs : P → D → ℝ) (f : A → B → D → ℝ) : ℝ :=
  𝔼 k, scalarScore (projected (dirs k) f)

def projectedSpread (dirs : P → D → ℝ) (f : A → B → D → ℝ) : ℝ :=
  𝔼 k, within (projected (dirs k) f)

omit [Nonempty P] in
theorem single_table_expected_gain (dirs : P → D → ℝ) (f : A → B → D → ℝ)
    (hM : Fintype.card A = 10000) :
    projectedSpread dirs f / 4000 ≤
      slicedScore dirs f - (𝔼 J : A → B, slicedScore dirs (freezeRows f J)) := by
  have h : (𝔼 k, within (projected (dirs k) f) / 4000) ≤
      (𝔼 k, (scalarScore (projected (dirs k) f) -
        (𝔼 J : A → B, scalarScore (projected (dirs k) (freezeRows f J))))) :=
    expect_le_expect fun k _ => scalar_before_expect _ hM
  rw [← expect_div, expect_sub_distrib,
    expect_comm (univ : Finset P) (univ : Finset (A → B))] at h
  exact h

def separates (dirs : P → D → ℝ) : Prop :=
  ∀ x y, (∀ k, dot (dirs k) x = dot (dirs k) y) → x = y

theorem every_sliced_minimum_background (dirs : P → D → ℝ) (f : A → B → D → ℝ)
    (hM : Fintype.card A = 10000) (hd : separates dirs)
    (hm : ∀ h : A → B → D → ℝ, slicedScore dirs f ≤ slicedScore dirs h) :
    ∀ a b b', f a b = f a b' := by
  classical
  have hmin : slicedScore dirs f ≤ 𝔼 J : A → B, slicedScore dirs (freezeRows f J) := by
    rw [← Fintype.expect_const (ι := A → B) (slicedScore dirs f)]
    exact expect_le_expect fun J _ => hm (freezeRows f J)
  have hn : 0 ≤ projectedSpread dirs f :=
    expect_nonneg (fun _ _ => within_nonneg _)
  have hpos := single_table_expected_gain dirs f hM
  have hz : projectedSpread dirs f = 0 := by linarith only [hmin, hn, hpos]
  intro a b b'
  apply hd
  intro k
  have hk := (expect_eq_zero_iff_of_nonneg (s := (univ : Finset P)) univ_nonempty
    (fun k _ => within_nonneg (projected (dirs k) f))).mp hz k (mem_univ _)
  exact within_zero _ hk a b b'

omit [Nonempty P] in
/-- The second-moment identity for a tight frame. -/
theorem tight_frame_square [DecidableEq D] (dirs : P → D → ℝ) (τ : ℝ)
    (hG : ∀ i j, (𝔼 k, dirs k i * dirs k j) = if i = j then τ else 0)
    (x : D → ℝ) :
    (𝔼 k, dot (dirs k) x ^ 2) = τ * ∑ i, x i ^ 2 := by
  have hExpand (k : P) :
      dot (dirs k) x ^ 2 = ∑ i, ∑ j, (x i * x j) * (dirs k i * dirs k j) := by
    simp only [dot, pow_two, sum_mul, mul_sum]
    apply sum_congr rfl
    intro i _
    apply sum_congr rfl
    intro j _
    ring
  simp only [hExpand, expect_sum_comm, ← mul_expect, hG, mul_ite, mul_zero]
  rw [mul_sum]
  apply sum_congr rfl
  intro i _
  rw [sum_eq_single i]
  · simp [pow_two, mul_comm]
  · intro j _ hji
    simp [Ne.symm hji]
  · simp

omit [Nonempty P] in
theorem tight_frame_separates [DecidableEq D] (dirs : P → D → ℝ) (τ : ℝ)
    (hτ : 0 < τ) (hG : ∀ i j, (𝔼 k, dirs k i * dirs k j) = if i = j then τ else 0) :
    separates dirs := by
  intro x y he
  have hd (k : P) : dot (dirs k) (fun i => x i - y i) = 0 := by
    simpa only [dot, mul_sub, sum_sub_distrib, sub_eq_zero] using he k
  have hsq := tight_frame_square dirs τ hG (fun i => x i-y i)
  simp only [hd, zero_pow (by decide : (2 : ℕ) ≠ 0), expect_const_zero] at hsq
  have hz : (∑ i, (x i-y i)^2) = 0 := (mul_eq_zero.mp hsq.symm).resolve_left hτ.ne'
  funext i
  have hi := (sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (x j-y j))).mp hz i (mem_univ _)
  exact sub_eq_zero.mp (sq_eq_zero_iff.mp hi)

theorem every_tight_frame_minimum_background [DecidableEq D]
    (dirs : P → D → ℝ) (τ : ℝ) (f : A → B → D → ℝ)
    (hτ : 0 < τ) (hG : ∀ i j, (𝔼 k, dirs k i * dirs k j) = if i = j then τ else 0)
    (hM : Fintype.card A = 10000)
    (hm : ∀ h : A → B → D → ℝ, slicedScore dirs f ≤ slicedScore dirs h) :
    ∀ a b b', f a b = f a b' :=
  every_sliced_minimum_background dirs f hM (tight_frame_separates dirs τ hτ hG) hm

#print axioms scalar_before_expect
#print axioms single_table_expected_gain
#print axioms every_sliced_minimum_background
#print axioms tight_frame_square
#print axioms every_tight_frame_minimum_background
end
end JepaSliced

