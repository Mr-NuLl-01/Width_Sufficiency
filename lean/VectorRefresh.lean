import BlindMSE33

/-!
# Whitened vector joint-embedding prediction on a product refresh channel

This module works on the same uniform finite refresh law as Chen's scalar
paper, not on a trajectory or a minibatch-coupled encoder. The training head is
allowed to read the entire vector. It reuses the paper's scalar full-state
conditional-energy bound, not its scalar-head optimum. All losses below are
sums over output coordinates; the mean loss is obtained by dividing by the
positive number of coordinates.
-/

open scoped BigOperators
open Finset
namespace JepaDimension
noncomputable section
variable {A B D : Type*} [Fintype A] [Fintype B] [Fintype D]
variable [Nonempty A] [Nonempty B] [DecidableEq A] [DecidableEq B]
variable [DecidableEq D]

open BlindRow33 (within within_nonneg within_zero tableVar product_mean)
open BlindWhite33 (White predict predict_square)
open BlindAttain33 (joint)

def fullWhite (f : A → B → D → ℝ) : Prop :=
  (∀ i, (𝔼 a, 𝔼 b, f a b i) = 0) ∧
  (∀ i j, (𝔼 a, 𝔼 b, f a b i * f a b j) = if i = j then 1 else 0)

omit [Fintype D] [Nonempty A] [Nonempty B] [DecidableEq A] [DecidableEq B] in
theorem coordinate_white (f : A → B → D → ℝ) (hf : fullWhite f) (i : D) :
    White (fun a b => f a b i) := by
  refine ⟨hf.1 i, ?_⟩
  unfold tableVar
  rw [hf.1 i]
  simpa only [pow_two, mul_zero, sub_zero, if_pos rfl] using hf.2 i i

def fullStateComponentLoss (α β : ℝ) (f q : A → B → ℝ) : ℝ :=
  𝔼 s : A × B, 𝔼 t : A × B, joint α β s t * (q s.1 s.2 - f t.1 t.2)^2

/-- Expands actual paired loss for an arbitrary prediction made from the state. -/
theorem fullStateComponentLoss_expand (α β : ℝ) (f q : A → B → ℝ)
    (hf : White f) :
    fullStateComponentLoss α β f q =
      1 + (𝔼 a, 𝔼 b, (q a b)^2) - 2*(𝔼 a, 𝔼 b, q a b * predict α β f a b) := by
  have expand (k x y : ℝ) : k * (x-y)^2 = k*x^2 - 2*(k*(x*y)) + k*y^2 := by
    ring
  have cross :
      (𝔼 s : A × B, 𝔼 t : A × B, joint α β s t * (q s.1 s.2 * f t.1 t.2)) =
        𝔼 a, 𝔼 b, q a b * predict α β f a b := by
    rw [← product_mean (fun a b => q a b * predict α β f a b)]
    apply expect_congr rfl
    intro s _
    rw [← BlindMSE33.conditional α β f s, mul_expect]
    exact expect_congr rfl (fun _ _ => mul_left_comm _ _ _)
  simp only [fullStateComponentLoss, expand, expect_add_distrib, expect_sub_distrib,
    ← expect_mul, ← mul_expect, BlindMSE33.row_mass, one_mul]
  rw [cross, BlindMSE33.future_square α β f hf, product_mean (fun a b => (q a b)^2)]
  ring

/-- Full-input oracle bound: q need not factor through f. -/
theorem fullStateComponent_bound (α β : ℝ) (f q : A → B → ℝ)
    (ha : 0 ≤ α) (ha1 : α ≤ 1) (hf : White f) :
    1-α^2+(α^2-β^2)*within f ≤ fullStateComponentLoss α β f q := by
  have herr : 0 ≤ 𝔼 a, 𝔼 b, (q a b - predict α β f a b)^2 :=
    expect_nonneg (fun _ _ => expect_nonneg (fun _ _ => sq_nonneg _))
  simp only [sub_sq, expect_sub_distrib, expect_add_distrib, mul_assoc, ← mul_expect] at herr
  rw [fullStateComponentLoss_expand α β f q hf]
  linarith only [herr, predict_square α β f ha ha1 hf]

def vectorMSE (α β : ℝ) (f : A → B → D → ℝ) (p : (D → ℝ) → D → ℝ) : ℝ :=
  𝔼 s : A × B, 𝔼 t : A × B,
    joint α β s t * ∑ i, (p (f s.1 s.2) i - f t.1 t.2 i)^2

def withinTotal (f : A → B → D → ℝ) : ℝ :=
  ∑ i, within (fun a b => f a b i)

omit [Nonempty A] [Nonempty B] [DecidableEq D] in
theorem vectorMSE_components (α β : ℝ) (f : A → B → D → ℝ)
    (p : (D → ℝ) → D → ℝ) :
    vectorMSE α β f p = ∑ i, fullStateComponentLoss α β
      (fun a b => f a b i) (fun a b => p (f a b) i) := by
  simp only [vectorMSE, fullStateComponentLoss, mul_sum, expect_sum_comm]

theorem vectorMSE_bound (α β : ℝ) (f : A → B → D → ℝ)
    (p : (D → ℝ) → D → ℝ) (ha : 0 ≤ α) (ha1 : α ≤ 1) (hf : fullWhite f) :
    (Fintype.card D : ℝ)*(1-α^2)+(α^2-β^2)*withinTotal f ≤ vectorMSE α β f p := by
  rw [vectorMSE_components]
  have h := Finset.sum_le_sum (s := (Finset.univ : Finset D)) fun i _ =>
    fullStateComponent_bound α β (fun a b => f a b i) (fun a b => p (f a b) i)
      ha ha1 (coordinate_white f hf i)
  simpa only [sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, ← mul_sum, withinTotal] using h

def backgroundTable (x : A → D → ℝ) : A → B → D → ℝ := fun a _ => x a

def backgroundHead (α : ℝ) : (D → ℝ) → D → ℝ := fun z i => α*z i

theorem vectorMSE_background (α β : ℝ) (x : A → D → ℝ)
    (hx : fullWhite (backgroundTable (B := B) x)) :
    vectorMSE α β (backgroundTable (B := B) x) (backgroundHead α) =
      (Fintype.card D : ℝ)*(1-α^2) := by
  calc
    _ = ∑ i : D, (1-α^2) := by
      rw [vectorMSE_components]
      apply sum_congr rfl
      intro i _
      have hx' : White (A := A) (B := B) (fun a _ => x a i) :=
        coordinate_white (backgroundTable (B := B) x) hx i
      have he :
          fullStateComponentLoss α β (fun a (_ : B) => x a i) (fun a (_ : B) => α*x a i) =
          BlindMSE33.mse α β (fun a (_ : B) => x a i) (fun z => α*z) := by
        simp only [fullStateComponentLoss, BlindMSE33.mse, BlindLink33.avg_expect]
      change fullStateComponentLoss α β (fun a (_ : B) => x a i) (fun a (_ : B) => α*x a i) = 1-α^2
      rw [he, BlindMSE33.mse_eq_loss _ _ _ _ hx']
      exact BlindWhite33.background_attains α β _ hx'
    _ = _ := by simp only [sum_const, card_univ, nsmul_eq_mul]

def minimumPair (α β : ℝ) (f : A → B → D → ℝ) (p : (D → ℝ) → D → ℝ) : Prop :=
  fullWhite f ∧ ∀ g : A → B → D → ℝ, fullWhite g → ∀ q : (D → ℝ) → D → ℝ,
    vectorMSE α β f p ≤ vectorMSE α β g q

theorem gamma_white {α β : ℝ} (hb : 0 ≤ β) (hba : β < α) :
    0 < α^2-β^2 := by
  have h := mul_pos (sub_pos.mpr hba) (add_pos_of_pos_of_nonneg (hb.trans_lt hba) hb)
  nlinarith only [h]

/-- Attainment once a fully white background comparator is feasible.
The dimension-counting step constructing that comparator is separate. -/
theorem minimum_attains_of_background (α β : ℝ) (x : A → D → ℝ)
    (hb : 0 ≤ β) (hba : β < α) (ha1 : α ≤ 1)
    (hx : fullWhite (backgroundTable (B := B) x)) :
    minimumPair α β (backgroundTable (B := B) x) (backgroundHead α) := by
  refine ⟨hx, ?_⟩
  intro f hf p
  rw [vectorMSE_background α β x hx]
  have h0 : 0 ≤ withinTotal f :=
    sum_nonneg fun _ _ => within_nonneg _
  exact (le_add_of_nonneg_right (mul_nonneg (gamma_white hb hba).le h0)).trans
    (vectorMSE_bound α β f p (hb.trans hba.le) ha1 hf)

/-- Applies at trained-pair level; in a finite state space an optimal head
exists for every code (conditional averages on its finite fibers). -/
theorem every_vector_minimum_background (α β : ℝ) (f : A → B → D → ℝ)
    (p : (D → ℝ) → D → ℝ) (x : A → D → ℝ)
    (hb : 0 ≤ β) (hba : β < α) (ha1 : α ≤ 1)
    (hx : fullWhite (backgroundTable (B := B) x)) (hmin : minimumPair α β f p) :
    ∀ a b b', f a b = f a b' := by
  have hu := hmin.2 _ hx (backgroundHead α)
  rw [vectorMSE_background α β x hx] at hu
  have hl := vectorMSE_bound α β f p (hb.trans hba.le) ha1 hmin.1
  have hg := gamma_white hb hba
  have h0 : withinTotal f = 0 := by
    apply le_antisymm _ (sum_nonneg fun _ _ => within_nonneg _)
    by_contra! ht
    change 0 < withinTotal f at ht
    linarith only [hu, hl, mul_pos hg ht]
  intro a b b'
  funext i
  have hw : within (fun a b => f a b i) = 0 :=
    (sum_eq_zero_iff_of_nonneg (fun _ _ => within_nonneg _)).mp h0 i (mem_univ _)
  exact within_zero _ hw a b b'

#print axioms fullStateComponentLoss_expand
#print axioms vectorMSE_bound
#print axioms minimum_attains_of_background
#print axioms every_vector_minimum_background
end
end JepaDimension

