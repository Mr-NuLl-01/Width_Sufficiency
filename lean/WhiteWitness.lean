import VectorRefresh
import Mathlib.Analysis.InnerProductSpace.PiL2

/-! # A white background comparator exists exactly up to the centered row dimension.

This file explicitly discharges the feasibility hypothesis in VectorRefresh
for each d ≤ |A|-1. It also checks the necessity of d ≤ |A|-1 for a
fully white row-only code, independently of any optimum statement.
-/
open scoped BigOperators InnerProductSpace
open Finset
namespace JepaDimension
noncomputable section

variable {A B : Type*} [Fintype A] [Fintype B] [Nonempty A] [Nonempty B]

def sumCoordinates (A : Type*) [Fintype A] : EuclideanSpace ℝ A →ₗ[ℝ] ℝ :=
  ∑ a : A, EuclideanSpace.projₗ a

omit [Nonempty A] in
theorem sumCoordinates_apply (x : EuclideanSpace ℝ A) :
    sumCoordinates A x = ∑ a, x a := by
  simp only [sumCoordinates, LinearMap.sum_apply]
  rfl

theorem sumCoordinates_surjective : Function.Surjective (sumCoordinates A) := by
  intro y
  refine ⟨WithLp.toLp 2 (fun _ : A => y / (Fintype.card A : ℝ)), ?_⟩
  rw [sumCoordinates_apply]
  change (∑ _ : A, y / (Fintype.card A : ℝ)) = y
  simp only [sum_const, card_univ, nsmul_eq_mul]
  field_simp [Nat.cast_ne_zero.mpr (Fintype.card_ne_zero : Fintype.card A ≠ 0)]

abbrev Centered (A : Type*) [Fintype A] := LinearMap.ker (sumCoordinates A)

theorem finrank_centered : Module.finrank ℝ (Centered A) = Fintype.card A - 1 := by
  have h := LinearMap.finrank_range_add_finrank_ker (sumCoordinates A)
  rw [LinearMap.range_eq_top.mpr sumCoordinates_surjective, finrank_top,
    Module.finrank_self, finrank_euclideanSpace] at h
  change 1 + Module.finrank ℝ (Centered A) = Fintype.card A at h
  omega

omit [Nonempty A] in
theorem inner_eq_sum_mul_real (x y : EuclideanSpace ℝ A) :
    inner ℝ x y = ∑ a, x a * y a := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  apply sum_congr rfl
  intro a _
  change y a * star (x a) = x a * y a
  simp only [star_trivial, mul_comm]

theorem exists_fullWhite_background (d : ℕ) (hd : d ≤ Fintype.card A - 1) :
    ∃ x : A → Fin d → ℝ, fullWhite (backgroundTable (B := B) x) := by
  let iMap : Fin d ↪ Fin (Module.finrank ℝ (Centered A)) :=
    Fin.castLEEmb (by rwa [finrank_centered])
  let b := stdOrthonormalBasis ℝ (Centered A)
  let z (i : Fin d) : EuclideanSpace ℝ A := (b (iMap i)).val
  let m : ℝ := Fintype.card A
  let x (a : A) (i : Fin d) : ℝ := Real.sqrt m * z i a
  have hm : 0 < m := Nat.cast_pos.mpr (Fintype.card_pos : 0 < Fintype.card A)
  have hMean (i : Fin d) : (∑ a, z i a) = 0 := by
    rw [← sumCoordinates_apply]
    exact LinearMap.mem_ker.mp (b (iMap i)).property
  have hCov (i j : Fin d) :
      (∑ a, z i a * z j a) = if i = j then 1 else 0 := by
    rw [← inner_eq_sum_mul_real]
    change inner ℝ (b (iMap i)) (b (iMap j)) = _
    rw [b.inner_eq_ite]
    simp only [iMap.injective.eq_iff]
  refine ⟨x, ⟨?_, ?_⟩⟩
  · intro i
    simp only [backgroundTable, Fintype.expect_const, x]
    rw [Fintype.expect_eq_sum_div_card, ← mul_sum, hMean, mul_zero, zero_div]
  · intro i j
    change (𝔼 a, 𝔼 _ : B, (Real.sqrt m * z i a) * (Real.sqrt m * z j a)) = _
    have hr (a : A) :
        (Real.sqrt m * z i a) * (Real.sqrt m * z j a) = m * (z i a * z j a) := by
      calc
        _ = (Real.sqrt m)^2 * (z i a * z j a) := by ring
        _ = _ := by rw [Real.sq_sqrt hm.le]
    simp only [Fintype.expect_const, hr]
    rw [Fintype.expect_eq_sum_div_card, ← mul_sum, hCov]
    change m * (if i = j then (1 : ℝ) else 0) / m = _
    field_simp [hm.ne']

/-- Dimension bound for an arbitrary white row-only code. -/
theorem fullWhite_background_dim (d : ℕ) (x : A → Fin d → ℝ)
    (hx : fullWhite (backgroundTable (B := B) x)) :
    d ≤ Fintype.card A - 1 := by
  let m : ℝ := Fintype.card A
  have hm : 0 < m := Nat.cast_pos.mpr (Fintype.card_pos : 0 < Fintype.card A)
  have hMean (i : Fin d) : (∑ a, x a i) = 0 := by
    have h := hx.1 i
    simp only [backgroundTable, Fintype.expect_const] at h
    rw [Fintype.expect_eq_sum_div_card] at h
    exact (div_eq_zero_iff.mp h).resolve_right hm.ne'
  have hCov (i j : Fin d) :
      (∑ a, x a i * x a j) = m * (if i = j then 1 else 0) := by
    have h := hx.2 i j
    simp only [backgroundTable, Fintype.expect_const] at h
    rw [Fintype.expect_eq_sum_div_card] at h
    have he := (div_eq_iff hm.ne').mp h
    simpa only [mul_comm] using he
  let v (i : Fin d) : EuclideanSpace ℝ A :=
    WithLp.toLp 2 (fun a => (Real.sqrt m)⁻¹ * x a i)
  have hv (i : Fin d) : v i ∈ Centered A := by
    rw [LinearMap.mem_ker, sumCoordinates_apply]
    change (∑ a, (Real.sqrt m)⁻¹ * x a i) = 0
    rw [← mul_sum, hMean, mul_zero]
  let u (i : Fin d) : Centered A := ⟨v i, hv i⟩
  have hOrtho : Orthonormal ℝ u := by
    rw [orthonormal_iff_ite]
    intro i j
    change inner ℝ (v i) (v j) = _
    rw [inner_eq_sum_mul_real]
    change (∑ a, ((Real.sqrt m)⁻¹ * x a i) * ((Real.sqrt m)⁻¹ * x a j)) = _
    have hprod (a : A) :
        ((Real.sqrt m)⁻¹ * x a i) * ((Real.sqrt m)⁻¹ * x a j) =
          ((Real.sqrt m)⁻¹)^2 * (x a i * x a j) := by ring
    simp only [hprod, ← mul_sum, hCov, inv_pow, Real.sq_sqrt hm.le]
    field_simp [hm.ne']
  have h := hOrtho.linearIndependent.fintype_card_le_finrank
  simpa only [Fintype.card_fin, finrank_centered] using h

theorem fixed_world_vector_every_global_minimum (d : ℕ) (hd : d ≤ 9999) :
    (∃ (f : Fin 10000 → Fin 100 → Fin d → ℝ) (p : (Fin d → ℝ) → Fin d → ℝ),
        minimumPair (199/200) (98/99) f p) ∧
    (∀ (f : Fin 10000 → Fin 100 → Fin d → ℝ) (p : (Fin d → ℝ) → Fin d → ℝ),
        minimumPair (199/200) (98/99) f p → ∀ a b b', f a b = f a b') := by
  obtain ⟨x, hx⟩ := exists_fullWhite_background (A := Fin 10000) (B := Fin 100) d (by simpa using hd)
  have hb : (0 : ℝ) ≤ 98/99 := by norm_num
  have hba : (98 : ℝ)/99 < 199/200 := by norm_num
  have ha : (199 : ℝ)/200 ≤ 1 := by norm_num
  exact ⟨⟨_, _, minimum_attains_of_background _ _ x hb hba ha hx⟩,
    fun f p hf => every_vector_minimum_background _ _ f p x hb hba ha hx hf⟩

#print axioms exists_fullWhite_background
#print axioms fullWhite_background_dim
#print axioms fixed_world_vector_every_global_minimum
end
end JepaDimension

