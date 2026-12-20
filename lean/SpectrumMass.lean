import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Algebraic equality cases of the three-level Ky Fan allocation.
The input masses below must be obtained from an orthonormal family and
its actual spectral projectors; this module does not construct those
projectors or assume anything about the training dynamics. -/
namespace JepaSpectrum

noncomputable def energy (a b c u v w : ℝ) := a*u + b*v + c*w

theorem first_block {a b c u v w d : ℝ}
    (hab : b < a) (hbc : c < b) (hv : 0 ≤ v) (hw : 0 ≤ w)
    (h : u+v+w=d) :
    energy a b c u v w ≤ a*d ∧
      (energy a b c u v w = a*d ↔ v=0 ∧ w=0) := by
  have hg1 := sub_pos.mpr hab
  have hg2 := sub_pos.mpr (hbc.trans hab)
  have hd : a*d-energy a b c u v w = (a-b)*v+(a-c)*w := by
    rw [← h]
    unfold energy
    ring
  have h1 := mul_nonneg hg1.le hv
  have h2 := mul_nonneg hg2.le hw
  constructor
  · linarith only [hd, h1, h2]
  constructor
  · intro he
    have e1 : (a-b)*v=0 := by linarith only [hd, h1, h2, he]
    have e2 : (a-c)*w=0 := by linarith only [hd, h1, h2, he]
    exact ⟨(mul_eq_zero.mp e1).resolve_left hg1.ne',
      (mul_eq_zero.mp e2).resolve_left hg2.ne'⟩
  · rintro ⟨hv0, hw0⟩
    rw [hv0, hw0, mul_zero, mul_zero, add_zero] at hd
    simpa only [hv0, hw0] using (sub_eq_zero.mp hd).symm

theorem second_block {a b c u v w d m : ℝ}
    (hab : b < a) (hbc : c < b) (hu : u ≤ m) (hw : 0 ≤ w)
    (h : u+v+w=d) :
    energy a b c u v w ≤ a*m+b*(d-m) ∧
      (energy a b c u v w = a*m+b*(d-m) ↔ u=m ∧ w=0) := by
  have hg1 := sub_pos.mpr hab
  have hg2 := sub_pos.mpr hbc
  have hd : a*m+b*(d-m)-energy a b c u v w = (a-b)*(m-u)+(b-c)*w := by
    rw [← h]
    unfold energy
    ring
  have h1 := mul_nonneg hg1.le (sub_nonneg.mpr hu)
  have h2 := mul_nonneg hg2.le hw
  constructor
  · linarith only [hd, h1, h2]
  constructor
  · intro he
    have e1 : (a-b)*(m-u)=0 := by linarith only [hd, h1, h2, he]
    have e2 : (b-c)*w=0 := by linarith only [hd, h1, h2, he]
    exact ⟨(sub_eq_zero.mp ((mul_eq_zero.mp e1).resolve_left hg1.ne')).symm,
      (mul_eq_zero.mp e2).resolve_left hg2.ne'⟩
  · rintro ⟨hu0, hw0⟩
    rw [hu0, hw0, sub_self, mul_zero, mul_zero, add_zero] at hd
    simpa only [hu0, hw0] using (sub_eq_zero.mp hd).symm

theorem third_block {a b c u v w d m n : ℝ}
    (hab : b < a) (hbc : c < b) (hu : u ≤ m) (hv : v ≤ n)
    (h : u+v+w=d) :
    energy a b c u v w ≤ a*m+b*n+c*(d-m-n) ∧
      (energy a b c u v w = a*m+b*n+c*(d-m-n) ↔ u=m ∧ v=n) := by
  have hg1 := sub_pos.mpr (hbc.trans hab)
  have hg2 := sub_pos.mpr hbc
  have hd : a*m+b*n+c*(d-m-n)-energy a b c u v w = (a-c)*(m-u)+(b-c)*(n-v) := by
    rw [← h]
    unfold energy
    ring
  have h1 := mul_nonneg hg1.le (sub_nonneg.mpr hu)
  have h2 := mul_nonneg hg2.le (sub_nonneg.mpr hv)
  constructor
  · linarith only [hd, h1, h2]
  constructor
  · intro he
    have e1 : (a-c)*(m-u)=0 := by linarith only [hd, h1, h2, he]
    have e2 : (b-c)*(n-v)=0 := by linarith only [hd, h1, h2, he]
    exact ⟨(sub_eq_zero.mp ((mul_eq_zero.mp e1).resolve_left hg1.ne')).symm,
      (sub_eq_zero.mp ((mul_eq_zero.mp e2).resolve_left hg2.ne')).symm⟩
  · rintro ⟨hu0, hv0⟩
    rw [hu0, hv0, sub_self, sub_self, mul_zero, mul_zero, add_zero] at hd
    simpa only [hu0, hv0] using (sub_eq_zero.mp hd).symm

#print axioms first_block
#print axioms second_block
#print axioms third_block
end JepaSpectrum

