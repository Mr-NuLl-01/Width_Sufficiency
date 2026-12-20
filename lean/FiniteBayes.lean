import WhiteWitness
import SlicedRefresh

/-! The label task connected to the finite refresh scores:
a stochastic decision is a normalized nonnegative mass function.
No supervised optimization or restriction to linear heads is assumed. -/
open scoped BigOperators
open Finset
namespace JepaBayes
noncomputable section

variable {A B D : Type*} [Fintype A] [Fintype B] [Nonempty A] [Nonempty B] [DecidableEq B]

def posterior (β : ℝ) (b j : B) : ℝ :=
  β*(if j=b then 1 else 0)+(1-β)/(Fintype.card B : ℝ)

def success (β : ℝ) (r : A → B → B → ℝ) : ℝ :=
  𝔼 a, 𝔼 b, ∑ j, r a b j * posterior β b j

def probabilityRule (r : A → B → B → ℝ) : Prop :=
  (∀ a b j, 0 ≤ r a b j) ∧ (∀ a b, (∑ j, r a b j) = 1)

omit [Nonempty B] in
theorem per_state (β : ℝ) (b : B) (q : B → ℝ) (hq : (∑ j, q j)=1) :
    (∑ j, q j * posterior β b j) = β*q b+(1-β)/(Fintype.card B : ℝ) := by
  have hdiag (j : B) :
      q j * (β * (if j=b then 1 else 0)) = if j=b then β*q b else 0 := by
    split <;> simp_all [mul_comm]
  simp only [posterior, mul_add, sum_add_distrib, hdiag, sum_ite_eq', mem_univ, if_true,
    ← sum_mul, hq, one_mul]

theorem readout_background_chance (β : ℝ) (f : A → B → D → ℝ)
    (r : (D → ℝ) → B → ℝ) (hr : ∀ z, (∑ j, r z j)=1)
    (hf : ∀ a b b', f a b = f a b') :
    success β (fun a b j => r (f a b) j) = 1/(Fintype.card B : ℝ) := by
  obtain ⟨b₀⟩ := ‹Nonempty B›
  unfold success
  apply Eq.trans (expect_congr rfl (g := fun _ : A => 1/(Fintype.card B : ℝ)) ?_)
    (Fintype.expect_const _)
  intro a _
  have hstate (b : B) :
      (∑ j, r (f a b) j * posterior β b j) = β*r (f a b₀) b + (1-β)/(Fintype.card B : ℝ) := by
    rw [per_state β b (r (f a b)) (hr (f a b)), hf a b b₀]
  simp only [hstate, expect_add_distrib, ← mul_expect, Fintype.expect_const]
  rw [Fintype.expect_eq_sum_div_card (r (f a b₀)), hr]
  ring

theorem full_input_ceiling (β : ℝ) (hb : 0 ≤ β) (r : A → B → B → ℝ)
    (hr : probabilityRule r) :
    success β r ≤ β+(1-β)/(Fintype.card B : ℝ) := by
  unfold success
  rw [← Fintype.expect_const (ι:=A) (β+(1-β)/(Fintype.card B : ℝ))]
  apply expect_le_expect
  intro a _
  rw [← Fintype.expect_const (ι:=B) (β+(1-β)/(Fintype.card B : ℝ))]
  apply expect_le_expect
  intro b _
  rw [per_state β b (r a b) (hr.2 a b)]
  have h : r a b b ≤ ∑ j, r a b j :=
    single_le_sum (fun j _ => hr.1 a b j) (mem_univ b)
  rw [hr.2 a b] at h
  exact add_le_add_right (by simpa only [mul_one] using mul_le_mul_of_nonneg_left h hb) _

def currentClassRule (A B : Type*) [DecidableEq B] : A → B → B → ℝ :=
  fun _ b j => if j=b then 1 else 0

theorem current_rule_cert (β : ℝ) :
    probabilityRule (currentClassRule A B) ∧
      success β (currentClassRule A B) = β+(1-β)/(Fintype.card B : ℝ) := by
  have hnorm (a : A) (b : B) : (∑ j, currentClassRule A B a b j) = 1 := by
    simp [currentClassRule]
  have hr : probabilityRule (currentClassRule A B) :=
    ⟨fun a b j => by unfold currentClassRule; split <;> norm_num, hnorm⟩
  refine ⟨hr, ?_⟩
  have hs (a : A) (b : B) :
      (∑ j, currentClassRule A B a b j * posterior β b j) =
        β+(1-β)/(Fintype.card B : ℝ) := by
    rw [per_state β b _ (hnorm a b)]
    simp [currentClassRule]
  simp only [success, hs, Fintype.expect_const]

theorem full_input_99 :
    (∃ r : Fin 10000 → Fin 100 → Fin 100 → ℝ,
      probabilityRule r ∧ success (98/99) r = 99/100) ∧
    (∀ r : Fin 10000 → Fin 100 → Fin 100 → ℝ,
      probabilityRule r → success (98/99) r ≤ 99/100) := by
  have hx : (98:ℝ)/99+(1-98/99)/(Fintype.card (Fin 100) : ℝ) = 99/100 := by norm_num
  refine ⟨⟨currentClassRule (Fin 10000) (Fin 100), ?_⟩, ?_⟩
  · rw [← hx]
    exact current_rule_cert (98/99)
  · intro r hr
    rw [← hx]
    exact full_input_ceiling (98/99) (by norm_num) r hr

theorem white_minimum_1 (d : ℕ) (hd : d ≤ 9999)
    (f : Fin 10000 → Fin 100 → Fin d → ℝ) (p : (Fin d → ℝ) → Fin d → ℝ)
    (hmin : JepaDimension.minimumPair (199/200) (98/99) f p)
    (r : (Fin d → ℝ) → Fin 100 → ℝ) (hr : ∀ z, (∑ j, r z j)=1) :
    success (98/99) (fun a b j => r (f a b) j) = 1/100 := by
  have hg := (JepaDimension.fixed_world_vector_every_global_minimum d hd).2 f p hmin
  simpa only [Fintype.card_fin, Nat.cast_ofNat] using readout_background_chance (98/99) f r hr hg

theorem tight_frame_minimum_1 {P : Type*} [Fintype P] [Nonempty P]
    (d : ℕ) (dirs : P → Fin d → ℝ) (τ : ℝ)
    (f : Fin 10000 → Fin 100 → Fin d → ℝ)
    (hτ : 0 < τ) (hG : ∀ i j, (𝔼 k, dirs k i * dirs k j) = if i = j then τ else 0)
    (hm : ∀ h : Fin 10000 → Fin 100 → Fin d → ℝ,
      JepaSliced.slicedScore dirs f ≤ JepaSliced.slicedScore dirs h)
    (r : (Fin d → ℝ) → Fin 100 → ℝ) (hr : ∀ z, (∑ j, r z j)=1) :
    success (98/99) (fun a b j => r (f a b) j) = 1/100 := by
  have hM : Fintype.card (Fin 10000) = 10000 := by simp
  have hg := JepaSliced.every_tight_frame_minimum_background dirs τ f hτ hG hM hm
  simpa only [Fintype.card_fin, Nat.cast_ofNat] using readout_background_chance (98/99) f r hr hg

#print axioms readout_background_chance
#print axioms full_input_99
#print axioms white_minimum_1
#print axioms tight_frame_minimum_1
end
end JepaBayes

