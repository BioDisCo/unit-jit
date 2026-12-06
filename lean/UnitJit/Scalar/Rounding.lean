import UnitJit.Scalar.Normalization
import Std

/-! Absolute forward-error bounds for finite values, expressed as rationals.
The two addition paths are compared with the same exact canonical sum. -/

namespace UnitJit.Scalar.Rounding

/-- The approximation lies in the closed interval of the given radius around the exact value. -/
def Within (approximation exact radius : Rat) : Prop :=
  exact - radius ≤ approximation ∧ approximation ≤ exact + radius

/-- Rounding to a nearest endpoint of a bracketing interval incurs at most half its width.
At a midpoint either endpoint is admissible. Use adjacent representable values for a local
floating-point bound; their spacing may differ at each operation. -/
theorem nearest_error {lo hi x z : Rat} (hlo : lo ≤ x) (hhi : x ≤ hi)
    (nearest : (z = lo ∧ x - lo ≤ hi - x) ∨ (z = hi ∧ hi - x ≤ x - lo)) :
    Within z x ((hi - lo) / 2) := by
  rcases nearest with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> unfold Within <;> grind

namespace Within

theorem exact (x : Rat) : Within x x 0 := by
  unfold Within
  grind

theorem add {x a ex y b ey : Rat} (hx : Within x a ex) (hy : Within y b ey) :
    Within (x + y) (a + b) (ex + ey) := by
  unfold Within at *
  grind

theorem scale {x a e s : Rat} (hx : Within x a e) (hs : 0 ≤ s) :
    Within (s * x) (s * a) (s * e) := by
  obtain ⟨lo, hi⟩ := hx
  exact ⟨by simpa only [Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_neg] using Rat.mul_le_mul_of_nonneg_left lo hs,
         by simpa [Rat.mul_add] using Rat.mul_le_mul_of_nonneg_left hi hs⟩

theorem trans {x y z ex ey : Rat} (hx : Within x y ex) (hy : Within y z ey) :
    Within x z (ex + ey) := by
  unfold Within at *
  grind

theorem between {x y z ex ey : Rat} (hx : Within x z ex) (hy : Within y z ey) :
    Within x y (ex + ey) := by
  unfold Within at *
  grind

end Within

/-- Convert both inputs to base units, then add. Each radius is in base units. -/
theorem base_add_error {s t x y left right out eLeft eRight eAdd : Rat}
    (hl : Within left (s * x) eLeft) (hr : Within right (t * y) eRight)
    (ha : Within out (left + right) eAdd) :
    Within out (s * x + t * y) (eLeft + eRight + eAdd) := by
  simpa [Rat.add_comm, Rat.add_assoc] using ha.trans (hl.add hr)

/-- Convert the right operand into the left operand's unit, add there, then normalize.
The conversion and addition errors are measured in the left unit. -/
theorem left_unit_add_error {s t x y right sum out eConvert eAdd eBase : Rat}
    (hs : 0 < s) (hc : Within right ((t / s) * y) eConvert)
    (ha : Within sum (x + right) eAdd) (hb : Within out (s * sum) eBase) :
    Within out (s * x + t * y) (s * (eConvert + eAdd) + eBase) := by
  have hsum : Within sum (x + (t / s) * y) (eConvert + eAdd) := by
    simpa only [Rat.zero_add, Rat.add_comm eAdd eConvert] using ha.trans ((Within.exact x).add hc)
  rw [← normalize_add s t x y hs]
  simpa [Rat.add_comm] using hb.trans (hsum.scale (Rat.le_of_lt hs))

/-- The discrepancy between the two addition paths is at most the sum of their
forward-error bounds. All terms in the final bound are in base units. -/
theorem add_paths_error {s t x y left right fast converted sum stored : Rat}
    {eLeft eRight eFast eConvert eAdd eBase : Rat}
    (hs : 0 < s) (hl : Within left (s * x) eLeft) (hr : Within right (t * y) eRight)
    (hf : Within fast (left + right) eFast)
    (hc : Within converted ((t / s) * y) eConvert) (ha : Within sum (x + converted) eAdd)
    (hb : Within stored (s * sum) eBase) :
    Within fast stored ((eLeft + eRight + eFast) + (s * (eConvert + eAdd) + eBase)) :=
  (base_add_error hl hr hf).between (left_unit_add_error hs hc ha hb)

/-- Error of the canonical-magnitude path for a finite explicit conversion. The ideal
base magnitude is `q`, the ideal destination scale is `t`, and the positive divisor
actually emitted is `k`. The middle term is the exact bias from rounding that constant. -/
theorem conversion_error {q base t k out eBase eDiv : Rat} (hk : 0 < k) (_ht : 0 < t)
    (hb : Within base q eBase) (hd : Within out (base / k) eDiv) :
    Within out (q / t) (eDiv + (eBase / k + (q / k - q / t).abs)) := by
  have scaled : Within (base / k) (q / k) (eBase / k) := by
    simpa only [Rat.div_def, Rat.mul_comm k⁻¹] using hb.scale (Rat.le_of_lt (Rat.inv_pos.mpr hk))
  have bias : Within (q / k) (q / t) ((q / k - q / t).abs) := by
    unfold Within
    by_cases h : 0 ≤ q / k - q / t
    · rw [Rat.abs_of_nonneg h]
      grind
    · rw [Rat.abs_of_nonpos (by grind)]
      grind
  exact hd.trans (scaled.trans bias)

/-- If the exact operands are separated by more than their combined error budgets,
their strict comparison has the same truth value on the approximations. -/
theorem lt_stable {a b x y ex ey : Rat} (hx : Within x a ex) (hy : Within y b ey)
    (separated : a + (ex + ey) < b ∨ b + (ex + ey) < a) :
    x < y ↔ a < b := by
  unfold Within at *
  grind

end UnitJit.Scalar.Rounding
