"""
TITLE: Validate sabr_risk.py against the paper's analytic checks

AIM: sabr_risk.py's greeks are all finite differences, so bugs (wrong
sign, wrong bump variable, wrong price function) won't announce
themselves the way a domain error would. This checks them against two
things the paper states explicitly, rather than against another
implementation of the same finite-difference logic:

1. eq. 3.7b: vega should roughly equal BSvega(K,f) * sigma_B(K,f) /
   sigma_ATM(f,f) - a model-independent approximation, so agreement
   confirms the finite difference is measuring the right quantity.
2. The eq. 3.10 note (Section 3.2, "this term is zero for beta=1"):
   for beta=0 normal-SABR, the analogous sticky-ATM correction is also
   zero (see sabr_risk.py's delta_sticky_atm docstring), so
   delta_sticky_strike and delta_sticky_atm should come out identical.
"""
from sabr import sabr_normal_vol
from sabr_risk import bachelier_vega, sabr_normal_risks

# Same ground truth as test_calibration_normal.py, so results here are
# comparable to that recovery test.
F, T = 0.03, 1.0
ALPHA, RHO, NU = 0.008, -0.3, 0.4
K = 0.032  # a strike away from the money, so vanna/skew effects show up

risks = sabr_normal_risks(F, K, T, ALPHA, RHO, NU)
print(f"F={F}, K={K}, T={T}, alpha={ALPHA}, rho={RHO}, nu={NU}")
for name, value in risks.items():
    print(f"  {name:22s} {value:.8f}")

# --- Check 1: eq. 3.7b approximation ------------------------------------
sigma_K = sabr_normal_vol(F, K, T, ALPHA, RHO, NU)
sigma_atm = sabr_normal_vol(F, F, T, ALPHA, RHO, NU)
vega_approx = bachelier_vega(F, K, T, sigma_K) * sigma_K / sigma_atm

rel_err = abs(risks["vega"] - vega_approx) / vega_approx
print(f"\neq. 3.7b check: finite-diff vega={risks['vega']:.8f}  approx={vega_approx:.8f}  rel_err={rel_err:.4%}")
# the paper calls 3.7b a "roughly" approximation (it drops the
# d(sigma_ATM)/d(alpha) ~= 1 leading-order simplification), so a loose
# tolerance is the right check here, not an exact match
assert rel_err < 0.05, "finite-difference vega should match the eq. 3.7b approximation to ~5%"

# --- Check 2: sticky-strike vs sticky-ATM delta, beta=0 -----------------
delta_diff = abs(risks["delta_sticky_strike"] - risks["delta_sticky_atm"])
print(f"eq. 3.10 check: |delta_sticky_strike - delta_sticky_atm| = {delta_diff:.10f}")
assert delta_diff < 1e-8, "for beta=0, the two deltas should be identical (flat backbone, see sabr_risk.py)"

# --- Check 3: sign sanity -------------------------------------------------
# a call's value should rise when vol rises (vega > 0), and a bump up in
# the forward should raise a call's value (delta > 0)
assert risks["vega"] > 0, "call vega should be positive"
assert risks["delta_sticky_strike"] > 0, "call delta should be positive"

print("\nall checks passed")
