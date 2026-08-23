"""
TITLE: Recovery test - normal (Bachelier) SABR

AIM: Same idea as test_calibration.py, but for the normal-vol formula
(beta fixed at 0) instead of the lognormal one. We still don't have
real market data plugged in here - it's a synthetic "market" smile we
generate ourselves, purely to prove calibrate_sabr_normal recovers
known parameters correctly before trusting it on real data (see
the parent project's calibrate_real_smile.py for that next step).

Units note: F and alpha are in rate-decimal terms here (e.g. F=0.03
means a 3% forward, alpha=0.008 means roughly an 80bp vol level) -
matching the units a smile file uses once its basis-point quotes are
converted (see smile_data.strikes_and_vols).
"""
from sabr import sabr_normal_vol
from calibrate import calibrate_sabr_normal

# --- Ground truth: the parameters we're pretending the market has ------
F = 0.03  # 3% forward swap rate
T = 1.0
true_alpha, true_rho, true_nu = 0.008, -0.3, 0.4  # alpha in vol-rate units (~80bp)

# --- Generate a synthetic "market" smile from the ground truth ---------
strikes = [0.01, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05]
market_vols = [
    sabr_normal_vol(F, K, T, true_alpha, true_rho, true_nu)
    for K in strikes
]

# --- Calibrate against that synthetic smile, as if it were real data ---
alpha, rho, nu = calibrate_sabr_normal(F, T, strikes, market_vols)

# --- Compare: did we get true_alpha/true_rho/true_nu back? -------------
print(f"true:  alpha={true_alpha}, rho={true_rho}, nu={true_nu}")
print(f"fit:   alpha={alpha:.6f}, rho={rho:.4f}, nu={nu:.4f}")

print("\nstrike  market_vol  fit_vol")
for K, mv in zip(strikes, market_vols):
    fv = sabr_normal_vol(F, K, T, alpha, rho, nu)
    print(f"{K:6}  {mv:.6f}    {fv:.6f}")
