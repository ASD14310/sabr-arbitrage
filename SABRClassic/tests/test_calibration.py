"""
TITLE: Recovery test - lognormal SABR

AIM: Prove calibrate_sabr actually works, without needing real market
data yet. The trick: generate a "market" smile ourselves from SABR
parameters we already know (true_alpha, true_rho, true_nu), then check
that calibrate_sabr can recover those same three numbers just by
looking at the smile. If it can't, the bug is in the code, not the
data - since the "market" data came from the model itself.
"""
from sabr import sabr_implied_vol
from calibrate import calibrate_sabr

# --- Ground truth: the parameters we're pretending the market has ------
F = 100.0
T = 1.0
beta = 0.5
true_alpha, true_rho, true_nu = 0.2, -0.3, 0.4

# --- Generate a synthetic "market" smile from the ground truth ---------
strikes = [70, 80, 90, 100, 110, 120, 130]
market_vols = [
    sabr_implied_vol(F, K, T, true_alpha, beta, true_rho, true_nu)
    for K in strikes
]

# --- Calibrate against that synthetic smile, as if it were real data ---
alpha, rho, nu = calibrate_sabr(F, T, beta, strikes, market_vols)

# --- Compare: did we get true_alpha/true_rho/true_nu back? -------------
print(f"true:  alpha={true_alpha}, rho={true_rho}, nu={true_nu}")
print(f"fit:   alpha={alpha:.4f}, rho={rho:.4f}, nu={nu:.4f}")

print("\nstrike  market_vol  fit_vol")
for K, mv in zip(strikes, market_vols):
    fv = sabr_implied_vol(F, K, T, alpha, beta, rho, nu)
    print(f"{K:6}  {mv:.6f}    {fv:.6f}")
