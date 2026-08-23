"""
TITLE: Proposition 1 internal consistency - price and CDF must agree

AIM: Guard the numerical fix in normal_sabr_proposition1's
exp_times_normal_cdf. Proposition 1 gives three closed forms for the
same law, so they are bound by exact identities:

    (a)  dC_xi/dxi_K  = Phi_xi(xi_K) - 1
    (b)  dP_/dxi_K    = (Phi_xi(xi_K) - 1) / xi_K^2
    (c)  Phi_M(K)     = 1 + dC_M/dK          (the same thing in K-space)

These are not approximations. They follow from C(K) = E[(X-K)^+] and a
monotone change of variables, so any violation is an implementation
defect, never a modelling choice.

They used to fail badly. Evaluating exp(A)*Phi(x) naively, with A ~
lambda^2*T/8 large and x very negative, throws away the answer: at
nu=1, T=20 that is exp(22.5) ~ 5.9e9 multiplying Phi(-6.7) ~ 1e-11
computed as 0.5*(1+erf(...)), a subtraction of nearly equal numbers.
Errors reached 3.9e-01 for (a) at nu^2*T = 8.5 - which in implied-vol
terms meant call_price_M and cdf_M disagreeing by 25bp there and 116bp
at nu^2*T = 20.

The regime that matters most is exactly the stressed one: high nu^2*T
is where classical SABR stops being admissible and where Bang's
construction has to be trusted to show it. So this test deliberately
covers nu^2*T up to 20.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from normal_sabr_proposition1 import (  # noqa: E402
    call_price_M, call_price_xi, cdf_M, cdf_xi, put_price_inv_xi,
)
from sabr_risk import bachelier_price  # noqa: E402

CASES = [
    # (rho, nu, T) - the last two sit where the naive evaluation collapsed
    (0.35, 0.33, 5.0),
    (-0.90, 0.60, 10.0),
    (-0.50, 0.65, 20.0),
    (-0.90, 1.00, 20.0),
]

TOL_XI = 1e-7      # generous vs. the ~6e-09 actually achieved

# The nu -> 0 check needs a nu-DEPENDENT tolerance. SABR at nu=1e-3 is not
# Bachelier - it is Bachelier plus an O(nu^2) correction, and that
# correction is real model behaviour, not error. Measured: 1.275e-10 at
# nu=1e-4 and 1.294e-08 at nu=1e-3, i.e. exactly the 100x expected for a
# 10x change in nu. A flat tolerance would either pass everything or fail
# a correct implementation, so scale it the same way.
TOL_BACHELIER_COEFF = 5e-2   # tolerance = coeff * nu^2
F = 0.035

print("Proposition 1: do the price and CDF closed forms agree?\n")
print(f"{'rho':>7}{'nu':>6}{'T':>6}{'nu^2*T':>9}{'err (a)':>12}{'err (b)':>12}")

worst = 0.0
for rho, nu, T in CASES:
    xs = np.linspace(0.35, 3.0, 250)
    h = 1e-5
    err_a = err_b = 0.0
    for x in xs:
        phi = cdf_xi(x, rho, nu, T)
        d_call = (call_price_xi(x + h, rho, nu, T)
                  - call_price_xi(x - h, rho, nu, T)) / (2 * h)
        d_put = (put_price_inv_xi(x + h, rho, nu, T)
                 - put_price_inv_xi(x - h, rho, nu, T)) / (2 * h)
        err_a = max(err_a, abs(d_call - (phi - 1.0)))
        err_b = max(err_b, abs(d_put - (phi - 1.0) / x ** 2))
    worst = max(worst, err_a, err_b)
    print(f"{rho:7.2f}{nu:6.2f}{T:6.0f}{nu ** 2 * T:9.2f}{err_a:12.2e}{err_b:12.2e}")
    assert err_a < TOL_XI, (
        f"identity (a) violated at rho={rho}, nu={nu}, T={T}: {err_a:.3e} > {TOL_XI:.0e}. "
        f"Check exp_times_normal_cdf - this is the cancellation bug returning.")
    assert err_b < TOL_XI, (
        f"identity (b) violated at rho={rho}, nu={nu}, T={T}: {err_b:.3e} > {TOL_XI:.0e}.")

print(f"\nworst xi-space identity error: {worst:.2e}  (tolerance {TOL_XI:.0e})")

# --- The nu -> 0 limit must reproduce Bachelier exactly ----------------
print("\nnu -> 0 limit: normal SABR must collapse to Bachelier with vol alpha")
alpha, T = 0.0040, 20.0
strikes = F + np.array([-200.0, -100.0, 0.0, 100.0, 200.0]) / 10000
for nu in (1e-4, 1e-3):
    exact = np.array([bachelier_price(F, K, T, alpha, "call") for K in strikes])
    prop1 = np.array([call_price_M(K, F, alpha, 0.0, nu, T) for K in strikes])
    err = float(np.max(np.abs(prop1 - exact)))
    tol = TOL_BACHELIER_COEFF * nu ** 2
    print(f"  nu={nu:<8} max |call_price_M - Bachelier| = {err:.3e}   "
          f"(O(nu^2) tolerance {tol:.1e})")
    assert err < tol, (
        f"Bachelier limit broken at nu={nu}: {err:.3e} exceeds the O(nu^2) "
        f"allowance {tol:.3e}")

# --- The CDF must be a CDF ---------------------------------------------
print("\nPhi_M must be monotone (this IS the arbitrage-free property)")
for rho, nu, T in CASES:
    grid = F + np.linspace(-1400, 1400, 1200) / 10000
    cdf = np.array([cdf_M(K, F, 0.0040, rho, nu, T) for K in grid])
    step = float(np.diff(cdf).min())
    print(f"  rho={rho:>6}, nu={nu:>5}, T={T:>5.0f}: smallest CDF increment = {step:+.3e}")
    assert step >= -1e-9, (
        f"Phi_M is not monotone at rho={rho}, nu={nu}, T={T} (min increment {step:.3e}) - "
        f"the model cannot produce this, so it is a numerical defect.")

print("\nall checks passed")
