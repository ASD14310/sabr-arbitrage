"""
TITLE: Where is each model usable? A regime map in nu^2*T

AIM: Reproduce, from scratch and in about a minute, the table in
ARBITRAGE.md section 3.2: how far the LSV bridge's FIXED Lamperti grid
can be pushed before it stops covering the stochastic-vol distribution
and starts clamping - which is the numerical limit of this
implementation, not a limit of Bang's construction (see section 1).

Two quantities are computed across a grid of (T, nu):

1. **Is the LSV bridge valid here?** The construction prices via
   F_t = G^{-1}(M_t - mu), where G is tabulated on a fixed Lamperti
   grid spanning f in [F-0.40, F+2.0]. If the stochastic-vol process
   M_T puts meaningful probability outside the g-range that grid
   covers, `_safe_inverse_from_grid` clamps it, the solved drift mu
   runs away, and every price downstream is meaningless. So: compare
   M_T's 1e-5 .. 1-1e-5 quantile span against the grid's g-range.

2. **Does the classical model arbitrage here?** Fit nothing - evaluate
   Hagan's own density directly at (alpha, rho, nu, T) and report the
   deepest dip as a fraction of the peak, both raw and after the 1%
   noise floor.

Run:
    python regime_check.py

The output is the table in ARBITRAGE.md §3.2. Widen the (T, nu) grid below
if you want to probe further.
"""
import numpy as np

from calibrate_full_lsv import _quantile, make_local_vol
from lamperti_grid import build_lamperti_grid
from normal_sabr_proposition1 import cdf_M
from sabr_density import check_density

F = 0.035
ALPHA = 0.0060
RHO = 0.40
BETA_PROBE = 0.5  # a mid-range local-vol power, for sizing the Lamperti grid

EXPIRIES = (5, 10, 20, 30)
NUS = (0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70)

DENSITY_WIDTH_BP = 1200
DENSITY_N_POINTS = 1500


def main():
    sigma = make_local_vol(F, BETA_PROBE)
    _, g_grid = build_lamperti_grid(sigma, F, f_min=F - 0.40, f_max=F + 2.0)
    g_lo, g_hi = g_grid[0], g_grid[-1]

    print(f"Lamperti grid (beta={BETA_PROBE}, f in [F-0.40, F+2.0]) covers "
          f"g in [{g_lo:.3f}, {g_hi:.3f}]")
    print(f"Classical density evaluated at alpha={ALPHA * 1e4:.0f}bp, rho={RHO}, F={F * 100:.2f}%")
    print()
    print(f"{'T':>4} {'nu':>5} {'nu^2*T':>7} {'M_T 1e-5..1-1e-5 span':>26} {'bridge':>9}"
          f" {'min/peak':>10} {'raw neg':>8} {'floored':>8}")
    print("-" * 88)

    for T in EXPIRIES:
        for nu in NUS:
            def cdf(x, nu=nu, T=T):
                return cdf_M(x, 0.0, ALPHA, RHO, nu, T)

            try:
                m_low, m_high = _quantile(cdf, 1e-5), _quantile(cdf, 1.0 - 1e-5)
                bridge = "valid" if (m_low >= g_lo and m_high <= g_hi) else "CLAMPED"
                span = f"[{m_low:9.3f}, {m_high:9.3f}]"
            except ValueError:
                bridge, span = "CLAMPED", "(unbracketable)"

            strikes = F + np.linspace(-DENSITY_WIDTH_BP, DENSITY_WIDTH_BP,
                                      DENSITY_N_POINTS) / 10000
            density = check_density(F, T, ALPHA, RHO, nu, strikes)
            ratio = density["min_density"] / density["max_density"]

            print(f"{T:4} {nu:5.2f} {nu ** 2 * T:7.2f} {span:>26} {bridge:>9}"
                  f" {ratio:10.4f} {density['n_negative_raw']:8} {density['n_negative']:8}")

    print()
    print("Read the two right-hand columns against the 'bridge' column:")
    print("  - this implementation's Lamperti grid stops covering M_T above nu^2*T ~ 1.3;")
    print("    past there the bridge clamps and its prices are meaningless")
    print("  - the classical density first dips below zero around nu^2*T ~ 4.8,")
    print("    and clears the 1% noise floor around nu^2*T ~ 9.8")
    print()
    print("Note what this table is NOT saying. Bang's construction is arbitrage-free")
    print("by construction at every (T, nu) here - the 'CLAMPED' column is a grid")
    print("sizing limit of the PRICE bridge, not a model property. Measure the")
    print("density through cdf_M (see arbitrage_comparison.py) and it stays")
    print("positive throughout. See ARBITRAGE.md sections 1 and 3.2.")


if __name__ == "__main__":
    main()
