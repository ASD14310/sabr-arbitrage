"""
TITLE: Paper local-volatility bridge test for the SABR LSV engine

AIM:
Use the paper's eq. (21) local-volatility shape inside the existing LSV
bridge and check that the two reduced-form pricing routes still agree.

Beginner-friendly summary:
We now have three pieces:

  1. lsv_reduced_form_pricing.py
     Generic LSV pricing formulas from the paper.

  2. normal_sabr_proposition1.py
     Closed-form normal-SABR prices and CDF for the pure process M_T.

  3. paper_local_volatility.py
     The paper's local-volatility shape, normalised so sigma(F0) = 1.

This script plugs piece 3 into pieces 1 and 2.

There is no direct closed-form price for this non-flat paper LV shape.
So the useful consistency check is:

  - eq. (5): price using the normal-SABR CDF;
  - eq. (4): price using normal-SABR call prices and the sigma' term.

If eq. (4) and eq. (5) are close, the paper local-volatility function is
working numerically inside the LSV bridge.

Scope note:
Drift calibration is still not implemented. We keep mu = 0 here, so this
is a bridge consistency test, not a final calibrated LSV model.
"""

from lsv_reduced_form_pricing import (
    call_price_reduced_form,
    call_price_replication,
)
from normal_sabr_proposition1 import call_price_M, cdf_M
from paper_local_volatility import (
    F0,
    paper_sigma_normalised,
)


# ============================================================
# SECTION 1 - Synthetic normal-SABR settings
# ============================================================
# These are deliberately the same style of toy settings used in earlier
# bridge tests. They are not calibrated to any market data.

M0 = 0.0         # M_T starts at zero in the LSV setup
ALPHA0 = 0.005   # starting normal-SABR volatility level, 50bp
RHO = 0.50       # rate/vol correlation
NU = 0.20        # vol-of-vol
T = 5.0          # option expiry, 5 years
MU = 0.0         # temporary: drift calibration is still a later step


# ============================================================
# SECTION 2 - Normal-SABR wrappers for the LSV engine
# ============================================================
# The generic LSV engine expects functions with only two inputs:
#
#   cdf_M(x, expiry)
#   call_M(x, expiry)
#
# The normal-SABR implementation also needs M0, alpha0, rho and nu, so
# these wrappers fill in the fixed synthetic settings above.

def normal_sabr_cdf_for_lsv(x, expiry):
    """CDF of the pure normal-SABR process M_T at level x."""
    return cdf_M(x, M0, ALPHA0, RHO, NU, expiry)


def normal_sabr_call_for_lsv(x, expiry):
    """Call price on the pure normal-SABR process M_T struck at x."""
    return call_price_M(x, M0, ALPHA0, RHO, NU, expiry)


# ============================================================
# SECTION 3 - Pricing helpers
# ============================================================
# paper_sigma_normalised is the paper's local-vol shape scaled so:
#
#   sigma(F0) = 1
#
# That keeps the ATM scale anchored while still testing the paper's shape.

def lsv_call_via_cdf(K):
    """Eq. (5): call price from the normal-SABR CDF."""
    return call_price_reduced_form(
        K,
        paper_sigma_normalised,
        F0,
        MU,
        normal_sabr_cdf_for_lsv,
        T,
        upper_width=0.30,
        n_steps=1000,
    )


def lsv_call_via_replication(K):
    """Eq. (4): call price from normal-SABR call prices and sigma'."""
    return call_price_replication(
        K,
        paper_sigma_normalised,
        F0,
        MU,
        normal_sabr_call_for_lsv,
        T,
        upper_width=0.30,
        n_steps=1000,
    )


# ============================================================
# SECTION 4 - Plot helper
# ============================================================

def plot_bridge_results(results, output_path="paper_lv_bridge_check.png"):
    """Save a compact diagnostic plot for the paper-LV bridge test."""
    import matplotlib.pyplot as plt
    import numpy as np

    strikes = [row["K"] for row in results]
    sigma_values = [paper_sigma_normalised(K) for K in strikes]
    eq5_prices = [row["eq5"] for row in results]
    eq4_prices = [row["eq4"] for row in results]
    residuals = [row["eq4_minus_eq5"] for row in results]

    strike_pct = [K * 100 for K in strikes]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    axes[0].plot(strike_pct, sigma_values, marker="o")
    axes[0].axvline(F0 * 100, color="black", linewidth=1, alpha=0.5)
    axes[0].set_title("Paper LV shape")
    axes[0].set_xlabel("Strike K (%)")
    axes[0].set_ylabel("sigma(K), normalised")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(strike_pct, eq5_prices, marker="o", label="eq. (5) CDF")
    axes[1].plot(strike_pct, eq4_prices, marker="^", linestyle="--", label="eq. (4)")
    axes[1].set_title("LSV call prices")
    axes[1].set_xlabel("Strike K (%)")
    axes[1].set_ylabel("Call price")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    axes[2].axhline(0.0, color="black", linewidth=1, alpha=0.5, label="zero")

    # The residual table only has a few strikes. To make the visual easier
    # to read, draw a smooth curve through those points. The dots remain the
    # actual computed residuals; the curve is just a visual interpolation.
    smooth_strike_pct = np.linspace(min(strike_pct), max(strike_pct), 200)
    try:
        from scipy.interpolate import CubicSpline

        smooth_residuals = CubicSpline(strike_pct, residuals)(smooth_strike_pct)
        axes[2].plot(
            smooth_strike_pct,
            smooth_residuals,
            color="C0",
            linewidth=2.5,
            solid_capstyle="round",
            label="smooth interpolation",
        )
    except ImportError:
        # If scipy is unavailable, fall back to the straight line between
        # points. The numerical test itself is unchanged.
        axes[2].plot(strike_pct, residuals, color="C0", linewidth=2.5, label="line")

    axes[2].scatter(strike_pct, residuals, color="C0", edgecolor="white", s=38, zorder=3, label="computed points")
    axes[2].set_title("eq. (4) - eq. (5)")
    axes[2].set_xlabel("Strike K (%)")
    axes[2].set_ylabel("Price difference")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.25)

    fig.suptitle("Paper local volatility inside the LSV bridge")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


# ============================================================
# SECTION 5 - Run the bridge test
# ============================================================

def main():
    strikes = [0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035]

    # This tolerance allows for numerical quadrature error. If it fails,
    # the next thing to inspect is integration width / step count.
    pass_tolerance = 5e-5
    max_abs_diff = 0.0
    results = []

    print("Normal SABR into LSV with the paper eq. (21) local volatility")
    print("=" * 78)
    print(f"F0={F0:.4f}, alpha0={ALPHA0:.4f}, rho={RHO:.2f}, nu={NU:.2f}, T={T:.1f}")
    print("Local vol: paper_sigma_normalised(f), so sigma(F0) = 1")
    print("Drift calibration is not included here: mu = 0")
    print()
    print("Strike    sigma(K)    LSV eq.(5)     LSV eq.(4)     eq4-eq5")
    print("-" * 78)

    for K in strikes:
        price_eq5 = lsv_call_via_cdf(K)
        price_eq4 = lsv_call_via_replication(K)
        diff = price_eq4 - price_eq5

        max_abs_diff = max(max_abs_diff, abs(diff))
        results.append({"K": K, "eq5": price_eq5, "eq4": price_eq4, "eq4_minus_eq5": diff})

        print(
            f"{K:7.4f}   {paper_sigma_normalised(K):8.4f}   "
            f"{price_eq5:12.8f}   {price_eq4:12.8f}   {diff: .2e}"
        )

    print()
    print("Interpretation:")
    print(f"Max paper-LV eq.(4) versus eq.(5) difference: {max_abs_diff:.2e}")

    if max_abs_diff <= pass_tolerance:
        print(f"PASS: the two paper-LV reduced-form routes agree within {pass_tolerance:.1e}.")
    else:
        print(f"FAIL: difference is above {pass_tolerance:.1e}; inspect integration settings.")

    print()
    print("Plot:")
    try:
        output_path = plot_bridge_results(results)
        print(f"Saved paper-LV bridge diagnostic plot to {output_path}")
    except ImportError as exc:
        print(f"Plot skipped because matplotlib is not installed: {exc}")


if __name__ == "__main__":
    main()
