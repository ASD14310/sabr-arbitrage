"""
TITLE: Non-flat local-volatility bridge test for the SABR LSV engine

AIM:
Take the next small step after plug_normal_sabr_into_lsv.py.

The previous bridge test used flat local volatility:

    sigma(f) = 1

That was useful because the model then collapses to a direct shifted
normal-SABR price. This script keeps the same normal-SABR building block,
but switches on a deliberately simple non-flat local-volatility function:

    sigma(f) = 1 + slope * (f - F0)

This is not the paper's final local-volatility function. It is just a
clean debugging example: sigma is smooth, positive on the strike range we
test, and has a non-zero slope, so the extra integral term in eq. (4)
actually gets exercised.

Beginner-friendly summary:
With non-flat local volatility we no longer have a closed-form direct
benchmark like "F_T = F0 + M_T". Instead, the useful check is that the two
independent reduced-form formulas from the paper still agree:

  - eq. (5) prices by integrating the normal-SABR CDF.
  - eq. (4) prices by using normal-SABR call prices plus the sigma' term.

If those two routes give nearly the same answer after sigma is no longer
flat, the bridge is doing something genuinely more than the old toy test.

Important scope note:
Drift calibration is still not implemented here. We keep mu = 0 so this
remains a bridge consistency test, not a full calibrated LSV model.
"""

from lsv_reduced_form_pricing import (
    call_price_reduced_form,
    call_price_replication,
)
from normal_sabr_proposition1 import call_price_M, cdf_M


# ============================================================
# SECTION 1 - Shared synthetic model settings
# ============================================================
# These are the same style of synthetic inputs used in the flat bridge
# script. They are not market-calibrated numbers; they are chosen so the
# code path is easy to inspect and debug.

F0 = 0.02        # today's forward rate, 2%
M0 = 0.0         # the pure normal-SABR process starts at zero in this setup
ALPHA0 = 0.005   # starting normal-SABR volatility level, 50bp
RHO = 0.50       # correlation between M moves and volatility moves
NU = 0.20        # vol-of-vol
T = 5.0          # option expiry, 5 years
MU = 0.0         # no drift calibration yet; this is a bridge test only


# ============================================================
# SECTION 2 - Local-volatility functions
# ============================================================
# sigma_flat is kept only as a reference case. It lets the output show
# how much the simple non-flat sigma changes the LSV prices.

def sigma_flat(_f):
    """Flat local volatility: the old bridge test's simple case."""
    return 1.0


# A small positive slope is enough to make the local-vol layer non-flat.
# Since rates are written as decimals, f - F0 is around +/-0.015 in the
# displayed strike range. A slope of 8 means sigma moves by roughly
# +/-0.12 there, staying safely positive and easy to reason about.
LOCAL_VOL_SLOPE = 8.0


def sigma_linear(f):
    """
    Simple non-flat local volatility.

    If f is above F0, sigma is above 1.
    If f is below F0, sigma is below 1.

    That gives the bridge a real sigma'(f) term to process without using
    the paper's more complex final local-volatility parametrisation yet.
    """
    return 1.0 + LOCAL_VOL_SLOPE * (f - F0)


# ============================================================
# SECTION 3 - Normal-SABR wrappers for the generic LSV engine
# ============================================================
# lsv_reduced_form_pricing.py expects small two-argument functions:
#
#   cdf_M(x, expiry)
#   call_M(x, expiry)
#
# normal_sabr_proposition1.py needs the SABR parameters too, so the
# wrappers below fill in the synthetic settings from Section 1.

def normal_sabr_cdf_for_lsv(x, expiry):
    """CDF of the pure normal-SABR process M_T at level x."""
    return cdf_M(x, M0, ALPHA0, RHO, NU, expiry)


def normal_sabr_call_for_lsv(x, expiry):
    """Call price on the pure normal-SABR process M_T struck at x."""
    return call_price_M(x, M0, ALPHA0, RHO, NU, expiry)


# ============================================================
# SECTION 4 - Small pricing helpers
# ============================================================
# The same engine functions can price either the flat reference case or
# the non-flat test case. Passing sigma_func keeps the comparison compact.

def lsv_call_via_cdf(K, sigma_func):
    """Eq. (5): price a call by integrating survival probabilities."""
    return call_price_reduced_form(
        K,
        sigma_func,
        F0,
        MU,
        normal_sabr_cdf_for_lsv,
        T,
        upper_width=0.30,
        n_steps=800,
    )


def lsv_call_via_replication(K, sigma_func):
    """Eq. (4): price a call with the call-price replication formula."""
    return call_price_replication(
        K,
        sigma_func,
        F0,
        MU,
        normal_sabr_call_for_lsv,
        T,
        upper_width=0.30,
        n_steps=800,
    )


# ============================================================
# SECTION 5 - Plot the local-volatility shape
# ============================================================
# This is plot 1 from the visualisation list: it shows the input local-vol
# function itself before we look at option prices. For beginners, this is
# the cleanest first picture because it answers:
#
#   "What did we actually change versus the flat-LV bridge test?"
#
# In this script, sigma_linear(K) slopes upward with strike. That means
# higher strikes receive a larger local-vol multiplier than lower strikes.

def plot_local_volatility_shape(output_path="nonflat_local_vol_shape.png"):
    """Save a chart of flat sigma(K) versus the simple non-flat sigma(K)."""
    import matplotlib.pyplot as plt

    # Build a smooth strike grid around the strikes used in the table.
    # The values are decimal rates: 0.005 means 0.5%, 0.020 means 2%.
    min_strike = 0.000
    max_strike = 0.040
    n_points = 101
    strike_grid = [
        min_strike + i * (max_strike - min_strike) / (n_points - 1)
        for i in range(n_points)
    ]

    flat_values = [sigma_flat(K) for K in strike_grid]
    nonflat_values = [sigma_linear(K) for K in strike_grid]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        [K * 100 for K in strike_grid],
        flat_values,
        color="gray",
        linestyle="--",
        linewidth=2,
        label="Flat LV: sigma(K) = 1",
    )
    ax.plot(
        [K * 100 for K in strike_grid],
        nonflat_values,
        color="C0",
        linewidth=2.5,
        label=f"Non-flat LV: sigma(K) = 1 + {LOCAL_VOL_SLOPE:.1f}(K - F0)",
    )

    # Mark today's forward so the viewer can see where sigma(K) equals 1.
    ax.axvline(F0 * 100, color="black", linewidth=1, alpha=0.6)
    ax.text(
        F0 * 100,
        min(nonflat_values),
        " F0",
        va="bottom",
        ha="left",
        fontsize=9,
    )

    ax.set_title("Simple non-flat local-volatility function")
    ax.set_xlabel("Strike K (%)")
    ax.set_ylabel("Local-vol multiplier sigma(K)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


# ============================================================
# SECTION 6 - Run the non-flat bridge test
# ============================================================

def main():
    strikes = [0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035]

    # This tolerance is intentionally looser than machine precision,
    # because both formulas use numerical integration and the normal-SABR
    # CDF/call formulas are closed-form approximations.
    pass_tolerance = 5e-5
    max_eq4_eq5_diff = 0.0

    print("Normal SABR into LSV with simple non-flat local volatility")
    print("=" * 78)
    print(f"F0={F0:.4f}, alpha0={ALPHA0:.4f}, rho={RHO:.2f}, nu={NU:.2f}, T={T:.1f}")
    print(f"Non-flat local vol: sigma(f) = 1 + {LOCAL_VOL_SLOPE:.1f} * (f - F0)")
    print("Drift calibration is not included here: mu = 0")
    print()
    print(
        "Strike    sigma(K)    Flat eq.(5)   Nonflat eq.(5) "
        " Nonflat eq.(4)   eq4-eq5      nonflat-flat"
    )
    print("-" * 78)

    for K in strikes:
        flat_eq5 = lsv_call_via_cdf(K, sigma_flat)
        nonflat_eq5 = lsv_call_via_cdf(K, sigma_linear)
        nonflat_eq4 = lsv_call_via_replication(K, sigma_linear)

        eq4_eq5_diff = nonflat_eq4 - nonflat_eq5
        nonflat_flat_diff = nonflat_eq5 - flat_eq5
        max_eq4_eq5_diff = max(max_eq4_eq5_diff, abs(eq4_eq5_diff))

        print(
            f"{K:7.4f}   {sigma_linear(K):8.4f}   {flat_eq5:12.8f}   "
            f"{nonflat_eq5:14.8f}   {nonflat_eq4:14.8f}   "
            f"{eq4_eq5_diff: .2e}   {nonflat_flat_diff: .2e}"
        )

    print()
    print("Interpretation:")
    print(f"Max non-flat eq.(4) versus eq.(5) difference: {max_eq4_eq5_diff:.2e}")
    print("The nonflat-flat column confirms the local-vol shape is changing prices.")

    if max_eq4_eq5_diff <= pass_tolerance:
        print(f"PASS: the two non-flat reduced-form routes agree within {pass_tolerance:.1e}.")
    else:
        print(f"FAIL: difference is above {pass_tolerance:.1e}; inspect integration settings.")

    print()
    print("Plot:")
    try:
        output_path = plot_local_volatility_shape()
        print(f"Saved local-volatility shape plot to {output_path}")
    except ImportError as exc:
        print(f"Plot skipped because matplotlib is not installed: {exc}")


if __name__ == "__main__":
    main()
