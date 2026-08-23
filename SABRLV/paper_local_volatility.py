"""
TITLE: Paper local-volatility function for the SABR LSV model

AIM:
Implement the local-volatility function described around eq. (21) of
Bang (2018), "Local stochastic volatility: shaken, not stirred".

This script only defines and plots the local-vol function. It does not
calibrate the drift mu or fit market data yet.
"""

import math


# ============================================================
# SECTION 1 - Example parameters
# ============================================================
# These are illustrative parameters, not a market calibration.

F0 = 0.02          # today's forward, 2%
BETA_LOW = 0.50   # power used on the low-rate side
BETA_HIGH = 0.00  # power used on the high-rate side
LAMBDA = 0.50     # speed of the tanh blend between beta values
EPSILON = 0.0032  # smooths f+ so negative rates are still supported
EPSILON_S = 0.001 # smooths the high-strike wing term
K_HIGH = F0 + 0.08
PSI = 1.0         # strength of the high-strike wing term
F_MIN = -0.03     # lower flat-extrapolation boundary
F_MAX = F0 + 0.50 # upper flat-extrapolation boundary


# ============================================================
# SECTION 2 - Building blocks from the paper
# ============================================================

def eta(epsilon, f):
    """
    Regularised positive part.

    For epsilon > 0, this is smooth and positive:
        eta(epsilon, f) = epsilon * log(1 + exp(f / epsilon))

    If epsilon is zero, it falls back to max(f, 0).
    """
    if epsilon <= 0.0:
        return max(f, 0.0)

    x = f / epsilon

    # Stable version of log(1 + exp(x)).
    if x > 40.0:
        return f
    if x < -40.0:
        return epsilon * math.exp(x)
    return epsilon * math.log1p(math.exp(x))


def beta_of_f(f, f0=F0, beta_low=BETA_LOW, beta_high=BETA_HIGH, blend_speed=LAMBDA):
    """
    Level-dependent CEV power.

    tanh smoothly moves beta(f) from beta_low to beta_high as f rises.
    """
    midpoint = 0.5 * (beta_low + beta_high)
    half_range = 0.5 * (beta_high - beta_low)
    return midpoint + half_range * math.tanh(blend_speed * (f - f0))


def sigma_star(
    f,
    epsilon=EPSILON,
    epsilon_s=EPSILON_S,
    k_high=K_HIGH,
    psi=PSI,
):
    """
    Raw local-vol backbone before flat extrapolation.

    sigma*(f) = eta(epsilon, f)^beta(f)
                + psi * eta(epsilon_s, f - K_high)
    """
    beta = beta_of_f(f)
    backbone = eta(epsilon, f) ** beta
    high_strike_wing = psi * eta(epsilon_s, f - k_high)
    return backbone + high_strike_wing


def clamp(value, lower, upper):
    """Keep value inside [lower, upper]."""
    return min(max(value, lower), upper)


def paper_sigma_raw(f, f_min=F_MIN, f_max=F_MAX):
    """
    Eq. (21): flat-extrapolated local volatility.

    The paper uses sigma(f) = sigma*(min(max(f, f_min), f_max)).
    """
    clipped_f = clamp(f, f_min, f_max)
    return sigma_star(clipped_f)


def paper_sigma_normalised(f, f0=F0):
    """
    Same shape as eq. (21), scaled so sigma(F0) = 1.

    This is handy for bridge tests because alpha0 keeps the ATM scale.
    """
    return paper_sigma_raw(f) / paper_sigma_raw(f0)


# ============================================================
# SECTION 3 - Quick visual check
# ============================================================

def plot_paper_local_vol(output_path="paper_local_volatility_shape.png"):
    """Save a simple plot of the raw and normalised paper LV shapes."""
    import matplotlib.pyplot as plt

    min_strike = -0.04
    max_strike = 0.14
    n_points = 181
    strikes = [
        min_strike + i * (max_strike - min_strike) / (n_points - 1)
        for i in range(n_points)
    ]

    raw_values = [paper_sigma_raw(K) for K in strikes]
    normalised_values = [paper_sigma_normalised(K) for K in strikes]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([K * 100 for K in strikes], raw_values, label="Raw paper sigma")
    ax.plot(
        [K * 100 for K in strikes],
        normalised_values,
        label="Normalised paper sigma, sigma(F0)=1",
    )
    ax.axvline(F0 * 100, color="black", linewidth=1, alpha=0.6)
    ax.axvline(F_MIN * 100, color="gray", linestyle="--", linewidth=1)
    ax.axvline(F_MAX * 100, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Paper local-volatility function, eq. (21)")
    ax.set_xlabel("Rate / strike f (%)")
    ax.set_ylabel("Local volatility sigma(f)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main():
    print("Paper local-volatility function, eq. (21)")
    print("=" * 56)
    print(f"F0={F0:.4f}, beta_low={BETA_LOW:.2f}, beta_high={BETA_HIGH:.2f}")
    print(f"epsilon={EPSILON:.4f}, epsilon_s={EPSILON_S:.4f}, psi={PSI:.2f}")
    print()
    print("f         beta(f)    sigma_raw    sigma_normalised")
    print("-" * 56)

    for f in [-0.02, 0.00, 0.01, F0, 0.04, 0.08, 0.12]:
        print(
            f"{f: .4f}    {beta_of_f(f): .4f}    "
            f"{paper_sigma_raw(f): .6f}    {paper_sigma_normalised(f): .6f}"
        )

    print()
    try:
        output_path = plot_paper_local_vol()
        print(f"Saved plot to {output_path}")
    except ImportError as exc:
        print(f"Plot skipped because matplotlib is not installed: {exc}")


if __name__ == "__main__":
    main()
