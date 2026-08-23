"""
TITLE: SABR implied volatility formulas

AIM: Given SABR's four parameters (alpha, beta, rho, nu), compute the
implied volatility the model predicts for one option strike. This is
the core formula everything else in the project calibrates and plots
against - it does not fit anything itself, it only evaluates the model.

Reference: Hagan, Kumar, Lesniewski, Woodward (2002), "Managing Smile
Risk", eqs. 2.17a-2.17c and 2.18 (lognormal), Appendix B.5 eq. B.70a
(normal/Bachelier special case, beta=0).

The SABR dynamics being modeled:
    dF        = alpha * F**beta * dW1   (the forward rate/price moves randomly)
    d(alpha)  = nu * alpha * dW2        (alpha - the vol level - moves randomly too)
    dW1 dW2   = rho dt                  (the two random moves are correlated by rho)
"""
import math


# --- Lognormal (Black) SABR: eqs. 2.17a-2.17c, 2.18 --------------------

def sabr_implied_vol(F, K, T, alpha, beta, rho, nu):
    """
    Black (lognormal) implied vol for a European option under SABR (eq. 2.17a).

    F: forward price/rate      K: strike       T: time to expiry (years)
    alpha, beta, rho, nu: the four SABR parameters (beta usually fixed
    by market convention, not calibrated - see calibrate.py)
    """
    # K == F (at-the-money) needs a separate formula: the general one
    # below divides by log(F/K), which is 0/0 exactly at K == F.
    if F == K:
        return _atm_vol(F, T, alpha, beta, rho, nu)

    fk_beta = (F * K) ** ((1 - beta) / 2)
    log_fk = math.log(F / K)

    # z measures how far this strike is from ATM, in "vol-of-vol units"
    z = (nu / alpha) * fk_beta * log_fk
    x_z = _x(z, rho)

    # denominator series expansion in log(F/K)
    denom = fk_beta * (
        1
        + (1 - beta) ** 2 / 24 * log_fk ** 2
        + (1 - beta) ** 4 / 1920 * log_fk ** 4
    )

    # time correction term (same for all strikes at a given expiry)
    time_term = 1 + (
        (1 - beta) ** 2 / 24 * alpha ** 2 / fk_beta ** 2
        + rho * beta * nu * alpha / 4 / fk_beta
        + (2 - 3 * rho ** 2) / 24 * nu ** 2
    ) * T

    return (alpha / denom) * (z / x_z) * time_term


def _x(z, rho):
    """eq. 2.17c - a helper function used by both the lognormal and normal formulas below."""
    numer = math.sqrt(1 - 2 * rho * z + z ** 2) + z - rho
    return math.log(numer / (1 - rho))


def _atm_vol(F, T, alpha, beta, rho, nu):
    """eq. 2.18 - the K -> F limit, needed since z/x(z) -> 1 there."""
    f_beta = F ** (1 - beta)
    time_term = 1 + (
        (1 - beta) ** 2 / 24 * alpha ** 2 / f_beta ** 2
        + rho * beta * nu * alpha / 4 / f_beta
        + (2 - 3 * rho ** 2) / 24 * nu ** 2
    ) * T
    return (alpha / f_beta) * time_term


# --- Normal (Bachelier) SABR: Appendix B.5, eq. B.70a -------------------

def sabr_normal_vol(F, K, T, alpha, rho, nu):
    """
    Normal (Bachelier) implied vol for SABR with beta fixed at 0
    (Appendix B.5, eq. B.70a, the beta=0 special case of eq. B.67a).

    beta=0 is the market convention for normal-quoted rates products
    such as interest-rate swaptions, where quotes are already in vol-bp
    terms rather than the lognormal percentage terms sabr_implied_vol
    expects.

    Sibling of sabr_implied_vol above (same _x() helper, same K==F
    special-case pattern). This is the formula every calibration in
    this package fits.
    """
    time_term = 1 + (2 - 3 * rho ** 2) / 24 * nu ** 2 * T

    # K == F (at-the-money): zeta -> 0 and zeta/x(zeta) -> 1, same reasoning as _atm_vol above.
    if F == K:
        return alpha * time_term

    zeta = (nu / alpha) * (F - K)
    x_zeta = _x(zeta, rho)

    return alpha * (zeta / x_zeta) * time_term
