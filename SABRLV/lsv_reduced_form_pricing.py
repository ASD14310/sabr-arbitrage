"""
TITLE: Local stochastic volatility (LSV) - the reduced-form pricing engine

AIM: Implement the generic machinery from the "Local stochastic volatility"
section of Bang (2018): given (a) an arbitrary local-volatility (LV)
function sigma(f) and (b) any "pure" stochastic-volatility (SV) process
M_t that we already know how to price/CDF, price European options on the
*actual* forward F_t - without ever simulating F_t's SDE directly. This
is model-agnostic: M_t could later be normal SABR, Heston, or anything
else with a known CDF; this file only builds the reduced-form bridge
between M_t and F_t.

Description (beginner-friendly): the paper's trick is a "divide and
conquer" idea. Pricing F_t directly is hard because it mixes two effects
at once: (1) sigma(), a local-vol function that can be as weird/skewed
as we like, and (2) alpha_t, a genuinely stochastic vol process driving
M_t. Instead of pricing the mix in one go, the paper shows you can price
the *pure* SV part M_t on its own (easy, if M_t is tractable), then use
a strike-by-strike transform to "dress it up" with the LV part sigma().
That transform is what section "Local stochastic volatility" (pages 1-2)
derives, and what this file implements: eqs. (1)-(2) (the dynamics),
eq. (3)'s supporting notation, and the two equivalent reduced-form
pricing formulas, eqs. (4) and (5).

Reference: Bang, D. (2018), "Local stochastic volatility: shaken, not
stirred", Risk.net, December 2018 - see rtp_bang_1218_late_correction.pdf
in this folder, section "Local stochastic volatility" (pp. 1-2).

Scope note: this file only builds the *forward* Lamperti transform G(f)
(enough to evaluate eqs. 4-5) and treats the drift mu as a fixed input.
Inverting G and calibrating mu so the forward is preserved (eq. 3's
"mu_T") is a separate, later step - not implemented here.
"""
import math


# ============================================================
# SECTION 1 - The LSV dynamics (eqs. 1 and 2 of the paper)
# ============================================================
#
#   dF_t = sigma(F_t) dM_t          (eq. 1)
#   dM_t = alpha_t dW_t             (eq. 2)
#
# The forward F_t is driven by a "pure" stochastic-vol
# process M_t, but *re-scaled at every instant* by a local-volatility
# function sigma(). sigma() is what shapes the skew/support of F_t (e.g.
# whether negative rates are allowed); M_t is what supplies the smile's
# convexity, via its own random volatility alpha_t.
#
# There is no dedicated function for eqs. (1)-(2) themselves - they are
# not simulated in this reduced-form approach. They are recorded here
# purely so the rest of the file's variable names (sigma, M_t, F_t) are
# anchored to the paper's notation.


# ============================================================
# SECTION 2 - Option-pricing notation
# ============================================================
# For any random variable Y observed at time T, the paper writes:
#
#   C_Y(K) = E[(Y_T - K)+]      the value of a call struck at K
#   P_Y(K) = E[(K - Y_T)+]      the value of a put struck at K
#
# We will need both C_M/P_M (on the *pure* SV process) and C_F/P_F (on
# the *actual* forward) below. Since C_F/P_F are what we are solving
# for, and C_M/P_M are assumed already available (supplied by the
# caller), we don't define price functions here - only the small
# helpers needed to combine them.

def normal_cdf(x):
    """
    Standard normal CDF, Phi(x) = P(Z <= x) for Z ~ N(0, 1).

    Used below as Phi_M, the CDF of M_T, whenever the caller's pure-SV
    process happens to be Gaussian (see the worked example at the
    bottom of this file). A real normal-SABR CDF (Proposition 1 of the
    paper) would replace this in a later step.
    """
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


# ============================================================
# SECTION 3 - The Lamperti transform (forward direction only)
# ============================================================
#
#   G(f) = integral from F0 to f of  1/sigma(u) du
#
# This is a change of variables that "undoes" the
# local-vol re-scaling in eq. (1). It converts a strike f in F-space
# into the corresponding point in M-space, so that call/put prices
# quoted on M_T (which we know how to compute) can be looked up at the
# right location. G(F0) = 0 by construction (integrating from F0 to
# itself), which is what keeps everything anchored at today's forward.
#
# We only need G evaluated forward (at each strike we're pricing), not
# inverted - inversion is only required if you want to simulate F_T
# from M_T directly, which is a later step (see the Lamperti-inversion
# note in the module docstring).

def _trapezoid(func, a, b, n_steps):
    """
    Numerically integrate `func` from a to b using the trapezoid rule:
    approximate the area under the curve as a series of thin trapezoids
    and sum them. This is the same approach the paper suggests for
    caching G ("using, for instance, a trapezoid quadrature rule on a
    fine grid" - see the "Model settings and numerical results"
    paragraph). A plain, dependency-free building block used by every
    integral in this file.
    """
    h = (b - a) / n_steps
    total = 0.5 * (func(a) + func(b))
    for i in range(1, n_steps):
        total += func(a + i * h)
    return total * h


def lamperti_transform(sigma, F0, f, n_steps=400):
    """
    G(f) = integral from F0 to f of 1/sigma(u) du   (see the paragraph
    "Lamperti's harmonic transform and drift approximation").

    sigma: a function of one variable, the local-vol function sigma(u).
    F0:    today's forward (the anchor point, where G(F0) = 0).
    f:     the point (strike) we want to transform into M-space.
    """
    if abs(f - F0) < 1e-14:
        return 0.0

    integrand = lambda u: 1.0 / sigma(u)

    if f > F0:
        return _trapezoid(integrand, F0, f, n_steps)
    else:
        # Integrating "backwards" (from a smaller f up to F0) just
        # flips the sign of a forward integral over the same range.
        return -_trapezoid(integrand, f, F0, n_steps)


# ============================================================
# SECTION 4 - Reduced-form pricing via the CDF, eq. (5)
# ============================================================
#
#   C_F(K) = integral from K to +inf of  {1 - Phi_M(G(k) + mu)} dk
#   P_F(K) = integral from -inf to K of  Phi_M(G(k) + mu) dk
#
# This is the simplest of the two reduced-form formulas 
# - it only needs Phi_M, the CDF of the pure SV process M_T
# (no call/put prices, no derivative of sigma). At every candidate
# strike k, we map k into M-space via the Lamperti transform, shift it
# by the drift mu, and ask "how likely is M_T to land above/below that
# point?" - then integrate that probability across strikes. The paper
# proves this equals the classical relationship between option prices
# and a CDF (see the proof sketch below eq. 5: "Identities in (5) stem
# from the classical relationship between option prices and the CDF").
#
# `cdf_M` must be a function cdf_M(x, T) -> P(M_T <= x). `upper_width`/
# `lower_width` truncate the (formally infinite) integral to a finite
# range wide enough to capture essentially all of the probability mass
# - the paper does the same by extrapolating the LV flat outside a
# finite interval so its own integrals stay on finite support (see
# "Local volatility specification").

def call_price_reduced_form(K, sigma, F0, mu, cdf_M, T,
                             upper_width, n_steps=200):
    """C_F(K) via eq. (5) - needs only the CDF of the pure SV process."""

    def integrand(k):
        g_k = lamperti_transform(sigma, F0, k)
        return 1.0 - cdf_M(g_k + mu, T)

    return _trapezoid(integrand, K, K + upper_width, n_steps)


def put_price_reduced_form(K, sigma, F0, mu, cdf_M, T,
                            lower_width, n_steps=200):
    """P_F(K) via eq. (5) - needs only the CDF of the pure SV process."""

    def integrand(k):
        g_k = lamperti_transform(sigma, F0, k)
        return cdf_M(g_k + mu, T)

    return _trapezoid(integrand, K - lower_width, K, n_steps)


# ============================================================
# SECTION 5 - Reduced-form pricing via replication, eq. (4)
# ============================================================
#
#   C_F(K) = sigma(K) * C_M(G(K) + mu)
#            + integral from K to +inf of sigma'(k) * C_M(G(k) + mu) dk
#
#   P_F(K) = sigma(K) * P_M(G(K) + mu)
#            - integral from -inf to K of sigma'(k) * P_M(G(k) + mu) dk
#
# In plain English: this is the "sibling" formula to eq. (5) - the
# paper shows both are mathematically equivalent (its proof sketch
# calls (4) "a replication argument using [the] Carr-Madan integral
# representation"), but this version is written directly in terms of
# call/put prices on M_T rather than its CDF. It's included here for
# completeness and to show the equivalence; call_price_reduced_form and
# put_price_reduced_form above (eq. 5) are simpler and are what the
# worked example at the bottom of this file actually uses.
#
# `call_M`/`put_M` must be functions call_M(x, T)/put_M(x, T) that
# price a call/put struck at x on the pure SV process M_T. sigma'(k),
# the local-vol function's slope, is estimated with a simple central
# finite difference, since sigma is only given to us as a black-box
# function.

def _sigma_prime(sigma, k, h=1e-4):
    """Central finite-difference estimate of sigma'(k) = d(sigma)/dk."""
    return (sigma(k + h) - sigma(k - h)) / (2 * h)


def call_price_replication(K, sigma, F0, mu, call_M, T,
                            upper_width, n_steps=200):
    """C_F(K) via eq. (4) - needs call prices on the pure SV process."""
    g_K = lamperti_transform(sigma, F0, K)
    term1 = sigma(K) * call_M(g_K + mu, T)

    def integrand(k):
        g_k = lamperti_transform(sigma, F0, k)
        return _sigma_prime(sigma, k) * call_M(g_k + mu, T)

    term2 = _trapezoid(integrand, K, K + upper_width, n_steps)
    return term1 + term2


def put_price_replication(K, sigma, F0, mu, put_M, T,
                           lower_width, n_steps=200):
    """P_F(K) via eq. (4) - needs put prices on the pure SV process."""
    g_K = lamperti_transform(sigma, F0, K)
    term1 = sigma(K) * put_M(g_K + mu, T)

    def integrand(k):
        g_k = lamperti_transform(sigma, F0, k)
        return _sigma_prime(sigma, k) * put_M(g_k + mu, T)

    term2 = _trapezoid(integrand, K - lower_width, K, n_steps)
    return term1 - term2


# ============================================================
# SECTION 6 - Worked example / sanity check
# ============================================================
# We can't yet plug in the paper's real building block (normal SABR's
# CDF - that's Proposition 1, a later step) so, as a sanity check, we
# use the simplest possible "pure SV" process: a driftless, unit-vol
# Brownian motion, M_t = W_t, started at M_0 = 0.
#
# Why M_0 = 0? Because G(F0) = 0 by construction, and the paper's
# Ito's-lemma derivation right after eq. (3) shows g_T = M_T - mu_T,
# which only holds if M_0 = 0 too (otherwise g_0 wouldn't match M_0).
#
# We then pick the simplest possible LV function: sigma(f) = alpha0,
# a constant. With a constant LV, the Lamperti transform is just a
# linear rescaling, G(f) = (f - F0) / alpha0, and mu = 0 exactly (no
# drift correction is needed, since sigma is flat so sigma' = 0). In
# that special case, F_T = F0 + alpha0 * M_T is *exactly* a Bachelier
# (normal) process with volatility alpha0 - so our reduced-form price
# should match the textbook Bachelier price exactly. This is a useful
# regression test: if the LSV machinery is correct, "LV = constant"
# must reduce to plain Bachelier.

if __name__ == "__main__":
    from sabr_risk import bachelier_price

    F0 = 0.02       # today's forward, 2%
    alpha0 = 0.005  # constant local vol level (50bp)
    T = 5.0         # 5y expiry
    mu = 0.0        # no drift correction needed - see note above

    sigma_flat = lambda f: alpha0

    # Pure SV process M_t = unit-vol Brownian motion started at 0:
    #   CDF:        P(M_T <= x) = Phi(x / sqrt(T))
    #   call price: Bachelier call with F=0, vol=1
    cdf_M_unit = lambda x, T: normal_cdf(x / math.sqrt(T))
    call_M_unit = lambda x, T: bachelier_price(0.0, x, T, 1.0, "call")

    print("Sanity check: constant LV should reduce to plain Bachelier")
    print("-" * 60)
    for K in [0.01, 0.015, 0.02, 0.025, 0.03]:
        lsv_price = call_price_reduced_form(
            K, sigma_flat, F0, mu, cdf_M_unit, T, upper_width=0.10
        )
        direct_price = bachelier_price(F0, K, T, alpha0, "call")
        print(f"K={K:6.3f}   LSV (eq. 5)={lsv_price:.6f}   "
              f"direct Bachelier={direct_price:.6f}")

    # Cross-check eq. (4) too - it should agree with eq. (5) (and
    # therefore also with the direct Bachelier price) up to numerical
    # integration error.
    print()
    print("Cross-check: eq. (4) replication vs eq. (5) CDF formula")
    print("-" * 60)
    K = 0.025
    price_eq5 = call_price_reduced_form(
        K, sigma_flat, F0, mu, cdf_M_unit, T, upper_width=0.10
    )
    price_eq4 = call_price_replication(
        K, sigma_flat, F0, mu, call_M_unit, T, upper_width=0.10
    )
    print(f"K={K:6.3f}   eq.5={price_eq5:.6f}   eq.4={price_eq4:.6f}")
