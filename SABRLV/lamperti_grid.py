"""
TITLE: Lamperti transform G and its inverse, on a precomputed grid

AIM: The LSV construction prices by mapping a pure stochastic-vol
process M_t onto the actual forward F_t through the Lamperti transform

    G(f) = integral from F0 to f of du / sigma(u)

so that F_t = G^{-1}(M_t - mu). Both the drift solve (solve_mu) and the
reduced-form pricer need G^{-1} evaluated many thousands of times per
calibration, so this module integrates G once onto a grid and then
inverts by linear interpolation, rather than re-integrating each call.

Because sigma(f) > 0 everywhere, G is strictly increasing and the
inverse is well defined - that monotonicity is what makes the grid
lookup valid.

Extracted verbatim from the parent project's calibrate_lsv_mu_paper_lv.py
(SECTION 3), which wrapped these two functions in a synthetic-parameter
demo script. Only the two functions are needed by the real-smile
calibration, so they live on their own here.
"""

import bisect


def build_lamperti_grid(
    sigma_func,
    f0,
    f_min=-0.40,
    f_max=0.80,
    n_each_side=2500,
):
    """Return two sorted lists: f_grid and g_grid."""

    def inv_sigma(f):
        return 1.0 / sigma_func(f)

    # Build the lower side from F0 down to f_min.
    lower_f = [f0]
    lower_g = [0.0]
    step_down = (f_min - f0) / n_each_side
    for _ in range(n_each_side):
        previous_f = lower_f[-1]
        next_f = previous_f + step_down
        area = 0.5 * (inv_sigma(previous_f) + inv_sigma(next_f)) * step_down
        lower_f.append(next_f)
        lower_g.append(lower_g[-1] + area)

    # Build the upper side from F0 up to f_max.
    upper_f = [f0]
    upper_g = [0.0]
    step_up = (f_max - f0) / n_each_side
    for _ in range(n_each_side):
        previous_f = upper_f[-1]
        next_f = previous_f + step_up
        area = 0.5 * (inv_sigma(previous_f) + inv_sigma(next_f)) * step_up
        upper_f.append(next_f)
        upper_g.append(upper_g[-1] + area)

    # Combine into ascending f order. Skip the duplicated F0 on the upper side.
    f_grid = list(reversed(lower_f)) + upper_f[1:]
    g_grid = list(reversed(lower_g)) + upper_g[1:]
    return f_grid, g_grid


def inverse_from_grid(g_value, f_grid, g_grid):
    """Approximate G^{-1}(g_value) by linear interpolation."""
    if g_value < g_grid[0] or g_value > g_grid[-1]:
        raise ValueError(
            f"g={g_value:.6f} is outside the precomputed grid "
            f"[{g_grid[0]:.6f}, {g_grid[-1]:.6f}]"
        )

    i = bisect.bisect_left(g_grid, g_value)
    if i == 0:
        return f_grid[0]
    if i == len(g_grid):
        return f_grid[-1]

    g_left, g_right = g_grid[i - 1], g_grid[i]
    f_left, f_right = f_grid[i - 1], f_grid[i]

    weight = (g_value - g_left) / (g_right - g_left)
    return f_left + weight * (f_right - f_left)
