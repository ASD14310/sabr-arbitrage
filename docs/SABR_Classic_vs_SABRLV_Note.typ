#set page(paper: "a4", margin: (x: 2.2cm, y: 2.2cm), numbering: "1")
#set par(justify: true, leading: 0.62em)
#set text(size: 10.5pt)
#set heading(numbering: "1.1")
#show heading: it => block(above: 1.4em, below: 0.7em)[#it]
#show raw: set text(size: 9pt)

#let note(body) = block(
  fill: rgb("#f4f4f4"),
  stroke: (left: 3pt + rgb("#888888")),
  inset: 10pt,
  radius: 2pt,
  width: 100%,
  body,
)

#align(center)[
  #text(17pt, weight: "bold")[
    Is classical SABR arbitrage-free?
  ]
  #v(0.2em)
  #text(12pt)[A worked comparison against Bang's normal SABR]
  #v(0.6em)
  #text(9.5pt, style: "italic")[
    Technical note. All figures reproducible from the `SABRLV` package.
  ]
]

#v(1em)

= Summary

Classical SABR --- the Hagan formula that most rates desks quote from --- carries
*no guarantee* that the prices it produces are consistent with any probability
distribution. Bang's normal SABR does, by construction.

This note demonstrates that difference concretely. Both models are calibrated to
the *same* set of quoted volatilities, with at-the-money volatility pinned
identical so neither can flatter itself. Classical SABR then implies a
*negative probability density* over a wide range of strikes --- a butterfly
arbitrage against anyone quoting from it --- while Bang's construction cannot,
and additionally fits the quotes about a hundred times more closely.

#note[
  *The caveat matters as much as the result.* The demonstration needs a
  vol-of-vol far above anything in today's market. Across 829 real swaption
  smiles in four currencies, the relevant quantity $nu^2 T$ peaks at about
  $1.4$; classical SABR does not lose admissibility until roughly $5$, and the
  case below sits at $20$. So Bang's guarantee is best understood as
  *insurance* --- protection against a regime the market is not currently in ---
  rather than a fix for a live pricing problem.
]

= What "arbitrage-free" means here

A volatility smile is just a way of quoting option prices. Given a set of call
prices $C(K)$ across strikes $K$, the market is implicitly stating a probability
distribution for where the underlying rate will end up. Breeden and Litzenberger
showed how to recover it:

$ q(K) = (dif^2 C) / (dif K^2) $

$q$ is the implied probability density. Being a density, it must be
*non-negative everywhere*. If it is not, the price curve $C(K)$ is not convex in
strike, and a butterfly spread --- buy one call at $K - Delta$, sell two at $K$,
buy one at $K + Delta$ --- can be bought for a negative amount of money while
having a payoff that is never negative. That is a static arbitrage: free money,
available to anyone trading against those quotes.

The important practical point is that *this failure is invisible to fit
quality*. A model can reproduce every quoted volatility to a fraction of a basis
point and still imply negative probability just outside the quoted range, because
the violation lives where nobody quoted. Root-mean-square error cannot see it.
You have to compute the density and look.

= The two models

Both models describe the same dynamics --- a forward rate whose volatility is
itself random --- with three parameters: $alpha$ (overall volatility level),
$rho$ (correlation between rate and volatility, which tilts the smile), and $nu$
(volatility of volatility, which adds curvature).

They differ in what they actually give you.

*Classical SABR (Hagan et al., 2002)* gives a closed-form *approximation to the
implied volatility*. It is an asymptotic expansion: fast, accurate near the
money, and enormously convenient. But it is a formula for volatility, not a
probability model. Nothing in its derivation constrains the resulting price curve
to stay convex. Its accuracy degrades as $nu^2 T$ grows --- vol-of-vol squared
times time to expiry --- and past roughly $nu^2 T approx 5$ the density it
implies goes negative in the wings.

*Bang's normal SABR (2018, Proposition 1)* gives a closed form for the
*cumulative distribution function* $Phi(K)$ itself. This is the structural
difference. The density is then a first derivative of an exact expression,

$ q(K) = (dif Phi) / (dif K), $

and since $Phi$ is a genuine CDF it is non-decreasing by definition, so
$q >= 0$ automatically. Butterfly arbitrage is excluded by construction --- not
by luck, not by choosing tame parameters, and not by any check that could fail.

== Why the local-volatility layer does not break the guarantee

The full SABRLV model dresses that core with a local-volatility function
$sigma(f)$ and a drift $mu$, building the forward as

$ F_T = G^(-1)(M_T - mu), quad "where" quad G(f) = integral (dif u) / sigma(u). $

Because $sigma > 0$, the map $G$ is strictly increasing, and so is $G^(-1)$.
Therefore

$ Pr(F_T <= K) = Pr(M_T <= G(K) + mu) = Phi_M (G(K) + mu), $

which is a monotone reparameterisation of the strike axis applied to a valid CDF
--- and is therefore itself a valid CDF. The extra machinery cannot manufacture
negative density. Any negative value observed in practice is a numerical artefact
of *how the density was computed*, never a property of the model.

= The test

One calibration target: thirteen quoted normal volatilities spanning
$plus.minus 200$ basis points around a forward of $3.50%$, at a 20-year expiry.
The at-the-money volatility is $229.0$bp.

Three conditions make the comparison fair, and each is verified rather than
assumed:

+ *The target is itself admissible.* It is generated from Bang's model, so an
  arbitrage-free density reproduces it exactly (verified: minimum density
  $+0.0822$, CDF strictly increasing). This matters more than it might appear.
  A target generated from classical SABR at stressed parameters would *not* be
  admissible, and then no arbitrage-free model could fit it --- Bang would lose
  on fit quality for entirely the wrong reason.

+ *At-the-money volatility is pinned.* For each model, $alpha$ is solved so that
  it reproduces $229.0$bp exactly; only $rho$ and $nu$ are fitted. Neither model
  can improve its smile fit by sitting at a different overall volatility level.

+ *Both models must genuinely fit.* Being arbitrage-free is trivial if you ignore
  the market, so the strike-by-strike errors are reported below.

= Results

#figure(
  table(
    columns: (1.9fr, 1fr, 1fr),
    stroke: 0.5pt + rgb("#cccccc"),
    align: (left, right, right),
    table.header(
      [], [*Classical SABR*], [*SABRLV (Bang)*],
    ),
    [fitted $alpha$], [132.51 bp], [39.91 bp],
    [fitted $rho$], [$-0.1664$], [$-0.9002$],
    [fitted $nu$], [0.6752], [1.0006],
    [*ATM volatility achieved*], [*229.000 bp*], [*229.000 bp*],
    [fit RMSE], [2.064 bp], [*0.022 bp*],
    [worst error at any quote], [3.73 bp], [0.038 bp],
    [peak density], [39.87], [117.54],
    [*minimum density*], [*$-0.4782$*], [$+0.0820$],
    [*negative grid points*], [*1137*], [*0*],
    [*negative probability mass*], [*0.0538*], [*0*],
  ),
  caption: [Both models calibrated to the same thirteen quotes, at-the-money
  volatility pinned identical.],
)

Classical SABR's implied density is negative across two wide, contiguous regions
--- from $-1399$ to $-515$ basis points, and from $+693$ to $+1399$ --- and
*5.4% of its total implied probability mass sits below zero*. That last figure is
the one worth carrying: this is not a hairline numerical wobble but a
substantial, economically meaningful defect in the distribution.

Bang's CDF is strictly increasing, with a smallest increment of
$+1.15 times 10^(-5)$. No butterfly arbitrage is possible.

Note also that SABRLV fits *better*: 0.022bp against 2.064bp, with a worst-case
error of 0.038bp against 3.73bp. It is not purchasing admissibility by ignoring
the smile, which is the standard and usually justified objection to comparisons
of this kind.

#figure(
  image("classic_fails_lv_succeeds.png", width: 100%),
  caption: [Top: both models fitted to the same quotes (black dots), with
  at-the-money volatility pinned. Bottom: the densities those fits imply,
  rescaled around zero so the violation is visible --- the peaks, at 40 and 118,
  are off-scale above. Classical SABR (solid) drops below zero in both wings;
  SABRLV (dashed) stays positive throughout.],
)

== Is the violation real?

Negative density can be manufactured by a careless numerical derivative: the
second difference divides two nearly equal option prices by $Delta K^2$, which
amplifies rounding error. Refining the grid settles it --- the result is
unchanged:

#figure(
  table(
    columns: (1fr, 1fr),
    stroke: 0.5pt + rgb("#cccccc"),
    align: (left, right),
    table.header([*Grid points*], [*Classical SABR, min / peak*]),
    [1000], [$-1.200%$],
    [2000], [$-1.200%$],
    [4000], [$-1.199%$],
  ),
  caption: [Stable under refinement, so the negative region is a property of the
  formula rather than of the differencing.],
)

= A numerical bug found along the way

Worth recording, because it nearly produced the opposite conclusion.

Bang's Proposition 1 supplies both a call price and a CDF for the same law, so
they are bound by the exact identity $Phi(K) = 1 + dif C \/ dif K$. In the
original implementation they *disagreed* --- by 25bp of implied volatility at
$nu^2 T = 8.5$ and 116bp at $nu^2 T = 20$. Since the identity is exact, that had
to be an implementation defect.

The cause was floating point, not mathematics. Every building block in the
formula is a sum of terms shaped $exp(A) dot Phi(x)$, where $A ~ lambda^2 T \/ 8$
is large and $x$ is very negative. At $nu = 1$, $T = 20$ that is
$exp(22.5) approx 5.9 times 10^9$ multiplying $Phi(-6.7) approx 10^(-11)$.
Evaluating $Phi$ in the usual way as $(1 + "erf"(x \/ sqrt(2))) \/ 2$ subtracts
two nearly equal numbers there and keeps only a handful of significant digits ---
which the enormous prefactor then amplifies, and a subsequent difference of two
such terms amplifies again.

The fix rewrites $Phi(x) = "erfc"(z) \/ 2$ with $z = -x \/ sqrt(2)$ and uses the
*scaled* complementary error function $"erfcx"(z) = exp(z^2) "erfc"(z)$, so the
prefactor is folded into the exponent before evaluation and can neither overflow
nor amplify a cancelled mantissa:

$ exp(A) dot Phi(x) = 1/2 exp(A - z^2) dot "erfcx"(z), quad z > 0. $

The identity error at $nu^2 T = 8.5$ fell from $3.9 times 10^(-1)$ to
$3.5 times 10^(-10)$. A regression test now checks both identities, the
small-$nu$ limit against the exact Bachelier price, and monotonicity of the CDF.

#note[
  Any result computed with the pre-fix code above $nu^2 T approx 5$ should be
  recomputed. Earlier work in this project used real market smiles, which sit at
  $nu^2 T <= 1.4$, and is unaffected.
]

= What this does and does not mean

The structural claim is solid and general: classical SABR offers no
arbitrage-free guarantee, Bang's construction does, and the difference is
demonstrable on a fair, like-for-like calibration.

The practical claim is narrower, and should not be oversold. The case above sits
at $nu^2 T = 20$. Scanning 829 real swaption smiles across four currencies gives
the following:

#figure(
  table(
    columns: (1fr, 1fr, 1fr, 1fr),
    stroke: 0.5pt + rgb("#cccccc"),
    align: (left, right, right, right),
    table.header(
      [*Currency*], [*Smiles*], [*Max $nu^2 T$*], [*Arbitraged*],
    ),
    [USD], [208], [1.42], [0],
    [EUR], [208], [1.28], [0],
    [GBP], [208], [1.23], [0],
    [JPY], [205], [1.32], [0],
  ),
  caption: [Real swaption surfaces, density checked out to
  $plus.minus 1500$ basis points. None reach the regime where classical SABR
  loses admissibility.],
)

Every real surface tested tops out around $nu^2 T approx 1.4$ --- a factor of
three or four below where classical SABR first develops any negative density, and
roughly seven below the case constructed here. On today's quotes, classical SABR
is admissible everywhere it was tested.

So the honest reading is:

- *Classical SABR is not safe by construction.* Its admissibility is an empirical
  property of current market conditions, not a guarantee, and it is not checked
  by any fit-quality measure.
- *SABRLV is safe by construction.* That has real value --- but as insurance
  against a high vol-of-vol regime, not as a repair to anything currently
  mispriced.
- *If vol-of-vol rose substantially*, particularly at long expiries, classical
  SABR would begin producing inadmissible surfaces before anything in a
  conventional calibration report showed a problem. That is the scenario the
  guarantee is worth paying for.

= Reproducing it

From the `SABRLV` package:

```
python demo_classic_fails.py      # the test case above, with full audit trail
python arbitrage_comparison.py    # same comparison, two framings
python regime_check.py            # where each model is numerically usable
python run_tests.py               # including the Proposition-1 identity checks
```

The calibration target is synthetic and generated by a script that ships
alongside it; no market data is required or included.

#v(1em)
#line(length: 100%, stroke: 0.5pt + rgb("#cccccc"))
#text(8.5pt)[
  Hagan, P., Kumar, D., Lesniewski, A., Woodward, D. (2002), _Managing Smile
  Risk_, Wilmott Magazine. #linebreak()
  Bang, D. (2018), _Local stochastic volatility: shaken, not stirred_.
  #linebreak()
  Breeden, D., Litzenberger, R. (1978), _Prices of State-Contingent Claims
  Implicit in Option Prices_, Journal of Business.
]
