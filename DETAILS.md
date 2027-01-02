# The method, the checks and all results

The short version is in [README.md](README.md).

## The cost of one independent sample

<p align="center"><img src="figures/cost.png" width="620"></p>

The samples are of |L|, the absolute value of the Polyakov loop, on a 12³ × 4 lattice at β = 2.3. The time per step is for one thread on an 8⁴ lattice. The figure shows Metropolis with one proposal per link. The factor depends on the quantity: for the plaquette on an 8⁴ lattice it is 13. It also depends on [how Metropolis is set](#does-the-factor-depend-on-the-settings-of-metropolis).

## The model

Every link between two neighbouring sites holds a 2 × 2 matrix U of the group SU(2), stored as four real numbers. The product of the four links around one small square is a plaquette. The action S adds up the disorder of all plaquettes, and a lattice has the probability density

p(U) ∝ exp(−S(U)),  S(U) = β Σ (1 − ½ Tr U□).

β is a fixed input. A larger β favours ordered links.

A link enters only six plaquettes. The three other links of each one form a staple, so the update of one link needs only the sum A of its six staples.

<p align="center"><img src="figures/staples.png" width="560"></p>

Two quantities are measured after every step. The first is the mean plaquette. The second is the Polyakov loop L: at each point of space, multiply the links along the time direction, take half the trace, and average over space. |L| is close to zero for small β and not for large β. The change happens near β = 2.30. There |L| varies most slowly along the chain, so the rules are compared at this point.

| | |
|:---:|:---:|
| <img src="figures/transition.png" width="400"> | <img src="figures/susceptibility.png" width="400"> |

The susceptibility is the number of points in space times the variance of |L|.

<p align="center"><img src="figures/polyakov_field.png" width="640"><br>L at each point of one slice of a 64³ × 4 lattice, smoothed over one site.</p>

## Three update rules

<p align="center"><img src="figures/three_moves.png" width="620"><br>One link as a point on the unit sphere. Darker: more probable.</p>

- **Metropolis** proposes a small random change and accepts it with probability min(1, exp(−ΔS)). Here 72 % were accepted.
- **Heatbath** draws the link from its exact conditional distribution, given its neighbours. This is Gibbs sampling.
- **Overrelaxation** replaces the link by its mirror image at the same action. It never changes the action, so it is mixed with heatbath: one step is one heatbath sweep and three overrelaxation sweeps.

The first steps still depend on the start and are thrown away. After that, neighbouring samples are correlated. The autocorrelation time τ measures how long: N steps are worth N / (2τ) independent samples.

| | |
|:---:|:---:|
| <img src="figures/warmup.png" width="400"> | <img src="figures/autocorrelation.png" width="400"> |

## Does the factor depend on the settings of Metropolis?

Yes. Two settings can be chosen: the size of the proposed change, and the number of proposals that one link gets before the next link is updated. The staples are computed once per link, so five proposals cost only about three times as much as one.

| Rule | Accepted | τ of \|L\| | Relative cost |
|---|---:|---:|---:|
| Metropolis, 1 proposal per link (used in the figures) | 72 % | 1010 ± 90 | 34 ± 3 |
| Metropolis, 1 larger proposal | 44 % | 1140 ± 430 | 37 ± 14 |
| Metropolis, 5 larger proposals | 44 % | 145 ± 22 | 15 ± 2 |
| Metropolis, 10 larger proposals | 44 % | 101 ± 10 | 20 ± 2 |
| Heatbath | | 106 ± 21 | 5 ± 1 |
| Metropolis, 5 larger proposals, + overrelaxation | 44 % | 10.2 ± 0.4 | 1.7 ± 0.1 |
| Heatbath + overrelaxation | | 8.9 ± 0.3 | 1 |

Each row is the mean of four runs on the 12³ × 4 lattice at β = 2.3, with its standard error. The relative cost is the time per step times 2τ, divided by the value of the last row. The runs have 50 000 steps with one proposal, and 20 000 otherwise. They were timed on another computer than the figures, so the values differ slightly.

A larger proposal alone does not help |L|. Five proposals are the cheapest of the settings tried without overrelaxation. The largest gain comes from overrelaxation: added to Metropolis with five proposals, it lowers the cost by a factor of about 9.

## Have the chains converged?

Each rule runs four independent chains, two from ordered links and two from random links. 2000 steps are warm-up and 20 000 are kept. The limits are the usual ones: R-hat at most 1.01, and an effective sample size of at least 400.

<p align="center"><img src="figures/chains.png" width="560"><br>Green: ordered starts. Purple: random starts. Right: the distribution that each chain gives.</p>

| Rule | R-hat of \|L\| | Effective sample size | |
|---|---:|---:|---|
| Metropolis | 1.094 | 28 | does not pass |
| Heatbath | 1.010 | 474 | just passes |
| Heatbath + overrelaxation | 1.001 | 4607 | passes |

At this length the Metropolis chains still disagree, so their mean of |L| should not be used. The same holds for its plaquette (R-hat 1.020). Passing the check shows that the chains agree with each other, not that the code is right. That is tested separately.

<p align="center"><img src="figures/chain_length.png" width="460"></p>

## How the code is checked

`make test` runs 11 checks in a few seconds.

| Check | Result |
|---|---|
| Matrix algebra: associativity, determinant 1, U U† = 1 | error below 10⁻¹⁴ |
| Ordered links give a plaquette and L of 1, random links a plaquette near 0 | holds |
| Plaquette and L do not change under a random gauge transformation (exact symmetry) | error below 10⁻¹³ |
| ΔS from the staples equals the change of the full action | error below 10⁻⁹ |
| Overrelaxation keeps the action | error below 10⁻⁸ |
| Heatbath at β = 0.5 against the small-β formula, 0.1237 | within 0.002 |
| Heatbath and Metropolis at β = 2.3 against 0.6024 | both within 0.003 |

Longer runs, compared with known values:

| Quantity | This code | Known value |
|---|---:|---:|
| Plaquette at β = 0.5, 8⁴ | 0.1239 ± 0.0001 | 0.1237, formula I₂(β)/I₁(β) without its higher-order terms (I₁, I₂: modified Bessel functions) |
| Plaquette at β = 2.2986, 24³ × 4 | 0.60239 ± 0.00004 | 0.60254 ± 0.00001 [1] |
| Peak of the susceptibility, 4 sites in time | β = 2.30, in steps of 0.05 | β = 2.2986 ± 0.0006 [1] |

The published plaquette differs from this code by 0.03 %, which is more than the statistical errors. The paper does not state its lattice size, and the plaquette depends on it: at β = 2.3 this code gives 0.6033 on 12³ × 4 and 0.6022 on 12⁴.

<p align="center"><img src="figures/plaquette.png" width="430"></p>

## The same method in a Bayesian fit

A posterior has the same form as p(U). Its action is minus the logarithm of likelihood times prior. The acceptance rule, the effective sample size and R-hat are then the same.

<p align="center"><img src="figures/lattice_and_bayes.png" width="560"></p>

Two things differ. The action of the lattice is given exactly, but a posterior contains a model that can be wrong. So a fit also needs tests against data, which convergence cannot replace. And heatbath needs a conditional distribution that can be drawn directly. Most models have none, and samplers such as NUTS use the gradient of the posterior instead.

## Several cores

The sites are coloured like a checkerboard. Links in one direction on sites of one colour are not in each other's staples, so all threads can update them at the same time without locks.

| | |
|:---:|:---:|
| <img src="figures/checkerboard.png" width="360"> | <img src="figures/scaling.png" width="400"> |

On a 24⁴ lattice and a processor with 5 fast and 10 slow cores, one sweep is 8.6 times faster than on one core, at 10 ns per link.

## Run it: the details

On macOS, install `libomp` first and pass its path:

```bash
brew install libomp
make OMP="-Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include" LDLIBS="-L$(brew --prefix libomp)/lib -lomp -lm"
```

The results are saved in `data/`, so the figures can be made without a new simulation. This needs Python with NumPy, SciPy, Matplotlib and ArviZ.

```bash
python analysis/make_figures.py        # all charts, and their numbers
python analysis/chains.py table        # the table of the four chains
python analysis/run_experiments.py     # new simulations, about 10 minutes on 8 or more cores
python analysis/run_experiments.py settings    # the settings of Metropolis, an hour or more
python analysis/chains.py              # new chains, a few minutes
```

New simulations agree with the saved ones within the statistical errors, not digit by digit.

## Reference

[1] J. Fingberg, U. Heller, F. Karsch, Scaling and asymptotic scaling in the SU(2) gauge theory, Nucl. Phys. B 392 (1993) 493. Critical coupling: Table 5. Plaquette: Table 8, which does not state the lattice size.
