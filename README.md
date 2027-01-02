# Comparing Monte Carlo update rules on an SU(2) lattice

A Markov chain gives correlated samples. This C code compares three update rules for the SU(2) gauge field on a four-dimensional lattice, and asks which one gives an **independent** sample for the least computer time.

![Metropolis against heatbath with overrelaxation](animations/two_rules.gif)

*The same computer time for both rules, on a 12³ × 4 lattice at β = 2.3. Right: the values collected so far.*

## The answer

Metropolis has the fastest step, but it needs about **34 times more computer time** per independent sample than heatbath with overrelaxation. With five proposals per link the factor is still about 15.

<p align="center"><img src="figures/cost.png" width="560"></p>

## Is it right?

- 11 tests pass: matrix algebra, gauge invariance, the change of the action, and known limits.
- The mean plaquette differs from the [published value](DETAILS.md#reference) by only 0.03 %.
- Four independent chains agree for heatbath, with and without overrelaxation. The Metropolis chains do not yet agree after 20 000 steps.

The code runs in parallel with OpenMP: 8.6 times faster on 15 cores, at 10 ns per link.

## Run it

```bash
make             # Linux, GCC (macOS: see DETAILS.md)
make test        # the 11 tests
./su2 --algo heatbath --or 3 --Ns 12 --Nt 4 --beta 2.3 --meas 2000 --out run.dat
python analysis/make_figures.py     # the charts, from the saved results
```

[DETAILS.md](DETAILS.md) explains the model, the three rules, the settings and all checks.

The first version was a course project with a partner (January 2026). I rewrote it in December 2026.

Author: Reza Khosravi. Tools: [TOOLS.md](TOOLS.md).
