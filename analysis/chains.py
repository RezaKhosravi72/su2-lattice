"""Convergence check: four independent chains for each update rule.

    python analysis/chains.py            # simulate, save data/chains.npz, print the table (a few minutes)
    python analysis/chains.py table      # only print the table from the saved chains

Two chains start from ordered links and two from random links, each with its own seed.
If the chains have converged, they give the same distribution of an observable.
R-hat compares the variance between the chains with the variance within them (1 = no difference).
The effective sample size is the number of independent samples with the same precision.
"""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "chains.npz")
RULES = {"metropolis": ["--algo", "metropolis"],
         "heatbath": ["--algo", "heatbath"],
         "heatbath+or": ["--algo", "heatbath", "--or", "3"]}
STARTS = ["ordered", "ordered", "random", "random"]
LATTICE = ["--Ns", "12", "--Nt", "4", "--beta", "2.3"]
WARMUP, KEPT = 2000, 20000          # update steps per chain: the warm-up is saved, but not used
RHAT_MAX, ESS_MIN = 1.01, 400       # the usual thresholds (Vehtari et al. 2021)


def run_chain(rule, start, seed):
    """One chain on one thread. Returns the plaquette and the Polyakov loop after every step."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "run.dat")
        subprocess.run([os.path.join(ROOT, "su2"), *RULES[rule], *LATTICE, "--therm", "0", "--meas", str(WARMUP + KEPT),
                        "--threads", "1", "--seed", str(seed), "--out", out] + ["--hot"] * (start == "random"),
                       check=True, stdout=subprocess.DEVNULL)
        return np.loadtxt(out, usecols=(1, 2), dtype=np.float32).T


def simulate(rule, workers):
    """The four chains of one rule: arrays (4 chains, steps) for the plaquette P and the Polyakov loop L."""
    first_seed = 100 * (list(RULES).index(rule) + 1)
    with ThreadPoolExecutor(workers) as pool:
        chains = np.array(list(pool.map(lambda c: run_chain(rule, STARTS[c], first_seed + c), range(4))))
    return {f"P_{rule}": chains[:, 0], f"L_{rule}": chains[:, 1]}


def kept(d, rule, name):
    """The chains without the warm-up: the plaquette P, or the absolute value of the Polyakov loop L."""
    x = d[f"{name}_{rule}"][:, WARMUP:].astype(float)
    return np.abs(x) if name == "L" else x


def table():
    import arviz as az
    d = np.load(DATA)
    print(f"{'rule':13s}{'observable':12s}{'R-hat':>8s}{'eff. sample size':>18s}   verdict")
    for rule in RULES:
        for name, label in [("L", "|L|"), ("P", "plaquette")]:
            x = kept(d, rule, name)
            rhat, ess = float(az.rhat(x)), float(az.ess(x))
            ok = rhat <= RHAT_MAX and ess >= ESS_MIN
            print(f"{rule:13s}{label:12s}{rhat:8.4f}{ess:18.0f}   {'passes' if ok else 'does not pass'}")


if __name__ == "__main__":
    if sys.argv[1:] != ["table"]:
        out = {}
        for rule in RULES:
            out |= simulate(rule, workers=min(4, os.cpu_count()))
            print(rule, "done", flush=True)
        np.savez_compressed(DATA, warmup=WARMUP, starts=STARTS, **out)
    table()
