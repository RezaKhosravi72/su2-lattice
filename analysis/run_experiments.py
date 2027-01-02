"""Run every simulation behind the figures; results go to data/*.npz.

    python analysis/run_experiments.py            # all experiments (about 10 minutes on 8 or more cores)
    python analysis/run_experiments.py scan       # one experiment
    python analysis/run_experiments.py settings   # settings of Metropolis, an hour or more, only when named
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "su2")
DATA = os.path.join(ROOT, "data")


def run(threads=None, **kw):
    """Run ./su2 and return (sweep, plaquette, polyakov, acceptance, stdout)."""
    with tempfile.NamedTemporaryFile(suffix=".dat", delete=False) as tmp:
        out = tmp.name
    args = [BIN, "--out", out]
    for k, v in kw.items():
        flag = "--" + k.replace("_", "-")
        args += [flag] if v is True else [flag, str(v)]
    if threads:
        args += ["--threads", str(threads)]
    txt = subprocess.run(args, check=True, capture_output=True, text=True).stdout
    d = np.loadtxt(out, ndmin=2)
    os.remove(out)
    return d[:, 0], d[:, 1], d[:, 2], d[:, 3], txt


def scan():
    """Plaquette over the full coupling range (8^4, heatbath)."""
    betas = np.round(np.arange(0.2, 4.01, 0.2), 2)
    P = np.array([run(Ns=8, Nt=8, beta=b, therm=300, meas=600)[1] for b in betas])
    Pm = np.array([run(algo="metropolis", Ns=8, Nt=8, beta=b, therm=600, meas=600, hits=4, eps=1.5)[1]
                   for b in betas[::2]])
    np.savez_compressed(f"{DATA}/plaquette_scan.npz", beta=betas, P=P.astype(np.float32),
                        beta_metro=betas[::2], P_metro=Pm.astype(np.float32))


def deconfinement():
    """Polyakov loop across the finite-temperature transition, Nt = 4, three volumes."""
    betas = np.round(np.arange(1.9, 2.71, 0.05), 3)
    out = {"beta": betas}
    for Ns, meas in [(8, 6000), (12, 4000), (16, 3000)]:
        L = np.array([run(Ns=Ns, Nt=4, beta=b, therm=500, meas=meas, **{"or": 2}, seed=Ns)[2] for b in betas])
        out[f"L_Ns{Ns}"] = L.astype(np.float32)
        print(f"  Ns={Ns} done", flush=True)
    np.savez_compressed(f"{DATA}/deconfinement.npz", **out)


def snapshots():
    """Local Polyakov loop field on a 64^3 x 4 lattice: confined phase, and a quench from random links
    into the deconfined phase where domains of the two Z2 sectors (+L and -L) form and coarsen."""
    N = 64
    out = {"N": N}
    cases = [("confined", 2.0, 400, False), ("quench_early", 2.6, 25, True), ("quench_late", 2.6, 400, True)]
    for tag, b, sweeps, hot in cases:
        f = os.path.join(DATA, f"_poly_{tag}.txt")
        extra = {"hot": True} if hot else {}
        run(Ns=N, Nt=4, beta=b, therm=sweeps - 1, meas=1, **{"or": 2}, **extra, dump_poly=f, seed=3, threads=os.cpu_count())
        out[tag] = np.loadtxt(f).reshape(N, N, N).astype(np.float32)
        out[f"beta_{tag}"], out[f"sweeps_{tag}"] = b, sweeps
        os.remove(f)
        print(f"  {tag} done", flush=True)
    np.savez_compressed(f"{DATA}/polyakov_snapshots.npz", **out)


def algorithms():
    """Thermalisation and autocorrelation: Metropolis vs heatbath vs heatbath + overrelaxation."""
    cfg = dict(Ns=8, Nt=8, beta=2.3)
    algos = {"metropolis": dict(algo="metropolis", hits=1, eps=1.0),
             "heatbath": dict(algo="heatbath"),
             "heatbath+or": dict(algo="heatbath", **{"or": 3})}
    out = {}
    for name, a in algos.items():
        for start in ["cold", "hot"]:
            extra = {"hot": True} if start == "hot" else {}
            out[f"therm_{name}_{start}"] = run(**cfg, **a, **extra, therm=0, meas=300, seed=5)[1].astype(np.float32)
        _, P, _, acc, txt = run(**cfg, **a, therm=500, meas=50000, seed=6)
        out[f"P_{name}"] = P.astype(np.float32)
        # cost per update sweep (single thread, comparable across algorithms)
        t = run(**cfg, **a, therm=0, meas=300, threads=1)[4]
        out[f"ms_{name}"] = float(t.split("time/sweep = ")[1].split(" ms")[0]) * (1 + a.get("or", 0))
        if name == "metropolis":
            out["acceptance"] = float(acc.mean())
    # Polyakov loop near the transition (Nt = 4): critical slowing down
    for name, a in algos.items():
        out[f"L_{name}"] = run(Ns=12, Nt=4, beta=2.3, **a, therm=500, meas=100000, seed=7)[2].astype(np.float32)
    np.savez_compressed(f"{DATA}/algorithms.npz", **out)


def scaling():
    """OpenMP strong scaling: time per heatbath sweep vs threads, 16^4 and 24^4."""
    ncpu = os.cpu_count()
    threads = sorted({1, 2, 3, 4, 5, 6, 8, 10, 12, ncpu} & set(range(1, ncpu + 1)))
    out = {"threads": np.array(threads)}
    for N in (16, 24):
        ms = []
        for t in threads:
            best = min(float(run(Ns=N, Nt=N, beta=2.3, therm=5, meas=40, threads=t)[4]
                             .split("time/sweep = ")[1].split(" ms")[0]) for _ in range(3))
            ms.append(best)
        out[f"ms_{N}"] = np.array(ms)
        print(f"  N={N}: " + ", ".join(f"{t}:{m:.1f}ms" for t, m in zip(threads, ms)), flush=True)
    np.savez_compressed(f"{DATA}/scaling.npz", **out)


def validation():
    """Reference points: plaquette at beta = 2.3 on 12^4 and the strong-coupling point beta = 0.5 on 8^4."""
    P23 = run(Ns=12, Nt=12, beta=2.3, therm=300, meas=3000, seed=11)[1]
    P05 = run(Ns=8, Nt=8, beta=0.5, therm=200, meas=4000, seed=12)[1]
    np.savez_compressed(f"{DATA}/validation.npz", P_b2p3_12x12=P23.astype(np.float32), P_b0p5_8x8=P05.astype(np.float32))


def reference():
    """Plaquette at a coupling with a published value: beta = 2.2986, near the transition of Nt = 4 (24^3 x 4)."""
    P = run(Ns=24, Nt=4, beta=2.2986, therm=1000, meas=10000, **{"or": 3}, seed=13)[1]
    np.savez_compressed(f"{DATA}/plaquette_reference.npz", P=P.astype(np.float32), beta=2.2986)


def settings():
    """Does the cost ratio depend on how Metropolis is set? Step size eps, proposals per link (hits), overrelaxation (or).
    Four seeds each, 12^3 x 4 at beta = 2.3, one thread. Saved: autocorrelation times, acceptance, ms per step."""
    from make_figures import tau_int
    cases = [("metropolis_eps1.0_hits1", dict(algo="metropolis", eps=1.0, hits=1), 50000),
             ("metropolis_eps2.4_hits1", dict(algo="metropolis", eps=2.4, hits=1), 50000),
             ("metropolis_eps2.4_hits5", dict(algo="metropolis", eps=2.4, hits=5), 20000),
             ("metropolis_eps2.4_hits10", dict(algo="metropolis", eps=2.4, hits=10), 20000),
             ("metropolis_eps2.4_hits5+or", dict(algo="metropolis", eps=2.4, hits=5, **{"or": 3}), 20000),
             ("heatbath", dict(algo="heatbath"), 20000),
             ("heatbath+or", dict(algo="heatbath", **{"or": 3}), 20000)]
    out = {}
    for name, a, meas in cases:
        r = [run(Ns=12, Nt=4, beta=2.3, **a, therm=2000, meas=meas, seed=s, threads=1) for s in (21, 22, 23, 24)]
        out[f"tau_P_{name}"] = [tau_int(x[1])[0] for x in r]
        out[f"tau_L_{name}"] = [tau_int(np.abs(x[2]))[0] for x in r]
        out[f"acceptance_{name}"] = np.mean([x[3].mean() for x in r])
        out[f"ms_{name}"] = np.mean([float(x[4].split("time/sweep = ")[1].split(" ms")[0]) for x in r]) * (1 + a.get("or", 0))
        out[f"steps_{name}"] = meas
        print(f"  {name} done", flush=True)
    np.savez_compressed(f"{DATA}/settings.npz", **out)


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    jobs = {"validation": validation, "reference": reference, "scan": scan, "deconfinement": deconfinement, "snapshots": snapshots,
            "algorithms": algorithms, "scaling": scaling, "settings": settings}
    for name in sys.argv[1:] or [j for j in jobs if j != "settings"]:
        print(f"[{name}]", flush=True)
        jobs[name]()
