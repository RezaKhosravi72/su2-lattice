"""Make every chart in figures/ from the saved data in data/, and print the numbers of DETAILS.md.

    python analysis/make_figures.py

The schematics are in figures/tikz/ (build.sh).
"""
import os

import arviz as az
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.special import iv

from chains import ESS_MIN, KEPT, RHAT_MAX, kept

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, FIG = os.path.join(ROOT, "data"), os.path.join(ROOT, "figures")
BETA_C = 2.2986      # transition of the infinite lattice with Nt = 4: Fingberg, Heller, Karsch, Nucl. Phys. B 392 (1993) 493
P_AT_BETA_C = 1 - 0.39746                                    # published plaquette at this coupling, same paper, Table 8

INK, GREY, LIGHT = "#1F2430", "#78808C", "#D9DDE3"
RULES = [("metropolis", "Metropolis", "#8C2341", "#8C2341"),      # key in the data, name, colour, colour of its label
         ("heatbath", "heatbath", "#D99A1C", "#9A6A00"),
         ("heatbath+or", "heatbath + overrelaxation", "#1F5FA8", "#1F5FA8")]
SIZES = {8: "#9DBFE3", 12: "#4F88C6", 16: "#0B3156", 24: "#0B3156"}                # larger lattice = darker blue
STARTS = ["#1F6F6F", "#67B7AE", "#6B5CA5", "#B5A6DE"]                              # two ordered, two random starts
DIVERGING = LinearSegmentedColormap.from_list("sign", ["#1F5FA8", "#F1F1F1", "#8C2341"])

mpl.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 12, "text.color": INK,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "axes.linewidth": 0.9,
    "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "lines.linewidth": 2.2, "lines.solid_capstyle": "round", "savefig.dpi": 220, "savefig.bbox": "tight",
    "figure.constrained_layout.use": True,
})


def load(name):
    return np.load(os.path.join(DATA, name + ".npz"))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)


# ---------------------------------------------------------------- statistics of a chain
def autocorrelation(x):
    """rho(t): the correlation of a chain with itself, shifted by t steps."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    c = np.fft.irfft(f * np.conj(f))[:n] / (n - np.arange(n))
    return c / c[0]


def tau_int(x):
    """Integrated autocorrelation time: 1/2 + sum of rho(t), stopped at the first lag W >= 6 tau.
    Returns tau, its standard error (Madras and Sokal), and W."""
    rho, n, tau = autocorrelation(x), len(x), 0.5
    for w in range(1, n // 2):
        tau += rho[w]
        if w >= 6 * tau:
            break
    return tau, tau * np.sqrt((4 * w + 2) / n), w


def mean_err(x, nbins=20):
    """Mean, and its error from the means of 20 bins (neighbouring samples are correlated)."""
    m = np.array([b.mean() for b in np.array_split(np.asarray(x, float), nbins)])
    return m.mean(), m.std(ddof=1) / np.sqrt(nbins)


def susceptibility(L, Ns, nbins=20):
    """Ns^3 times the variance of |L|, with a jackknife error over the bins."""
    b = np.array_split(np.abs(np.asarray(L, float)), nbins)
    jk = np.array([Ns ** 3 * np.var(np.concatenate(b[:i] + b[i + 1:])) for i in range(nbins)])
    return Ns ** 3 * np.var(np.concatenate(b)), np.sqrt((nbins - 1) * np.mean((jk - jk.mean()) ** 2))


# ---------------------------------------------------------------- the update rules
def fig_warmup():
    """Both starts reach the same plaquette (8^4 lattice, beta = 2.3)."""
    d = load("algorithms")
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    for key, _, c, _ in RULES:
        for start, ls in [("cold", "-"), ("hot", (0, (4, 1.6)))]:
            y = d[f"therm_{key}_{start}"]
            ax.plot(np.arange(1, len(y) + 1), y, color=c, ls=ls, lw=2)
    ax.set_xscale("log")
    ax.set_xlim(1, 300); ax.set_ylim(0, 1)
    ax.set_xticks([1, 10, 100], ["1", "10", "100"])
    ax.text(8, 0.80, "Metropolis", color=RULES[0][3])
    ax.text(14, 0.31, "Metropolis", color=RULES[0][3])
    ax.text(1.1, 0.755, "both heatbath rules", color=RULES[2][3], va="center", fontsize=11)
    ax.text(300, 0.93, "solid: start from ordered links", ha="right", color=GREY, fontsize=11)
    ax.text(300, 0.06, "dashed: start from random links", ha="right", color=GREY, fontsize=11)
    ax.set_xlabel("update step"); ax.set_ylabel("plaquette")
    ax.set_title("Both starts reach the same value")
    save(fig, "warmup")


def fig_autocorrelation():
    """Memory of the chain: about 10, 100 and 1000 steps."""
    d = load("algorithms")
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    for (key, name, c, ct), (x, y) in zip(RULES, [(1150, 0.76), (85, 0.66), (1.15, 0.27)]):
        L = np.abs(d[f"L_{key}"])
        tau, _, w = tau_int(L)
        rho = autocorrelation(L)[:w + 1]
        ax.plot(np.arange(1, w + 1), rho[1:], color=c, lw=2.6)
        ax.text(x, y, f"{name.replace('+ ', '+' + chr(10))}\nτ ≈ {tau if tau < 200 else round(tau, -2):.0f}",
                color=ct, va="center", linespacing=1.25)
    ax.axhline(0, color=LIGHT, lw=1, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(1, 7000); ax.set_ylim(-0.08, 1.02)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("lag t (update steps)"); ax.set_ylabel("autocorrelation ρ(t) of |L|")
    ax.set_title("How long a chain remembers")
    save(fig, "autocorrelation")


def fig_cost():
    """Time per step x steps per independent sample = time per independent sample."""
    d = load("algorithms")
    tau = np.array([tau_int(np.abs(d[f"L_{k}"]))[0] for k, *_ in RULES])
    ms = np.array([float(d[f"ms_{k}"]) for k, *_ in RULES])
    cost = 2 * tau * ms
    columns = [("time per step", ms, [f"{v:.1f} ms" for v in ms]),
               ("× steps per\nindependent sample", 2 * tau, [f"{float(f'{v:.2g}'):.0f}" for v in 2 * tau]),
               ("= time per\nindependent sample", cost, [f"{v:.0f} ×" if v > 10 else f"{v:.1f} ×" if v > 1 else "1" for v in cost / cost[-1]])]
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.6), sharey=True)
    for ax, (title, values, labels) in zip(axes, columns):
        ax.barh([2, 1, 0], values, height=0.5, color=[r[2] for r in RULES])
        for y, v, s in zip([2, 1, 0], values, labels):
            ax.text(v + 0.04 * values.max(), y, s, va="center", fontsize=12)
        ax.set_xlim(0, values.max() * 1.42)
        ax.set_title(title, fontsize=12, va="bottom")
        ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([2, 1, 0], ["Metropolis", "heatbath", "heatbath +\noverrelaxation"])
    save(fig, "cost")


# ---------------------------------------------------------------- four independent chains
def fig_chains():
    """The four chains of each rule, and the distribution that each chain gives."""
    d = load("chains")
    fig, axes = plt.subplots(3, 2, figsize=(5.8, 6.6), sharey=True, sharex="col", gridspec_kw={"width_ratios": [3.2, 1]})
    for (ax, side), (key, name, _, ct) in zip(axes, RULES):
        x = kept(d, key, "L")
        for c, color in zip(x, STARTS):
            ax.plot(np.arange(KEPT)[::10] / 1000, c[::10], color=color, lw=0.55)
            h, e = np.histogram(c, bins=np.linspace(0, 0.36, 37), density=True)
            side.plot(h, 0.5 * (e[1:] + e[:-1]), color=color, lw=1.8)
        rhat, ess = float(az.rhat(x)), float(az.ess(x))
        ax.set_title(name, color=ct, pad=24)
        ax.text(0, 1.06, f"R-hat {rhat:.3f},  effective sample size {ess:.0f}", transform=ax.transAxes, va="bottom", fontsize=11.5)
        ax.set_ylabel("|L|"); ax.set_yticks([0, 0.1, 0.2, 0.3]); ax.set_ylim(0, 0.33)
        side.set_xticks([])
    axes[0, 0].set_xlim(0, KEPT / 1000)
    axes[2, 0].set_xlabel("update step (thousands)")
    axes[2, 1].set_xlabel("density of\neach chain")
    save(fig, "chains")


def fig_chain_length():
    """R-hat and effective sample size against the length of the chains."""
    d = load("chains")
    steps = np.unique(np.round(np.geomspace(250, KEPT, 14)).astype(int))
    fig, (top, low) = plt.subplots(2, 1, figsize=(5.6, 5.8), sharex=True)
    for key, name, c, ct in RULES:
        x = kept(d, key, "L")
        rhat = np.array([float(az.rhat(x[:, :n])) for n in steps])
        ess = np.array([float(az.ess(x[:, :n])) for n in steps])
        top.plot(steps, rhat - 1, "o-", color=c, ms=5)
        low.plot(steps, ess, "o-", color=c, ms=5)
        low.annotate(name.replace(" + ", "\n+ "), (steps[-1], ess[-1]), xytext=(9, 0), textcoords="offset points", color=ct, va="center", fontsize=11)
        top.annotate(name.replace(" + ", "\n+ "), (steps[-1], rhat[-1] - 1), xytext=(9, 0), textcoords="offset points", color=ct, va="center", fontsize=11)
    for ax, limit, text in [(top, RHAT_MAX - 1, "limit 1.01"), (low, ESS_MIN, "limit 400")]:
        ax.axhline(limit, color=INK, lw=1.1, ls=(0, (4, 3)), zorder=0)
        ax.text(steps[0], limit * (0.88 if ax is top else 1.14), text, fontsize=10.5, color=INK, va="top" if ax is top else "bottom")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.minorticks_off()
    top.set_yticks([0.001, 0.01, 0.1, 1], ["1.001", "1.01", "1.1", "2"])
    low.set_yticks([10, 100, 1000, 10000], ["10", "100", "1000", "10 000"])
    low.set_xticks([300, 1000, 3000, 10000], ["300", "1000", "3000", "10 000"])
    top.set_ylabel("R-hat of |L|"); low.set_ylabel("effective sample size of |L|")
    low.set_xlabel("steps kept in each of the four chains")
    top.set_title("How long must the chains be?")
    save(fig, "chain_length")


# ---------------------------------------------------------------- physics and speed
def fig_polyakov_field():
    """One slice of the local Polyakov loop on a 64^3 x 4 lattice, smoothed over one site for the display."""
    d = load("polyakov_snapshots")
    N = int(d["N"])
    k2 = sum(k ** 2 for k in np.meshgrid(*[np.fft.fftfreq(N)] * 3, indexing="ij"))
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.7))
    for ax, tag, title, sub in [(axes[0], "confined", "β = 2.0", "no order"),
                                (axes[1], "quench_early", "β = 2.6, step 25", "domains of both signs"),
                                (axes[2], "quench_late", "β = 2.6, step 400", "one sign has won")]:
        smooth = np.real(np.fft.ifftn(np.fft.fftn(d[tag]) * np.exp(-2 * np.pi ** 2 * k2)))
        im = ax.imshow(smooth[:, :, N // 2].T, origin="lower", cmap=DIVERGING, vmin=-0.45, vmax=0.45, interpolation="bicubic")
        ax.set_title(title, fontsize=12)
        ax.text(0.5, -0.05, sub, transform=ax.transAxes, fontsize=11, color=GREY, ha="center", va="top")
        ax.set_axis_off()
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.015, aspect=16, ticks=[-0.4, 0, 0.4])
    cb.set_label("Polyakov loop L(x)")
    cb.outline.set_visible(False)
    save(fig, "polyakov_field")


def fig_transition():
    """The order parameter <|L|> across the transition."""
    d = load("deconfinement")
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for Ns, dy in [(8, 0.027), (12, 0.0), (16, -0.027)]:
        m = np.array([mean_err(np.abs(L))[0] for L in d[f"L_Ns{Ns}"]])
        ax.plot(d["beta"], m, "o-", color=SIZES[Ns], ms=5, lw=1.8)
        ax.text(1.9, 0.10 + 1.7 * dy, f"{Ns}³ × 4 sites", color=SIZES[Ns] if Ns > 8 else "#5E8FC2", fontweight="bold", fontsize=11, va="center")
    ax.axvline(BETA_C, color=GREY, ls=(0, (4, 3)), lw=1.1, zorder=0)
    ax.text(BETA_C - 0.015, 0.36, "published\ntransition", ha="right", color=GREY, fontsize=11, va="center")
    ax.set_ylim(0, 0.42); ax.set_yticks([0, 0.2, 0.4]); ax.set_xticks([2.0, 2.2, 2.4, 2.6])
    ax.set_xlabel("β"); ax.set_ylabel("mean of |L|")
    ax.set_title("The lattice orders near β = 2.30")
    save(fig, "transition")


def fig_susceptibility():
    """The fluctuations of |L| are largest at the published transition."""
    d = load("deconfinement")
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for Ns, y in [(8, 3.1), (12, 6.2), (16, 11.6)]:
        chi = np.array([susceptibility(L, Ns) for L in d[f"L_Ns{Ns}"]])
        ax.errorbar(d["beta"], chi[:, 0], chi[:, 1], fmt="o-", color=SIZES[Ns], ms=5, lw=1.8, elinewidth=1.2)
        ax.text(2.35, y, f"{Ns}³ × 4 sites", color=SIZES[Ns] if Ns > 8 else "#5E8FC2", fontweight="bold", fontsize=11, va="center")
    ax.axvline(BETA_C, color=GREY, ls=(0, (4, 3)), lw=1.1, zorder=0)
    ax.text(BETA_C - 0.015, 11.6, "published\ntransition", ha="right", color=GREY, fontsize=11, va="center")
    ax.set_ylim(0, 13.2); ax.set_yticks([0, 5, 10]); ax.set_xticks([2.0, 2.2, 2.4, 2.6])
    ax.set_xlabel("β"); ax.set_ylabel("susceptibility of |L|")
    ax.set_title("Fluctuations peak at the transition")
    save(fig, "susceptibility")


def fig_plaquette():
    """The plaquette lies on the known limits at small and at large beta (8^4 lattice)."""
    d = load("plaquette_scan")
    b = np.linspace(0.05, 4.1, 400)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(b[b < 2.1], (iv(2, b) / iv(1, b))[b < 2.1], color=GREY, lw=1.6, ls=(0, (4, 3)))
    ax.plot(b[b > 1.7], (1 - 3 / (4 * b))[b > 1.7], color=GREY, lw=1.6, ls=(0, (4, 3)))
    ax.plot(d["beta"], d["P"].mean(axis=1), "o", color=RULES[1][2], ms=7, label="heatbath")
    ax.plot(d["beta_metro"], d["P_metro"].mean(axis=1), "o", mfc="none", mec=RULES[0][2], mew=1.8, ms=11, label="Metropolis")
    ax.text(1.32, 0.235, "small-β formula\nI₂(β) / I₁(β)", color=GREY, fontsize=11, va="top")
    ax.text(2.55, 0.62, "large-β formula\n1 − 3/(4β)", color=GREY, fontsize=11, va="top")
    ax.set_xlim(0, 4.15); ax.set_ylim(0, 0.88); ax.set_yticks([0, 0.4, 0.8])
    ax.set_xlabel("β"); ax.set_ylabel("plaquette")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0)
    ax.set_title("The plaquette follows the known limits")
    save(fig, "plaquette")


def fig_scaling():
    """Speed-up of one heatbath sweep on a 15-core processor (5 fast and 10 slow cores)."""
    d = load("scaling")
    t = d["threads"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.axvspan(0, 5.5, color="#EAF0F7", lw=0, zorder=0)
    ax.text(5.35, 0.45, "5 fast cores", color=GREY, fontsize=11, ha="right")
    ax.text(5.8, 0.45, "slow cores added", color=GREY, fontsize=11)
    ax.plot([0, 11], [0, 11], color=GREY, lw=1.3, ls=(0, (4, 3)))
    ax.text(9.1, 10.0, "ideal", color=GREY, fontsize=11, ha="right")
    for N, c, dy in [(16, "#4F88C6", -1.7), (24, "#0B3156", 0.9)]:
        s = d[f"ms_{N}"][0] / d[f"ms_{N}"]
        ax.plot(t, s, "o-", color=c, ms=5.5, lw=1.8)
        ax.text(15.3, s[-1] + dy, f"{N}⁴ sites: {s[-1]:.1f} ×", color=c, fontweight="bold", fontsize=11, ha="right", va="center")
    ax.set_xlim(0, 15.6); ax.set_ylim(0, 11); ax.set_xticks([1, 5, 10, 15]); ax.set_yticks([1, 5, 10])
    ax.set_xlabel("threads"); ax.set_ylabel("speed-up")
    ax.set_title("One sweep on several cores")
    save(fig, "scaling")


# ---------------------------------------------------------------- the numbers of DETAILS.md
def print_numbers():
    d = load("algorithms")
    print(f"Metropolis acceptance {100 * float(d['acceptance']):.0f} %")
    cost = {}
    for name, label in [("L", "|L|, 12^3 x 4"), ("P", "plaquette, 8^4")]:
        for key, rule, *_ in RULES:
            x = np.abs(d[f"{name}_{key}"])
            tau, err, _ = tau_int(x)
            cost[name, key] = 2 * tau * float(d[f"ms_{key}"])
            print(f"  {label:15s} {rule:26s} tau = {tau:6.1f} +- {err:5.1f}   {float(d[f'ms_{key}']):.2f} ms per step   {cost[name, key]:7.1f} ms per independent sample")
        print(f"  {label:15s} Metropolis costs {cost[name, 'metropolis'] / cost[name, 'heatbath+or']:.1f} times as much as heatbath + overrelaxation")
    c = load("settings")
    rel = lambda name: 2 * c[f"tau_L_{name}"] * c[f"ms_{name}"] / (2 * c["tau_L_heatbath+or"].mean() * c["ms_heatbath+or"])
    for name in [k[6:] for k in c if k.startswith("tau_L_")]:
        t, q = c[f"tau_L_{name}"], rel(name)
        print(f"  settings: {name:27s} accepted {100 * float(c[f'acceptance_{name}']):3.0f} %   tau of |L| = {t.mean():6.1f} +- {t.std(ddof=1) / 2:5.1f}"
              f"   relative cost {q.mean():4.1f} +- {q.std(ddof=1) / 2:4.1f}")
    v, r = load("validation"), load("plaquette_reference")
    for label, x, ref in [("beta = 0.5, 8^4 (small-beta formula)", v["P_b0p5_8x8"], iv(2, 0.5) / iv(1, 0.5)),
                          ("beta = 2.2986, 24^3 x 4 (published)", r["P"], P_AT_BETA_C)]:
        m, e = mean_err(x)
        print(f"  plaquette at {label}: {m:.5f} +- {e:.5f}, reference {ref:.5f}, difference {100 * (m / ref - 1):+.3f} %")
    s = load("scaling")
    print(f"  24^4, 15 threads: speed-up {s['ms_24'][0] / s['ms_24'][-1]:.1f}, {1e6 * s['ms_24'][-1] / (4 * 24 ** 4):.1f} ns per link update")


if __name__ == "__main__":
    for make in (fig_warmup, fig_autocorrelation, fig_cost, fig_chains, fig_chain_length, fig_polyakov_field,
                 fig_transition, fig_susceptibility, fig_plaquette, fig_scaling):
        make()
        print("figures/" + make.__name__[4:] + ".png")
    print_numbers()
