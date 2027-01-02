"""The film: two update rules with the same computer time. It uses the saved chains in data/.

python two_rules.py              writes two_rules.mp4 and two_rules.gif (needs ffmpeg)
python two_rules.py frame 0.4    writes one frame only, after 40 % of the time, to frame.png
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
INK, SOFT, BLUE, PALE = "#1b2733", "#6b7683", "#1f5aa6", "#c9dbef"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9aa3ae", "text.color": INK})
SECONDS, HOLD_FIRST, HOLD_LAST, FPS = 14, 1.0, 5.0, 24
METROPOLIS_STEPS = 8000                                       # the computer time of the film, in Metropolis steps

chains, settings = np.load(DATA / "chains.npz"), np.load(DATA / "settings.npz")
warmup = int(chains["warmup"])
bins = np.linspace(-0.3, 0.3, 41)
long_run = np.abs(chains["L_heatbath+or"][:, warmup:]).ravel()
long_run = np.histogram(np.concatenate([long_run, -long_run]), bins, density=True)[0]      # L and -L are equally probable

# --- the picture: 1280 x 720, two rows: the chain, and what it has collected
fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
sky = fig.add_axes([0, 0, 1, 1])
sky.set(xlim=(0, 1280), ylim=(0, 720))
sky.axis("off")
sky.text(60, 672, "Two update rules, the same computer time", fontsize=25, weight="bold", va="center")
sky.text(60, 638, "Each point is the Polyakov loop of the whole lattice. Both signs are equally probable.", fontsize=15, color=SOFT, va="center")
message = sky.text(640, 26, "", fontsize=17, weight="bold", color=BLUE, ha="center", va="center")
sky.text(1006, 66, "collected so far", fontsize=13, color=SOFT, va="center")
sky.plot([1138, 1164], [66, 66], color=INK, lw=1.8, ls=(0, (2, 1.5)))
sky.text(1171, 66, "expected", fontsize=13, color=SOFT, va="center")
sky.text(90, 66, "computer time", fontsize=13, color=SOFT, va="center")
sky.annotate("", (320, 66), (218, 66), arrowprops={"arrowstyle": "->", "color": SOFT, "lw": 1.4})


class Row:
    """One update rule: its chain, its histogram and its number of independent samples."""

    def __init__(self, bottom, name, colour, rule, setting):
        ms = float(settings[f"ms_{setting}"]) / float(settings["ms_metropolis_eps1.0_hits1"])      # cost of a step
        self.L = chains[f"L_{rule}"][0, warmup:warmup + int(METROPOLIS_STEPS / ms)].astype(float)
        self.tau = float(np.mean(settings[f"tau_L_{setting}"]))
        self.colour, self.bars = colour, None
        sky.text(60, bottom + 236, name, fontsize=17, weight="bold", color=colour, va="center")
        self.number = sky.text(966, bottom + 236, "", fontsize=17, weight="bold", color=colour, ha="right", va="center")
        self.chart = fig.add_axes([90 / 1280, bottom / 720, 876 / 1280, 216 / 720])
        self.side = fig.add_axes([1006 / 1280, bottom / 720, 210 / 1280, 216 / 720])
        for ax in (self.chart, self.side):
            ax.set(ylim=(-0.3, 0.3), xticks=[], yticks=[])
            ax.spines["bottom"].set_visible(False)
            ax.axhline(0, color="#c9ced6", lw=1.2, zorder=0)
        self.chart.set(xlim=(0, 1), yticks=[-0.2, 0, 0.2], yticklabels=["−0.2", "0", "0.2"])
        self.chart.tick_params(length=0, labelsize=13, colors=SOFT)
        self.side.set_xlim(0, 11)
        self.side.stairs(long_run, bins, orientation="horizontal", color=INK, lw=1.8, ls=(0, (2, 1.5)), zorder=4)
        self.line, = self.chart.plot([], [], color=colour, lw=1.1)
        self.end, = self.chart.plot([], [], "o", color=colour, ms=9, mec="white", mew=1, zorder=5, clip_on=False)

    def show(self, share):
        n = max(2, int(share * len(self.L)))
        self.line.set_data(np.arange(n) / len(self.L), self.L[:n])
        self.end.set_data([(n - 1) / len(self.L)], [self.L[n - 1]])
        if self.bars is not None:
            self.bars.remove()
        self.bars = self.side.stairs(np.histogram(self.L[:n], bins, density=True)[0], bins, orientation="horizontal", fill=True, color=self.colour, alpha=0.45)
        samples = n / (2 * self.tau)
        self.number.set_text(f"about {samples:.0f} independent sample{'' if round(samples) == 1 else 's'}" if samples >= 0.95 else "")


rows = [Row(360, "Metropolis", SOFT, "metropolis", "metropolis_eps1.0_hits1"),
        Row(100, "heatbath + overrelaxation", BLUE, "heatbath+or", "heatbath+or")]


def draw(share, last=False):
    """The picture after this share of the computer time."""
    for row in rows:
        row.show(share)
    message.set_text("Metropolis stays near one sign. The faster rule visits both signs again and again." if last else "")


if __name__ == "__main__":
    if sys.argv[1:2] == ["frame"]:
        draw(float(sys.argv[2]), last=float(sys.argv[2]) >= 1)
        fig.savefig("frame.png")
        sys.exit()
    shares = np.linspace(0.002, 1, SECONDS * FPS)
    with tempfile.TemporaryDirectory() as folder:
        for f, share in enumerate(shares):
            draw(share, last=f == len(shares) - 1)
            fig.savefig(f"{folder}/{f:04d}.png")
        hold = f"tpad=start_mode=clone:start_duration={HOLD_FIRST}:stop_mode=clone:stop_duration={HOLD_LAST}"
        source = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{folder}/%04d.png"]
        out = HERE.parent / "two_rules"
        subprocess.run([*source, "-vf", hold, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        "-map_metadata", "-1", f"{out}.mp4"], check=True)
        small = f"{hold},fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=none"
        subprocess.run([*source, "-vf", small, "-loop", "0", f"{out}.gif"], check=True)
    print("two_rules.mp4 and two_rules.gif")
