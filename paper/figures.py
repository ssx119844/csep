"""Figures 3-6 of the paper from results/summary.npz and results/examples.npz.

    python paper/figures.py [--out figures]
"""
import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Wedge  # noqa: E402

from summary import RESULTS, RISK_LEVELS, SEEDS, Summary  # noqa: E402
from csep.config import DATASETS, EILAT  # noqa: E402

WIDTH = 7.27                                                                     # inches, full text width
CAMERA, SONAR, CSEP, LOCAL = "#2A9D8F", "#E69F00", "#1F5FA8", "#8A6BB1"
CLEAR, UNKNOWN, WRONG, INK = "#A9CDE8", "#DEDEDE", "#C1272D", "#222222"
STYLE = {"csep": ("CSEP (ours)", CSEP, "o"), "sonar": ("Sonar only", SONAR, "s"),
         "local": ("Local evidence", LOCAL, "^"), "camera": ("Camera only", CAMERA, "D")}
STATES = (UNKNOWN, CLEAR, CSEP, SONAR, WRONG, "#FFFFFF")                          # colours of the certified maps
STATE_LEGEND = [Patch(fc=CSEP, label="obstacle"), Patch(fc=CLEAR, label="clear"), Patch(fc=UNKNOWN, label="unknown"),
                Patch(fc=SONAR, label="received"), Patch(fc=WRONG, label="wrong")]

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "lines.linewidth": 1.6, "lines.markersize": 4.5, "pdf.fonttype": 42, "savefig.dpi": 400})


def save(figure, folder, name):
    figure.savefig(folder / f"{name}.pdf")
    figure.savefig(folder / f"{name}.png", dpi=300)
    plt.close(figure)


def state_map(y, missing, q, certified):
    """0 unknown, 1 clear, 2 obstacle, 4 wrong; 3 where the claim is settled by the received sonar"""
    answer = np.where((q > 0.5) != y, 4, np.where(q > 0.5, 2, 1))
    return np.where(missing, np.where(certified, answer, 0), 3)


# --- Figure 3: certified maps of single frames ------------------------------------------------------------------------

def draw_fan(ax, state, zoom):
    """state (S, K): one ring per threshold; zoom: only the ring below d_1, enlarged"""
    edges = np.r_[0, EILAT.thresholds] * (8 / 3 if zoom else 1)
    step = 130.6 / EILAT.sectors
    for k in range(1 if zoom else 4):
        column = state[:, k]
        change = np.flatnonzero(np.r_[True, column[1:] != column[:-1], True])
        for a, b in zip(change[:-1], change[1:]):
            ax.add_patch(Wedge((0, 0), edges[k + 1], 155.3 - step * b, 155.3 - step * a, width=edges[k + 1] - edges[k],
                               fc=STATES[column[a]], ec="white", lw=0.25))
    for radius in edges[1:2] if zoom else edges[1:]:
        ax.add_patch(Wedge((0, 0), radius, 24.7, 155.3, width=1e-3, fc="none", ec="#8C8C8C", lw=0.35))
    ax.set(xlim=(-7.4, 7.4), ylim=(-0.1, 8.1), aspect="equal")
    ax.axis("off")


def qualitative(z, folder):
    columns = [("image", "Camera image"), ("reference", "Full sonar"), ("camera", "Camera only"),
               ("sonar", "Sonar only"), ("local", "Local evidence"), ("csep", "CSEP (ours)")]
    names = {"unsent": "Unsent", "blind": "Blind zone", "both": "Both"}
    height, cell, left, row_height = 4.3, 1.165, 0.24, 0.9
    figure = plt.figure(figsize=(WIDTH, height))
    figure.add_artist(FancyBboxPatch(
        ((left + 5 * cell - 0.01) / WIDTH, 0.3 / height), (cell + 0.02) / WIDTH, 3.985 / height, fc="#EEF4FB", ec=CSEP,
        boxstyle="round,pad=0,rounding_size=.01", lw=1, mutation_aspect=WIDTH / height, transform=figure.transFigure,
        zorder=-5))
    for r in range(4):
        case, y, missing = str(z[f"{r}|case"]), z[f"{r}|y"], z[f"{r}|missing"]
        settled = np.isfinite(z[f"{r}|range"]) & (z[f"{r}|range"] >= EILAT.thresholds[0])
        base, blind = height - 0.27 - (r + 1) * row_height, case == "blind"
        figure.text(0.1 / WIDTH, (base + 0.46) / height, names[case], rotation=90, ha="center", va="center",
                    fontweight="bold")
        for c, (m, title) in enumerate(columns):
            ours, image = m == "csep", m == "image"
            ax = figure.add_axes([(left + c * cell + 0.03) / WIDTH, (base + (0.03 if image else 0.12)) / height,
                                  (cell - 0.06) / WIDTH, (row_height - (0.06 if image else 0.16)) / height])
            centre, colour = (left + (c + 0.5) * cell) / WIDTH, CSEP if ours else INK
            if r == 0:
                figure.text(centre, (height - 0.17) / height, title, ha="center", fontweight="bold", color=colour)
            if image:
                x = z[f"{r}|image"]
                crop = int(x.shape[0] * (cell - 0.06) / (row_height - 0.06))
                start = (x.shape[1] - crop) // 2
                ax.imshow(x[:, start:start + crop])
                ax.axis("off")
                continue
            if m == "reference":
                state = np.where(y, 2, 1)
                state = np.where(settled[:, None], 3, state) if blind else state
            else:
                certified = z[f"{r}|certified|{m}"]
                state = state_map(y, missing, z[f"{r}|q|{m}"], certified)
                if blind:                                    # rings beyond d_1 are not drawn
                    state = np.where(missing | settled[:, None], state, 5)
                figure.text(centre, (base + 0.015) / height, f"{100 * certified.sum() / missing.sum():.0f}%",
                            ha="center", fontweight="bold" if ours else "normal", color=colour)
            draw_fan(ax, state, blind)
            ax.set_facecolor("none")
    figure.legend(handles=STATE_LEGEND, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.005), handlelength=1,
                  columnspacing=1.8)
    save(figure, folder, "fig3_qualitative")


# --- Figure 4: error against coverage ---------------------------------------------------------------------------------

def risk_coverage(s, folder):
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.35), sharey=True)
    figure.subplots_adjust(left=0.062, right=0.995, top=0.82, bottom=0.18, wspace=0.08)
    grid = np.linspace(2, 100, 99)
    for ax, case, title in zip(axes, ("blind", "unsent", "both"), ("Blind zone", "Unsent sectors", "Both")):
        for alpha in RISK_LEVELS:
            ax.axhline(100 * alpha, color="#BDBDBD", lw=0.7, ls=(0, (4, 2)), zorder=0)
        for m in ("camera", "local", "sonar", "csep"):
            _, colour, marker = STYLE[m]
            ours = m == "csep"
            curves = np.array([np.interp(grid, *s.data[f"curve|Eilat|{case}|{seed}|{m}"]) for seed in SEEDS])
            ax.plot(grid, curves.mean(0), color=colour, lw=2.2 if ours else 1.4, zorder=4 if ours else 2)
            ax.fill_between(grid, curves.min(0), curves.max(0), color=colour, alpha=0.15, lw=0)
            for alpha in RISK_LEVELS:
                error, coverage, _ = s.rates("Eilat", case, m, alpha)
                if error is not None:
                    ax.plot(coverage, error, marker, color=colour, mec="white", mew=0.7, ms=6.5 if ours else 5,
                            zorder=6 if ours else 3, clip_on=False)
        ax.set(xlim=(0, 100), ylim=(0, 7), xlabel="Coverage (%)", xticks=[0, 20, 40, 60, 80])
        ax.set_title(title, fontweight="bold", pad=4)
    axes[0].set_yticks([0, 1, 2, 5])
    axes[0].set_ylabel("Realized error (%)")
    handles = [Line2D([], [], color=c, marker=k, mec="white", mew=0.7, ms=6.5 if m == "csep" else 5,
                      lw=2.2 if m == "csep" else 1.4, label=n) for m, (n, c, k) in STYLE.items()]
    figure.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.01), handlelength=1.8,
                  columnspacing=1.8)
    save(figure, folder, "fig4_risk")


# --- Figure 5: one episode in bearing and time ------------------------------------------------------------------------

def episode_maps(z, folder):
    y, missing = z["episode|y"], z["episode|missing"]
    options = dict(extent=[0, 27, -65.3, 65.3], origin="lower", aspect="auto", interpolation="nearest", vmin=0, vmax=4,
                   cmap=ListedColormap(STATES[:5]))
    figure, axes = plt.subplots(2, 5, figsize=(WIDTH, 2.6), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.085, right=0.995, top=0.915, bottom=0.225, wspace=0.07, hspace=0.12)
    receivers = ("camera", "sonar", "local", "csep")
    for row, k in zip(axes, (2, 3)):
        row[0].imshow(np.where(y[..., k], 2, 1).T, **options)
        for ax, m in zip(row[1:], receivers):
            fields = (y, missing, z[f"episode|q|{m}"], z[f"episode|certified|{m}"])
            ax.imshow(state_map(*[f[..., k] for f in fields]).T, **options)
        for ax in row:
            for spine in ax.spines.values():
                spine.set_visible(True)
            ax.set(xticks=[0, 10, 20], yticks=[-60, 0, 60])
        for spine in row[4].spines.values():
            spine.set(color=CSEP, linewidth=1.6)
        row[0].set_ylabel(f"closer than {EILAT.thresholds[k]:g} m\nBearing (°)", labelpad=1)
    for ax, title in zip(axes[0], ("Full sonar", *(STYLE[m][0] for m in receivers))):
        ax.set_title(title, fontweight="bold", pad=3, color=CSEP if "ours" in title else INK)
    for ax in axes[1]:
        ax.set_xlabel("Time (s)", labelpad=1)
    figure.legend(handles=STATE_LEGEND, loc="lower center", ncol=5, bbox_to_anchor=(0.54, -0.02), handlelength=1,
                  columnspacing=1.8)
    save(figure, folder, "fig5_maps")


# --- Figure 6: what this means for a deployment -----------------------------------------------------------------------

def applications(s, folder):
    figure, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.95), gridspec_kw=dict(width_ratios=(1, 1, 1.3, 0.9)))
    figure.subplots_adjust(left=0.058, right=0.998, top=0.88, bottom=0.235, wspace=0.32)
    divisors = (32, 16, 8, 4)
    for ax, dataset in zip(axes, DATASETS.values()):                             # (a), (b) payload
        bits = [48 * dataset.sectors // v for v in divisors]
        for m in ("local", "csep"):
            name, colour, marker = STYLE[m]
            totals = np.stack([s.counts(dataset.name, "unsent", m, 0.02, v).sum(-1) for v in divisors], 1)
            coverage = 100 * totals[..., 1] / totals[..., 0]
            ours = m == "csep"
            ax.plot(bits, coverage.mean(0), color=colour, marker=marker, mec="white", mew=0.6, lw=2.1 if ours else 1.4,
                    ms=6 if ours else 5, label=name, clip_on=False)
            ax.fill_between(bits, coverage.min(0), coverage.max(0), color=colour, alpha=0.15, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(bits, bits)
        ax.minorticks_off()
        ax.set(xlabel="Payload (bits per 27 s)", ylim=(0, 60 if dataset is EILAT else 100))
        ax.set_title(dataset.name, fontweight="bold", pad=4)
    axes[0].set_ylabel("Coverage (%)")
    axes[0].legend(*[v[::-1] for v in axes[0].get_legend_handles_labels()], loc="upper left",
                   bbox_to_anchor=(-0.02, 1.04), handlelength=1.4, labelspacing=0.2)

    ax, width = axes[2], 0.2                                                     # (c) age of the held sonar
    for i, (m, (name, colour, _)) in enumerate(STYLE.items()):
        groups = np.stack([s.data[f"age|Eilat|{seed}|{m}"] for seed in SEEDS])
        share = np.mean(100 * groups[..., 1] / groups[..., 0], 0)
        ax.bar(np.arange(5) + (i - 1.5) * width, share, width * 0.92, color=colour, label=name)
        print(f"coverage by age, {name}:", np.round(share, 1))
    ax.set_xticks(range(5), ["<2", "2–5", "5–10", "10–13", "none"])
    ax.set(xlabel="Age of own sonar (s)", ylim=(0, 62))
    ax.set_title("Eilat, unsent", fontweight="bold", pad=4)
    ax.legend(loc="upper center", ncol=2, handlelength=0.9, columnspacing=0.8, labelspacing=0.2, handletextpad=0.4,
              bbox_to_anchor=(0.5, 1.05), fontsize=7)

    ax = axes[3]                                                                 # (d) obstacles in the blind zone
    for i, (m, (name, colour, _)) in enumerate(STYLE.items()):
        announced = s.rates("Eilat", "blind", m, 0.02)[2]
        ax.bar(i, announced, 0.72, color=colour)
        ax.text(i, announced + 1.2, f"{announced:.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(4), ["CSEP", "Sonar", "Local", "Cam."], fontsize=7)
    ax.set_ylim(0, 65)
    ax.set_title("Eilat, blind zone", fontweight="bold", pad=4)
    ax.set_ylabel("Obstacles announced (%)", labelpad=3)
    for ax, letter in zip(axes, "abcd"):
        ax.text(-0.02, 1.045, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")
    save(figure, folder, "fig6_apps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", type=Path, default=RESULTS / "summary.npz")
    parser.add_argument("--examples", type=Path, default=RESULTS / "examples.npz")
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = Summary(args.summary)
    risk_coverage(summary, args.out)
    applications(summary, args.out)
    if args.examples.exists():
        with np.load(args.examples) as examples:
            qualitative(examples, args.out)
            episode_maps(examples, args.out)
