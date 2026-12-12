"""Regenerate the release figures from per-trial records and recorded trajectories."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "evidence"
FIGURES = ROOT / "figures"
STYLE = Path(__file__).with_name("paper.mplstyle")
BLUE, RED, BLACK = "#006799", "#a24616", "#252525"
SEEDS = ("990011", "990023", "990037")
SEED_STYLES = (("o", "-", BLUE), ("s", "--", RED), ("^", "-.", BLACK))


def records(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def export(fig, stem, png=False, article=False):
    for ax, letter in zip(fig.axes, "abcd"):
        ax.annotate(f"({letter})", (0, 1), xycoords="axes fraction",
                    xytext=(0, 5), textcoords="offset points", fontweight="bold")
    if article:
        target = ROOT / "paper/figures" / stem.with_suffix(".pdf").name
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, backend="pgf")
        plt.close(fig)
        return
    stem.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    if png:
        fig.savefig(stem.with_suffix(".png"))
    plt.close(fig)


def hold(article=False):
    fig, (ax, counts_ax) = plt.subplots(1, 2, figsize=(7.1, 2.55),
                                        gridspec_kw={"width_ratios": [1.45, 1]})
    fig.subplots_adjust(left=.095, right=.98, bottom=.21, top=.80, wspace=.72)
    with np.load(DATA / "replay_examples/x.npz") as trace:
        for arm, label, style, color in (("reset", "Brief-hold reset", "--", RED),
                                         ("dwell", "Sustained hold", "-", BLUE)):
            error = trace["error_" + arm]
            entry = np.flatnonzero(error < .1)[0]
            after = error[entry:]
            ax.plot(np.arange(len(after)) / 60, after, style, color=color, label=label)
    ax.axhline(.1, color=BLACK, ls=":", lw=.8)
    ax.set(xlabel="Time since first entry (s)", ylabel="Orientation error (rad)",
           xlim=(0, 9), ylim=(0, .24), xticks=[0, 2, 4, 6, 8])
    ax.legend(loc="lower center", bbox_to_anchor=(.60, 1.045), ncol=2)

    rows = records("x_confirmation.csv")
    outcomes = {arm: {(r["bank"], r["slot"]): int(r["final301"]) for r in rows
                      if r["backend"] == "cuda0" and r["arm"] == arm}
                for arm in ("reset", "dwell")}
    assert outcomes["reset"].keys() == outcomes["dwell"].keys()
    pairs = [(a, outcomes["dwell"][k]) for k, a in outcomes["reset"].items()]
    counts = [pairs.count(pair) for pair in ((1, 1), (0, 1), (1, 0), (0, 0))]
    y = np.arange(4)
    counts_ax.barh(y, counts, height=.42, color="0.43")
    for i, value in enumerate(counts):
        counts_ax.text(value + 4, i, str(value), va="center", fontsize=7.5)
    counts_ax.set(yticks=y, yticklabels=["Both", "Sustained only", "Reset only", "Neither"],
                  xlim=(0, 177), xticks=[0, 50, 100, 150], xlabel="Paired starts (n = 192)")
    counts_ax.invert_yaxis()
    export(fig, FIGURES / "readme/learning-to-hold", article=article)


def seed_comparison(ax, values):
    for seed, (marker, style, color) in zip(SEEDS, SEED_STYLES):
        ax.plot([0, 1], values[seed], ls=style, marker=marker, color=color,
                markerfacecolor="white", label=seed)
    ax.set(xticks=[0, 1], xticklabels=["Original", "Slip cost"], xlim=(-.22, 1.22))
    ax.legend(title="Training seed", title_fontsize=7, loc="lower left",
              bbox_to_anchor=(0, 1.11), ncol=1, labelspacing=.15)


def slip(article=False):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 3.05))
    fig.subplots_adjust(left=.082, right=.98, bottom=.20, top=.70, wspace=.62)
    rows = [r for r in records("z_drop_cost.csv")
            if r["cohort"] == "fresh" and r["seconds"] == "25"]
    for field, label, color, marker, style in (("drop", "Drop", RED, "o", "--"),
                                               ("supported45", "Supported ≥45°", BLUE, "s", "-")):
        counts = [sum(int(r[field]) for r in rows if r["cost"] == cost) for cost in ("100","200")]
        a.plot([100, 200], counts, marker=marker, ls=style, color=color, label=label)
        for x, value in zip((100, 200), counts):
            a.annotate(str(value), (x, value), xytext=(0, 5), textcoords="offset points",
                       ha="center", fontsize=7)
    a.set(xlabel="Drop cost", ylabel="Trials (of 576)", xticks=[100, 200],
          xlim=(81, 219), ylim=(0, 440))
    a.legend(loc="lower left", bbox_to_anchor=(0, 1.11))

    rows = records("z_late_loss_pairs.csv")
    for i, cohort in enumerate(("original", "fresh")):
        delta = np.array([float(r["loss_excursion_mm"]) - float(r["control_excursion_mm"])
                          for r in rows if r["cohort"] == cohort and float(r["seconds_before_loss"]) == .5])
        x = i + np.random.default_rng(i).uniform(-.12, .12, len(delta))
        b.scatter(x, delta, marker="o", s=8, facecolor="none", edgecolor=".35", linewidth=.55)
        b.hlines(np.median(delta), i-.24, i+.24, color=BLACK, lw=1.6)
    b.axhline(0, color=".4", ls=":", lw=.75)
    b.set(ylabel="Paired displacement difference (mm)", ylim=(-17, 42),
          xlim=(-.45, 1.45), xticks=[0, 1], xticklabels=["Original\n(n = 32)", "Fresh\n(n = 29)"])
    rows = records("z_fresh_endpoints.csv")
    values = {seed: [int(next(r["supported360_retained"] for r in rows
                              if r["arm"] == arm and r["seed"] == seed))
                     for arm in ("baseline", "slip")] for seed in SEEDS}
    seed_comparison(c, values)
    c.set(ylabel="Retained full turns (of 192)", ylim=(-5, 146), yticks=[0, 40, 80, 120])
    export(fig, FIGURES / "readme/outward-slip", article=article)


def z_outcomes():
    rows = [r for r in records("z_trials.csv") if r["cohort"] == "fresh" and r["horizon"] == "25"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.05), gridspec_kw={"width_ratios":[1.6,1]})
    fig.subplots_adjust(left=.085, right=.98, bottom=.20, top=.70, wspace=.36)
    fields = ["retained", "supported45", "repeated", "joint"]
    values = {seed: [] for seed in SEEDS}
    for j, (arm, label, hatch) in enumerate((("baseline", "Original", "///"), ("slip", "Slip cost", None))):
        group = [r for r in rows if r["arm"] == arm]
        percents = [100 * np.mean([int(r[key]) for r in group]) for key in fields]
        a.bar(np.arange(4) + (j-.5)*.36, percents, .36, label=label, hatch=hatch,
              color="white" if j==0 else BLUE, edgecolor=BLACK, linewidth=.65)
        for seed in SEEDS:
            values[seed].append(100*np.mean([int(r["joint"]) for r in group if r["seed"]==seed]))
    a.set(xticks=range(4), xticklabels=["Retained", "Supported\n≥45°", "Repeated\nexchange", "Joint"],
          ylabel="Trials (%)", ylim=(0, 100))
    a.legend(loc="lower left", bbox_to_anchor=(0, 1.11), ncol=2)
    seed_comparison(b, values)
    b.set(ylabel="Joint endpoint (%)", ylim=(0, 100))
    export(fig, FIGURES / "z_outcomes", png=True)


def reversal():
    table = records("reversal_trials.csv")
    labels = {(int(r["seed"]), int(r["slot"])): r["outcome"] for r in table}
    batches = []
    groups = []
    for path in sorted((DATA / "reversal_traces").glob("*.npz")):
        with np.load(path) as archive:
            z = dict(archive)
        if batches:
            for key in ("frame", "dt", "lo", "hi", "names"):
                np.testing.assert_array_equal(z[key], batches[0][key])
        batches.append(z)
        groups.extend(labels[int(path.stem), slot] for slot in z["slot"])
    assert len(groups) == len(labels) == 256
    time = (batches[0]["frame"] - 720) * float(batches[0]["dt"])
    error = np.concatenate([z["error"] for z in batches], axis=1)
    velocity = np.concatenate([z["omega_y"] for z in batches], axis=1)
    outcomes = np.array(groups)
    np.testing.assert_array_equal((error[-16:] < .1).all(axis=0), outcomes == "Held to the end")
    occupancy = {}
    for field in ("actual", "target"):
        counts = [np.sum(np.minimum(z[field]-z["lo"], z["hi"]-z[field]) <= np.deg2rad(1), axis=2)
                  for z in batches]
        occupancy[field] = np.concatenate(counts, axis=1)

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.8))
    fig.subplots_adjust(left=.10, right=.985, bottom=.10, top=.87, wspace=.32, hspace=.43)
    a, b, c, d = axes.ravel()
    styles = (("Held to the end", BLUE, "-"), ("Never entered", RED, "--"),
              ("Entered, then exited", BLACK, "-."))
    handles = []
    for name, color, style in styles:
        selected = outcomes == name
        for ax, signal in ((a, error), (b, velocity)):
            low, median, high = np.quantile(signal[:, selected], [.25,.5,.75],axis=1)
            ax.fill_between(time, low, high, color=color, alpha=.12, lw=0)
            ax.plot(time, median, ls=style, color=color)
        d.plot(time, occupancy["actual"][:,selected].mean(axis=1), ls=style, color=color)
        d.plot(time[::20], occupancy["target"][::20,selected].mean(axis=1), "o", mec=color,
               mfc="white", ms=2.7, mew=.7)
        handles.append(Line2D([], [], color=color, ls=style, label=f"{name} (n = {selected.sum()})"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(.53,.994))
    post = time > 0
    for column in error[post][:,outcomes == "Entered, then exited"].T:
        c.plot(time[post], column, color=BLACK, lw=.65, alpha=.75)
        inside = column < .1
        c.plot(time[post][inside], column[inside], ".", color=BLACK, ms=2.8)
    for ax in axes.ravel():
        ax.set(xlim=(time[0],time[-1]), xticks=range(-1,7))
        ax.axvline(0, color=".45", ls=":", lw=.65)
    for ax in (a,c):
        ax.axhline(.1,color=".35",ls=":",lw=.75)
        ax.set_ylabel("Orientation error (rad)")
    b.set_ylabel("World-Y angular velocity (rad/s)")
    c.set(xlim=(0,time[-1]), ylim=(0,.27), xticks=range(7))
    for ax in (c,d):
        ax.set_xlabel("Time from final command (s)")
    d.set_ylabel("Joints within 1° of limit (of 16)")
    d.set_ylim(bottom=0,top=4.1)
    d.legend(handles=[Line2D([],[],color=BLACK,label="Measured"),
                      Line2D([],[],ls="none",marker="o",mec=BLACK,mfc="white",label="Commanded")],
             loc="upper right", fontsize=6.5)
    export(fig, FIGURES / "reversal_failure", png=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--article", action="store_true", help="Typeset the report figures with pdfLaTeX and PGF")
    args = parser.parse_args()
    with plt.style.context(STYLE):
        if args.article:
            plt.rcParams.update({
                "font.family": "serif", "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
                "pgf.preamble": r"\DeclareUnicodeCharacter{2265}{\ensuremath{\geq}}"
                                r"\DeclareUnicodeCharacter{00B0}{\ensuremath{^{\circ}}}",
            })
        hold(article=args.article)
        slip(article=args.article)
        if not args.article:
            reversal()
            z_outcomes()
