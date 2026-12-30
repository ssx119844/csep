"""Tables 2, 4 and A1 of the paper, as LaTeX rows and as Markdown; --all adds the numbers quoted in the text.

    python paper/tables.py [--summary results/summary.npz] [--loss results/recorded_loss.json] [--out tables] [--all]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from summary import (CASE_NAMES, RESULTS, RISK_LEVELS, RUNS, SEEDS, Summary, coverage_difference, interpolated_payload,
                     rates)
from csep.config import DATASETS

YES, NO = r"\checkmark", "--"
NAMES = {"camera": "Camera only", "sonar": "Sonar only", "local": "Local evidence", "event_trees": "Event field, trees",
         "field_trees": "Event and range field, trees", "event_network": "Event field, trees and network",
         "csep": "CSEP"}
LEVELS = [f"{100 * a:g}%" for a in RISK_LEVELS]


def error_text(error, alpha=None):
    text = NO if error is None else f"{error:.2f}"
    return bold(text) if alpha is not None and error is not None and error > 100 * alpha else text


def percent(value):
    return f"{value:.1f}" if value > 0 else "0"


def bold(text):
    return rf"\textbf{{{text}}}"


def main_table(s):
    evidence = {"camera": (YES, NO, NO), "sonar": (NO, YES, YES), "local": (YES, YES, NO), "csep": (YES, YES, YES)}
    best = {r: max(round(s.rates(*r, m, 0.02)[1], 1) for m in evidence) for r in RUNS}
    for m, marks in evidence.items():
        row = [bold("CSEP (ours)") if m == "csep" else NAMES[m], *marks]
        for r in RUNS:
            error, coverage, _ = s.rates(*r, m, 0.02)
            row += [bold(percent(coverage)) if round(coverage, 1) == best[r] else percent(coverage), error_text(error)]
        yield row


def ablation_table(s):
    parts = {"local": (NO, NO, NO), "event_trees": (YES, NO, NO), "field_trees": (YES, YES, NO),
             "event_network": (YES, NO, YES), "csep": (YES, YES, YES)}
    for m, marks in parts.items():
        row = list(marks)
        for r in RUNS[:3]:
            error, coverage, _ = s.rates(*r, m, 0.02)
            row += [bold(percent(coverage)) if m == "csep" else percent(coverage), error_text(error)]
        yield row


def full_table(s, dataset):
    for d, case in RUNS:
        if d != dataset:
            continue
        yield [CASE_NAMES[case]]
        for m, name in NAMES.items():
            row = [name]
            for alpha in RISK_LEVELS:
                error, coverage, announced = s.rates(d, case, m, alpha)
                row += [error_text(error), percent(coverage), percent(announced)]
            yield row


def difference_table(s):
    pairs = (("sonar", "CSEP $-$ sonar only"), ("camera", "CSEP $-$ camera only"), ("local", "CSEP $-$ local evidence"),
             ("event_network", "Range field"), ("field_trees", "Network"))

    def signed(x):
        return "$" + f"{x:+.1f}".replace("+", "{+}").replace("-", "{-}") + "$"
    for d, case in RUNS:
        yield [f"{d}, {CASE_NAMES[case].lower()}"]
        for other, name in pairs:
            row = [name]
            for alpha in RISK_LEVELS:
                mean, low, high = coverage_difference(s.counts(d, case, "csep", alpha), s.counts(d, case, other, alpha))
                row.append(f"{signed(mean)} [{signed(low)}, {signed(high)}]")
            yield row


def threshold_table(s):
    for d, case in RUNS:
        for k in range(1 if case == "blind" else 4):
            totals = [np.stack([s.data[f"threshold|{d}|{case}|{seed}|{a}"][k] for seed in SEEDS]) for a in RISK_LEVELS]
            row = [d if k == 0 else "", CASE_NAMES[case] if k == 0 else "", f"{DATASETS[d].thresholds[k]:g}",
                   f"{100 * totals[0][0, 3] / totals[0][0, 0]:.0f}"]
            for alpha, t in zip(RISK_LEVELS, totals):
                error, coverage, _ = rates(t)
                row += [error_text(error, alpha), percent(coverage)]
            yield row


def outcome_table(s):
    for d, case in RUNS:
        for k in range(1 if case == "blind" else 4):
            t = np.stack([s.data[f"threshold|{d}|{case}|{seed}|0.02"][k] for seed in SEEDS])
            announced, clear = np.mean(100 * t[:, 4] / t[:, 3]), np.mean(100 * t[:, 5] / t[:, 3])
            yield [d if k == 0 else "", CASE_NAMES[case] if k == 0 else "", f"{DATASETS[d].thresholds[k]:g}",
                   f"{announced:.1f}", f"{clear:.1f}", f"{100 - announced - clear:.1f}"]


def site_table(s):
    site = s.data["site|SOVIS"]
    for case in ("blind", "unsent"):
        for name in np.unique(site):
            row = [CASE_NAMES[case] if name == "D" else "", str(name), str((site == name).sum())]
            for alpha in RISK_LEVELS:
                error, coverage, _ = rates(s.counts("SOVIS", case, "csep", alpha)[..., site == name].sum(-1))
                row += [error_text(error, alpha), percent(coverage)]
            yield row


def payload_table(s):
    for d in DATASETS:
        for divisor in (32, 16, 8, 4):
            for m in ("csep", "local"):
                row = [d, str(48 * DATASETS[d].sectors // divisor), NAMES[m]]
                for alpha in RISK_LEVELS:
                    error, coverage, _ = s.rates(d, "unsent", m, alpha, divisor)
                    row += [error_text(error), percent(coverage)]
                yield row


def loss_table(results):
    """results: one dict per seed, group -> loss and counts (scripts/recorded_loss.py)"""
    for group in results[0]:
        kind = group.split()[-1]
        name = "No loss" if group == "none" else f"{kind.capitalize()}, {group.split()[0].replace('-', '--')}"
        row = [name.replace("%", r"\%"), f"{100 * np.mean([r[group]['loss'] for r in results]):.0f}"]
        for alpha in RISK_LEVELS:
            c = np.array([r[group]["counts"][str(alpha)] for r in results])
            row += [error_text(np.mean(100 * c[:, 2] / c[:, 1]), alpha), percent(np.mean(100 * c[:, 1] / c[:, 0]))]
        yield row


def levels(*columns):
    return [f"{c} {level}" for level in LEVELS for c in columns]


def columns_by_case(runs):
    return [f"{c} {d} {CASE_NAMES[case]}" for d, case in runs for c in ("Cov.", "Err.")]


def markdown(header, rows):
    def clean(cell):
        for a, b in ((r"\checkmark", "✓"), (r"\%", "%"), ("$-$", "−"), ("{+}", "+"), ("{-}", "−"), ("$", "")):
            cell = cell.replace(a, b)
        return cell.replace(r"\textbf{", "**").replace("}", "**")
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for row in rows:
        cells = [f"*{row[0]}*"] + [""] * (len(header) - 1) if len(row) == 1 else [clean(c) for c in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def latex(header, rows):
    lines = []
    for i, row in enumerate(rows):
        if len(row) == 1:                                                        # group heading
            lines += [r"\midrule"] * (i > 0) + [rf"\multicolumn{{{len(header)}}}{{l}}{{\textit{{{row[0]}}}}} \\"]
        else:
            lines += [r"\midrule"] * (i > 0 and header[1] == "Case" and row[1] != "") + [" & ".join(row) + r" \\"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", type=Path, default=RESULTS / "summary.npz")
    parser.add_argument("--loss", type=Path, default=RESULTS / "recorded_loss.json")
    parser.add_argument("--out", type=Path, default=Path("tables"))
    parser.add_argument("--all", action="store_true", help="also the numbers quoted in the text")
    args = parser.parse_args()
    s, by_threshold = Summary(args.summary), ["Dataset", "Case", "d_k (m)"]
    tables = {
        "main": ("Table 2. Receivers at the test sites, alpha = 2%", ["Receiver", "Camera", "Sonar", "Propagation",
                                                                    *columns_by_case(RUNS)], main_table(s)),
        "ablation": ("Table 4. Ablation on Eilat, alpha = 2%", ["Event field", "Range field", "Network",
                                                               *columns_by_case(RUNS[:3])], ablation_table(s)),
        "all_Eilat": ("Table A1 with the ablations. All receivers, Eilat", ["Receiver", *levels("Err.", "Cov.", "Obst.")],
                      full_table(s, "Eilat")),
        "all_SOVIS": ("All receivers, SOVIS", ["Receiver", *levels("Err.", "Cov.", "Obst.")],
                      full_table(s, "SOVIS")),
        "differences": ("Differences in coverage with 95% intervals", ["Comparison", *LEVELS],
                        difference_table(s)),
        "thresholds": ("CSEP by range threshold", [*by_threshold, "Rate", *levels("Err.", "Cov.")],
                       threshold_table(s)),
        "sites": ("CSEP by SOVIS site", ["Case", "Site", "Episodes", *levels("Err.", "Cov.")], site_table(s)),
        "outcomes": ("What CSEP says about true obstacles, alpha = 2%",
                     [*by_threshold, "Obstacle", "Clear", "Unknown"], outcome_table(s)),
        "payload": ("Payload", ["Dataset", "Bits", "Receiver", *levels("Err.", "Cov.")], payload_table(s)),
    }
    if args.loss.exists():
        tables["loss"] = ("Packet losses", ["Links", "Loss", *levels("Err.", "Cov.")],
                          loss_table(json.loads(args.loss.read_text())))
    if not args.all:
        tables = {name: tables[name] for name in ("main", "ablation", "all_Eilat")}
    args.out.mkdir(parents=True, exist_ok=True)
    text = []
    for name, (title, header, rows) in tables.items():
        rows = list(rows)
        (args.out / f"{name}.tex").write_text(latex(header, rows), encoding="utf8", newline="\n")
        text.append(f"### {title}\n\n{markdown(header, rows)}\n")
    for d in DATASETS if args.all else ():
        for receiver in ("csep", "field_trees"):
            bits, coverage, needed = interpolated_payload(s, d, 0.02, receiver)
            against = "no tested payload reaches it" if needed is None else f"{needed:.0f} bits, interpolated"
            text.append(f"{d}, alpha = 2%: {receiver} certifies {coverage:.1f}% from {bits} bits; "
                        f"local evidence: {against}.\n")
    (args.out / "tables.md").write_text("\n".join(text), encoding="utf8", newline="\n")
    sys.stdout.reconfigure(encoding="utf8")                   # some Windows code pages lack the characters used here
    print("\n".join(text))
