"""Headless figure and CSV output for the examples."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_table(path, **types):
    with path.open(newline="", encoding="utf-8") as stream:
        return [
            dict(row, **{k: convert(row[k]) for k, convert in types.items()})
            for row in csv.DictReader(stream)
        ]


def save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(
            path.with_suffix(suffix), dpi=190, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
