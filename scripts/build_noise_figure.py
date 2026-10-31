"""Build the chapter 3 noise figure from validated research_01 CSV data."""

import csv
from math import isclose
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
if "calibre" in sys.executable.lower():
    sys.path.append(str(ROOT / ".venv/Lib/site-packages"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(name):
    with (ROOT / "results/research_01" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def selected(row):
    return row["method"] == "euler_maruyama" and float(row["dt_ms"]) == 0.05


def main():
    summaries = [row for row in read_csv("summary.csv") if selected(row)]
    runs = [row for row in read_csv("runs.csv") if selected(row)]
    assert len(summaries) == 12 and len(runs) == 120
    for row in summaries:
        group = [run for run in runs if run["neuron_type"] == row["neuron_type"]
                 and run["noise_amplitude"] == row["noise_amplitude"]]
        assert len(group) == 10 and {int(run["seed"]) for run in group} == set(range(100, 110))
        for field in ("spike_count", "isi_mean_ms", "first_spike_ms", "isi_cv"):
            values = [float(run[field]) for run in group]
            assert isclose(mean(values), float(row[field + "_mean"]), abs_tol=1e-12)
            assert isclose(stdev(values), float(row[field + "_std"]), abs_tol=1e-12)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 4.8), layout="constrained")
    for ax, kind in zip(axes.flat, ("RS", "IB", "CH", "FS")):
        records = sorted((row for row in summaries if row["neuron_type"] == kind),
                         key=lambda row: float(row["noise_amplitude"]))
        ax.errorbar([float(row["noise_amplitude"]) for row in records],
                    [float(row["spike_count_mean"]) for row in records],
                    yerr=[float(row["spike_count_std"]) for row in records],
                    color="#24557c", marker="o", markersize=5, linewidth=1.6,
                    capsize=4, elinewidth=1.2)
        ax.set(title=kind, xlabel="Амплитуда шума σ, мВ/√мс",
               ylabel="Среднее число спайков", xticks=[0, 1, 3], xlim=(-0.2, 3.2))
        ax.grid(axis="y", alpha=0.25)
        ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4))
    output = ROOT / "docs/report/figures"
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(output / ("noise_spike_count." + extension), dpi=220)
    plt.close(fig)
    print("Validated 12 summary groups against 120 runs; PNG/SVG figure saved.")


if __name__ == "__main__":
    main()
