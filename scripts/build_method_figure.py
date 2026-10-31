"""Validate research_01 metrics and plot deterministic step comparisons."""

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


def key(row):
    return (row["neuron_type"], float(row["noise_amplitude"]),
            float(row["dt_ms"]), row["method"])


def main():
    summaries = read_csv("summary.csv")
    runs = read_csv("runs.csv")
    assert len(summaries) == 72 and len(runs) == 720
    assert len({key(row) for row in summaries}) == 72
    for row in summaries:
        group = [run for run in runs if key(run) == key(row)]
        assert len(group) == 10 and {int(run["seed"]) for run in group} == set(range(100, 110))
        for field in ("spike_count", "voltage_rmse_mv", "ordinal_spike_time_rmse_ms",
                      "unmatched_spikes", "spike_count_error", "simulation_seconds"):
            values = [float(run[field]) for run in group]
            assert isclose(mean(values), float(row[field + "_mean"]), abs_tol=1e-12)
            assert isclose(stdev(values), float(row[field + "_std"]), abs_tol=1e-12)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.1), layout="constrained")
    methods = [("euler_maruyama", "Эйлер–Маруяма", "#24557c", "o"),
               ("heun", "Хойн", "#c16b22", "s")]
    for ax, kind in zip(axes.flat, ("RS", "IB", "CH", "FS")):
        for method, label, color, marker in methods:
            records = sorted((row for row in summaries if row["neuron_type"] == kind
                              and float(row["noise_amplitude"]) == 0 and row["method"] == method),
                             key=lambda row: float(row["dt_ms"]))
            assert len(records) == 3
            ax.plot([float(row["dt_ms"]) for row in records],
                    [float(row["ordinal_spike_time_rmse_ms_mean"]) for row in records],
                    color=color, marker=marker, markersize=5, linewidth=1.6, label=label)
        ax.set(title=kind, xlabel="Шаг интегрирования h, мс", ylabel="RMSE времени спайков, мс",
               xticks=[0.05, 0.1, 0.2], xticklabels=["0,05", "0,1", "0,2"], xlim=(0.04, 0.21))
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4))
        ax.grid(axis="y", alpha=0.25)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    output = ROOT / "docs/report/figures"
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(output / ("method_step_spike_error." + extension), dpi=220)
    plt.close(fig)
    print("Validated 72 summary groups against 720 runs; deterministic PNG/SVG figure saved.")


if __name__ == "__main__":
    main()
