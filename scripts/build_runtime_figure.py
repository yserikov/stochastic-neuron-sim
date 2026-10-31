"""Build two section 3.3 runtime comparisons from validated saved timings."""

import csv
import json
from math import ceil, floor, isclose, isfinite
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
    return row["neuron_type"], float(row["noise_amplitude"]), float(row["dt_ms"]), row["method"]


def validated_timings():
    experiment = json.loads((ROOT / "results/research_01/experiment.json").read_text(encoding="utf-8"))
    assert experiment["duration_ms"] == 500 and experiment["repeats"] == 10
    assert experiment["seeds"] == list(range(100, 110))
    assert experiment["steps_ms"] == [0.2, 0.1, 0.05]
    assert experiment["noises"] == [0, 1, 3]
    assert experiment["methods"] == ["euler_maruyama", "heun"]
    assert experiment["neurons"] == ["RS", "IB", "CH", "FS"]
    summaries = read_csv("summary.csv")
    runs = read_csv("runs.csv")
    expected = {(kind, float(sigma), step, method) for kind in ("RS", "IB", "CH", "FS")
                for sigma in (0, 1, 3)
                for step in (0.05, 0.1, 0.2) for method in ("euler_maruyama", "heun")}
    assert len(summaries) == 72 and {key(row) for row in summaries} == expected
    assert len(runs) == 720 and {key(row) for row in runs} == expected
    for summary in summaries:
        group = [row for row in runs if key(row) == key(summary)]
        assert len(group) == 10 and {int(row["seed"]) for row in group} == set(range(100, 110))
        values = [float(row["simulation_seconds"]) for row in group]
        assert all(isfinite(value) and value > 0 for value in values)
        assert int(summary["simulation_seconds_n"]) == int(summary["trials"]) == 10
        assert isclose(mean(values), float(summary["simulation_seconds_mean"]), abs_tol=1e-12)
        assert isclose(stdev(values), float(summary["simulation_seconds_std"]), abs_tol=1e-12)
    print("Validated 72 timing summaries against 720 saved runs across four regimes.")
    return summaries


def main():
    summaries = validated_timings()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    methods = (("euler_maruyama", "Эйлер–Маруяма", "#24557c", "o"),
               ("heun", "Хойн", "#c16b22", "s"))
    lower = min(0, min(1000 * (float(row["simulation_seconds_mean"]) -
                               float(row["simulation_seconds_std"])) for row in summaries))
    upper = max(1000 * (float(row["simulation_seconds_mean"]) +
                        float(row["simulation_seconds_std"])) for row in summaries)
    limits = (10 * floor(lower / 10), 10 * ceil(upper / 10))
    output = ROOT / "docs/report/figures"
    output.mkdir(parents=True, exist_ok=True)
    for kinds, name in ((("RS", "FS"), "runtime_rs_fs"), (("IB", "CH"), "runtime_ib_ch")):
        fig, axes = plt.subplots(2, 3, sharex=True, sharey=True,
                                 figsize=(8.4, 5.5), layout="constrained")
        for row_index, kind in enumerate(kinds):
            for col, sigma in enumerate((0, 1, 3)):
                ax = axes[row_index, col]
                for method, label, color, marker in methods:
                    records = sorted((row for row in summaries if row["neuron_type"] == kind
                                      and float(row["noise_amplitude"]) == sigma
                                      and row["method"] == method),
                                     key=lambda row: float(row["dt_ms"]))
                    assert len(records) == 3
                    ax.errorbar([float(row["dt_ms"]) for row in records],
                                [1000 * float(row["simulation_seconds_mean"]) for row in records],
                                yerr=[1000 * float(row["simulation_seconds_std"]) for row in records],
                                label=label, color=color, marker=marker, markersize=4,
                                linewidth=1.5, elinewidth=1, capsize=3)
                ax.set(title=f"{kind}, σ = {sigma}", xticks=[0.05, 0.1, 0.2],
                       xticklabels=["0,05", "0,1", "0,2"], xlim=(0.035, 0.215), ylim=limits)
                if row_index == 1:
                    ax.set_xlabel("Шаг интегрирования h, мс", fontsize=9)
                if col == 0:
                    ax.set_ylabel("Время выполнения, мс")
                ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4, integer=True))
                ax.axhline(0, color="#888888", linewidth=0.7)
                ax.grid(axis="y", alpha=0.25)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
                   ncol=2, frameon=False)
        for extension in ("png", "svg"):
            fig.savefig(output / (name + "." + extension), dpi=220)
        plt.close(fig)
    print(f"Two mean runtime and sample SD figures saved as PNG/SVG; common y limits: {limits} ms.")


if __name__ == "__main__":
    main()
