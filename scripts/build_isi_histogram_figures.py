"""Build pooled ISI histograms for section 3.2 from saved research_01 data."""

from collections import defaultdict
import csv
import json
from math import ceil, isclose
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
if "calibre" in sys.executable.lower():
    sys.path.append(str(ROOT / ".venv/Lib/site-packages"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_csv(name):
    with (ROOT / "results/research_01" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def selected(row):
    return row["method"] == "euler_maruyama" and float(row["dt_ms"]) == 0.05


def key(row):
    return row["neuron_type"], float(row["noise_amplitude"]), int(row["seed"])


def validated_intervals():
    experiment = json.loads((ROOT / "results/research_01/experiment.json").read_text(encoding="utf-8"))
    assert experiment["seeds"] == list(range(100, 110)) and experiment["repeats"] == 10
    assert experiment["noises"] == [0, 1, 3] and min(experiment["steps_ms"]) == 0.05
    assert experiment["duration_ms"] == 500
    expected = {(kind, float(sigma), seed) for kind in ("RS", "IB", "CH", "FS")
                for sigma in (0, 1, 3) for seed in range(100, 110)}
    runs = [row for row in read_csv("runs.csv") if selected(row)]
    assert len(runs) == 120 and {key(row) for row in runs} == expected
    intervals, spikes = defaultdict(list), defaultdict(list)
    for row in read_csv("isi.csv"):
        if selected(row):
            intervals[key(row)].append((int(row["interval_index"]), float(row["isi_ms"])))
    for row in read_csv("spikes.csv"):
        if selected(row):
            spikes[key(row)].append((int(row["spike_index"]), float(row["time_ms"])))
    assert set(intervals) == set(spikes) == expected
    values_by_run = {}
    for run in runs:
        records = sorted(intervals[key(run)])
        assert [index for index, _ in records] == list(range(1, int(run["isi_count"]) + 1))
        times = [time for _, time in sorted(spikes[key(run)])]
        assert len(times) == int(run["spike_count"])
        values = [value for _, value in records]
        assert len(values) == len(times) - 1
        assert all(value > 0 and isclose(value, b - a, abs_tol=1e-10)
                   for value, (a, b) in zip(values, zip(times, times[1:])))
        assert isclose(mean(values), float(run["isi_mean_ms"]), abs_tol=1e-10)
        assert isclose(stdev(values), float(run["isi_std_ms"]), abs_tol=1e-10)
        assert isclose(stdev(values) / mean(values), float(run["isi_cv"]), abs_tol=1e-10)
        values_by_run[key(run)] = values
    summaries = [row for row in read_csv("summary.csv") if selected(row)]
    assert len(summaries) == 12
    for summary in summaries:
        group = [values_by_run[(summary["neuron_type"], float(summary["noise_amplitude"]), seed)]
                 for seed in range(100, 110)]
        assert isclose(mean(map(mean, group)), float(summary["isi_mean_ms_mean"]), abs_tol=1e-10)
        assert isclose(mean(stdev(values) / mean(values) for values in group),
                       float(summary["isi_cv_mean"]), abs_tol=1e-10)
    pooled = {(kind, float(sigma)): [value for seed in range(100, 110)
                                    for value in values_by_run[(kind, float(sigma), seed)]]
              for kind in ("RS", "IB", "CH", "FS") for sigma in (0, 1, 3)}
    print(f"Validated {sum(map(len, pooled.values()))} ISIs against spikes and 120 run metrics.")
    return pooled


def main():
    pooled = validated_intervals()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    output = ROOT / "docs/report/figures"
    output.mkdir(parents=True, exist_ok=True)
    for kinds, name in ((("RS", "FS"), "isi_rs_fs"), (("IB", "CH"), "isi_ib_ch")):
        fig, axes = plt.subplots(2, 3, sharex="row", sharey="row",
                                 figsize=(8.4, 4.8), layout="constrained")
        for row, kind in enumerate(kinds):
            maximum = max(value for sigma in (0, 1, 3) for value in pooled[(kind, float(sigma))])
            right = ceil(maximum / 5) * 5
            bins = np.linspace(0, right, 21)
            for col, sigma in enumerate((0, 1, 3)):
                ax = axes[row, col]
                values = pooled[(kind, float(sigma))]
                # Remove serialization roundoff at bin boundaries (the event grid is 0.05 ms).
                counts, _, _ = ax.hist(np.round(values, 10), bins=bins, color="#24557c",
                                       edgecolor="white", linewidth=0.5)
                assert int(sum(counts)) == len(values)
                ax.set_xlim(0, right)
                ax.set_title(f"{kind}, σ = {sigma}; n = {len(values)}", fontsize=10)
                ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4, integer=True))
                ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4, integer=True))
                ax.set_xlabel("Межспайковый интервал, мс", fontsize=9)
                ax.grid(axis="y", alpha=0.2)
                ax.set_axisbelow(True)
                if col == 0:
                    ax.set_ylabel("Число интервалов")
        for extension in ("png", "svg"):
            fig.savefig(output / (name + "." + extension), dpi=220)
        plt.close(fig)
    print("Two pooled ISI histogram figures saved as PNG/SVG; 20 common bins per regime.")


if __name__ == "__main__":
    main()
