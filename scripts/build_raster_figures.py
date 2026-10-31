"""Build section 3.2 spike rasters from the validated research_01 event table."""

from collections import defaultdict
import csv
import json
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


def key(row):
    return row["neuron_type"], float(row["noise_amplitude"]), int(row["seed"])


def validated_events():
    experiment = json.loads((ROOT / "results/research_01/experiment.json").read_text(encoding="utf-8"))
    assert experiment["duration_ms"] == 500 and experiment["current_start_ms"] == 100
    assert experiment["current"] == 10 and experiment["repeats"] == 10
    assert experiment["seeds"] == list(range(100, 110))
    assert experiment["noises"] == [0, 1, 3] and min(experiment["steps_ms"]) == 0.05
    runs = [row for row in read_csv("runs.csv") if selected(row)]
    summaries = [row for row in read_csv("summary.csv") if selected(row)]
    expected = {(kind, float(sigma), seed) for kind in ("RS", "IB", "CH", "FS")
                for sigma in (0, 1, 3) for seed in range(100, 110)}
    assert len(runs) == 120 and {key(row) for row in runs} == expected
    assert len(summaries) == 12
    events = defaultdict(list)
    for row in read_csv("spikes.csv"):
        if selected(row):
            events[key(row)].append((int(row["spike_index"]), float(row["time_ms"])))
    assert set(events) <= expected
    times = {}
    for run in runs:
        records = sorted(events[key(run)])
        assert [index for index, _ in records] == list(range(1, int(run["spike_count"]) + 1))
        series = [time for _, time in records]
        assert all(0 <= time <= 500 for time in series)
        assert all(a < b for a, b in zip(series, series[1:]))
        if series:
            assert isclose(series[0], float(run["first_spike_ms"]), abs_tol=1e-10)
        times[key(run)] = series
    for summary in summaries:
        group = [times[(summary["neuron_type"], float(summary["noise_amplitude"]), seed)]
                 for seed in range(100, 110)]
        counts = [len(series) for series in group]
        assert isclose(mean(counts), float(summary["spike_count_mean"]), abs_tol=1e-10)
        assert isclose(stdev(counts), float(summary["spike_count_std"]), abs_tol=1e-10)
        if float(summary["noise_amplitude"]) == 0:
            assert all(series == group[0] for series in group)
    print(f"Validated 120 runs, 12 summary groups and {sum(map(len, times.values()))} spikes.")
    return times


def main():
    times = validated_events()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    output = ROOT / "docs/report/figures"
    output.mkdir(parents=True, exist_ok=True)
    for kinds, name in ((("RS", "FS"), "raster_rs_fs"), (("IB", "CH"), "raster_ib_ch")):
        fig, axes = plt.subplots(2, 3, sharex=True, sharey=True,
                                 figsize=(8.4, 4.6), layout="constrained")
        for row, kind in enumerate(kinds):
            for col, sigma in enumerate((0, 1, 3)):
                ax = axes[row, col]
                ax.eventplot([times[(kind, float(sigma), seed)] for seed in range(100, 110)],
                             lineoffsets=list(range(1, 11)), linelengths=0.7,
                             linewidths=0.7, colors="#24557c")
                ax.axvline(100, color="#777777", linestyle="--", linewidth=0.8)
                ax.set(title=f"{kind}, σ = {sigma}", xlim=(0, 500), ylim=(0.3, 10.7),
                       xticks=[0, 100, 300, 500], yticks=[1, 5, 10])
                ax.grid(axis="x", alpha=0.15)
                if col == 0:
                    ax.set_ylabel("Номер повтора")
                if row == 1:
                    ax.set_xlabel("Время, мс")
        for extension in ("png", "svg"):
            fig.savefig(output / (name + "." + extension), dpi=220)
        plt.close(fig)
    print("Two spike raster figures saved as PNG/SVG.")


if __name__ == "__main__":
    main()
