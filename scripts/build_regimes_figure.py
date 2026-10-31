"""Build the section 3.1 regime comparison from saved deterministic runs."""

import csv
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if "calibre" in sys.executable.lower():
    sys.path.append(str(ROOT / ".venv/Lib/site-packages"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_regime(kind):
    source = ROOT / "results/research_01/regimes" / kind
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    config = metadata["config"]
    assert metadata["neuron_type"] == kind
    assert metadata["method"] == config["method"] == "heun"
    assert metadata["noise_amplitude"] == config["noise_amplitude"] == 0
    assert config["dt_ms"] == 0.05 and config["duration_ms"] == 500
    assert config["current"] == 10 and config["current_start_ms"] == 100
    assert config["initial_v"] == -65 and config["initial_u"] is None
    with (source / "trajectory.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (source / "spikes.csv").open(encoding="utf-8", newline="") as stream:
        spikes = list(csv.DictReader(stream))
    times = [float(row["time_ms"]) for row in rows]
    spike_times = [float(row["time_ms"]) for row in rows if int(row["spike"])]
    assert len(rows) == 10001
    assert isclose(times[0], 0) and isclose(times[-1], config["duration_ms"])
    assert all(isclose(b - a, config["dt_ms"], abs_tol=1e-10)
               for a, b in zip(times, times[1:]))
    assert len(spike_times) == len(spikes) == metadata["spike_count"]
    assert all(isclose(time, float(row["time_ms"]), abs_tol=1e-10)
               for time, row in zip(spike_times, spikes))
    assert all(float(row["current"]) == (0 if time < 100 else 10)
               for time, row in zip(times, rows))
    assert isclose(float(rows[0]["u"]), metadata["parameters"]["b"] * config["initial_v"])
    threshold = metadata["parameters"]["threshold"]
    assert threshold == 30
    voltage = [threshold if int(row["spike"]) else float(row["v_mv"]) for row in rows]
    print(f"Validated {kind}: {len(rows)} states, {len(spikes)} spikes.")
    return times, voltage


def main():
    kinds = ("RS", "IB", "CH", "FS")
    trajectories = [read_regime(kind) for kind in kinds]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(4, 1, sharex=True, sharey=True,
                             figsize=(8.4, 6.8), layout="constrained")
    titles = ("RS: регулярные спайки с адаптацией", "IB: начальная пачка спайков",
              "CH: повторяющиеся пачки спайков", "FS: частые разряды")
    for ax, (times, voltage), title in zip(axes, trajectories, titles):
        ax.plot(times, voltage, color="#24557c", linewidth=0.8)
        ax.axvline(100, color="#777777", linestyle="--", linewidth=0.8)
        ax.set(ylabel="Потенциал v, мВ", xlim=(0, 500),
               ylim=(-80, 40), yticks=[-65, 0, 30])
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Время, мс")
    output = ROOT / "docs/report/figures"
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(output / ("deterministic_regimes." + extension), dpi=220)
    plt.close(fig)
    print("Deterministic regime comparison saved as PNG/SVG.")


if __name__ == "__main__":
    main()
