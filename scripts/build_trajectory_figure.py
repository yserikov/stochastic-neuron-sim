"""Build the section 2.4 RS trajectory figure from saved research data."""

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


def main():
    source = ROOT / "results/research_01/examples/RS_sigma3_euler_maruyama"
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    config = metadata["config"]
    assert metadata["neuron_type"] == "RS"
    assert config["method"] == "euler_maruyama"
    assert config["noise_amplitude"] == 3 and config["dt_ms"] == 0.05
    assert config["seed"] == 100
    with (source / "trajectory.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (source / "spikes.csv").open(encoding="utf-8", newline="") as stream:
        spikes = list(csv.DictReader(stream))
    times = [float(row["time_ms"]) for row in rows]
    spike_times = [float(row["time_ms"]) for row in rows if int(row["spike"])]
    assert len(spike_times) == metadata["spike_count"] == len(spikes)
    assert all(isclose(time, float(row["time_ms"]), abs_tol=1e-10)
               for time, row in zip(spike_times, spikes))
    assert isclose(times[0], 0) and isclose(times[-1], config["duration_ms"])
    assert all(isclose(b - a, config["dt_ms"], abs_tol=1e-10)
               for a, b in zip(times, times[1:]))
    assert all(float(row["current"]) ==
               (config["current"] if float(row["time_ms"]) >= config["current_start_ms"] else 0)
               for row in rows)
    threshold = metadata["parameters"]["threshold"]
    voltage = [threshold if int(row["spike"]) else float(row["v_mv"]) for row in rows]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.4, 6.2),
                             height_ratios=(2, 1.4, 0.9), layout="constrained")
    axes[0].plot(times, voltage, color="#24557c", linewidth=0.8)
    axes[0].set(ylabel="Потенциал v, мВ", yticks=[-80, -40, 0, 30])
    axes[1].plot(times, [float(row["u"]) for row in rows],
                 color="#24557c", linewidth=0.9)
    axes[1].set_ylabel("Восстановление u,\nмодельные ед.")
    axes[2].step([0, config["current_start_ms"], config["duration_ms"]],
                 [0, config["current"], config["current"]], where="post",
                 color="#24557c", linewidth=1.5)
    axes[2].set(ylabel="Ток I,\nмодельные ед.", xlabel="Время, мс",
                yticks=[0, config["current"]], ylim=(-1, config["current"] + 2))
    for ax in axes:
        ax.axvline(config["current_start_ms"], color="#777777",
                   linestyle="--", linewidth=0.8)
        ax.set_xlim(0, config["duration_ms"])
        ax.grid(alpha=0.2)
    output = ROOT / "docs/report/figures"
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(output / ("rs_trajectory." + extension), dpi=220)
    plt.close(fig)
    print(f"Validated {len(rows)} saved states and {len(spike_times)} spikes; PNG/SVG saved.")


if __name__ == "__main__":
    main()
