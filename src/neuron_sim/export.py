"""CSV/JSON export shared by individual and ensemble experiments."""
import csv
from dataclasses import asdict
import json
from pathlib import Path
from .metrics import spike_metrics


def write_csv(path, rows, fields=None):
    rows = list(rows)
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def export_result(output, result, config, parameters, neuron_type, elapsed):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "trajectory.csv", ({"time_ms": s.time_ms, "v_mv": s.v_mv,
        "u": s.u, "current": s.current, "spike": int(s.spike)} for s in result.samples))
    write_csv(output / "spikes.csv", ({"spike_index": i, "time_ms": t}
        for i, t in enumerate(result.spike_times_ms, 1)), ["spike_index", "time_ms"])
    write_csv(output / "isi.csv", ({"interval_index": i, "isi_ms": b-a}
        for i, (a, b) in enumerate(zip(result.spike_times_ms, result.spike_times_ms[1:]), 1)),
        ["interval_index", "isi_ms"])
    write_json(output / "metadata.json", {"model": "original_izhikevich", "neuron_type": neuron_type,
        "method": config.method, "noise_amplitude": config.noise_amplitude,
        "noise_model": "additive_voltage_brownian", "noise_units": "mV/sqrt(ms)",
        "spike_detection": "step_endpoint", "config": asdict(config),
        "parameters": asdict(parameters), "simulation_seconds": elapsed, **spike_metrics(result)})
