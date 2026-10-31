"""Spike statistics and paired numerical errors relative to a fine solution."""

from math import sqrt
from statistics import mean, stdev

from .simulation import SimulationResult


def average(values):
    return mean(values) if values else None


def deviation(values):
    return stdev(values) if len(values) >= 2 else None


def spike_metrics(result: SimulationResult) -> dict:
    times = result.spike_times_ms
    isi = [b - a for a, b in zip(times, times[1:])]
    isi_mean = average(isi)
    isi_std = deviation(isi)
    return {
        "spike_count": len(times),
        "rate_hz": len(times) * 1000 / result.samples[-1].time_ms,
        "first_spike_ms": times[0] if times else None,
        "isi_count": len(isi),
        "isi_mean_ms": isi_mean,
        "isi_std_ms": isi_std,
        "isi_cv": isi_std / isi_mean if isi_std is not None and isi_mean else None,
    }


def numerical_error(result: SimulationResult, reference: SimulationResult) -> dict:
    # Grid matching uses rounded times solely to absorb binary floating errors.
    lookup = {round(s.time_ms, 9): s for s in reference.samples}
    squared_v, squared_u = [], []
    for sample in result.samples:
        ref = lookup.get(round(sample.time_ms, 9))
        if ref is None:
            raise ValueError("Reference must include every evaluated sample time.")
        squared_v.append((sample.v_mv - ref.v_mv) ** 2)
        squared_u.append((sample.u - ref.u) ** 2)
    matched = min(len(result.spike_times_ms), len(reference.spike_times_ms))
    differences = [a - b for a, b in zip(result.spike_times_ms, reference.spike_times_ms)]
    return {
        "voltage_rmse_mv": sqrt(mean(squared_v)),
        "recovery_rmse": sqrt(mean(squared_u)),
        "spike_count_error": len(result.spike_times_ms) - len(reference.spike_times_ms),
        "matched_spikes": matched,
        "unmatched_spikes": abs(len(result.spike_times_ms) - len(reference.spike_times_ms)),
        "ordinal_spike_time_rmse_ms": sqrt(mean([d*d for d in differences])) if matched else None,
    }
