"""Check reference step sensitivity on Brownian-bridge-refined original paths."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from collections import defaultdict
from statistics import mean
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neuron_sim import PRESETS, SimulationConfig, simulate
from neuron_sim.export import write_csv, write_json
from neuron_sim.metrics import numerical_error
from neuron_sim.noise import BrownianPath


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    meta = json.loads((args.experiment / "experiment.json").read_text(encoding="utf-8"))
    rows = []
    for kind in meta["neurons"]:
        for sigma in meta["noises"]:
            for seed in meta["seeds"]:
                config = SimulationConfig(duration_ms=meta["duration_ms"], dt_ms=meta["reference_dt_ms"],
                    current=meta["current"], current_start_ms=meta["current_start_ms"],
                    method="heun", seed=seed, noise_amplitude=sigma)
                path = BrownianPath.generate(config.duration_ms, config.dt_ms, seed)
                # Independent bridge draws, conditional on the original path endpoints.
                fine_path = path.refine(seed + 1000000)
                coarse = simulate(config, PRESETS[kind], path.increments)
                fine = simulate(replace(config, dt_ms=config.dt_ms/2), PRESETS[kind], fine_path.increments)
                rows.append({"neuron_type": kind, "noise_amplitude": sigma, "seed": seed,
                    **numerical_error(coarse, fine)})
            print(f"Reference checked: {kind}, sigma={sigma}", flush=True)
    write_csv(args.experiment / "reference_check.csv", rows)
    write_json(args.experiment / "reference_check.json", {"coarse_dt_ms": meta["reference_dt_ms"],
        "fine_dt_ms": meta["reference_dt_ms"]/2, "method": "heun",
        "coupling": "conditional Brownian bridge refinement of original reference path",
        "bridge_seed_offset": 1000000, "comparisons": len(rows)})
    write_reference_report(args.experiment, rows, meta)


def write_reference_report(output, rows, meta):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["neuron_type"], row["noise_amplitude"])].append(row)
    lines = ["# Проверка опорного решения", "",
        f"Сравнение Хойна на шагах {meta['reference_dt_ms']} и {meta['reference_dt_ms']/2} мс.",
        "Траектории согласованы броуновским мостом, сохраняющим исходные узлы шума.", "",
        "| Режим | σ | Средняя RMSE v, мВ | Средняя RMSE времени по номеру, мс | Сумма несопоставленных спайков |",
        "|---|---:|---:|---:|---:|"]
    for (kind, sigma), records in groups.items():
        values = [r["ordinal_spike_time_rmse_ms"] for r in records if r["ordinal_spike_time_rmse_ms"] is not None]
        timing = f"{mean(values):.4g}" if values else "—"
        lines.append(f"| {kind} | {sigma} | {mean(r['voltage_rmse_mv'] for r in records):.4g} | "
            f"{timing} | {sum(r['unmatched_spikes'] for r in records)} |")
    lines.extend(["", "Опорный шаг нельзя считать точным. Если при уточнении появляются различия "
        "числа спайков или крупные сдвиги, ошибки основной серии следует трактовать как расхождение "
        "с выбранным численным эталоном, а не установленную абсолютную погрешность. "
        "Особенно это относится к шумным пачечным режимам IB и CH. "
        "Сопоставление по порядковому номеру при различном числе событий условно.", "",
        "Следующий этап для оценки сходимости: уточнять обе сетки и контролировать число спайков, "
        "распределение ISI и статистику ансамбля; порядковое время спайков не использовать отдельно "
        "от ошибки числа событий. Эта проверка сама по себе не устанавливает порядок сходимости.", ""])
    (output / "reference_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
