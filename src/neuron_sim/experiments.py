"""Paired-path ensembles with a fine Heun reference and explicit provenance."""
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import platform
import sys
from time import perf_counter

from .export import export_result, write_csv, write_json
from .metrics import average, deviation, numerical_error, spike_metrics
from .model import PRESETS
from .noise import BrownianPath, grid_index
from .simulation import SimulationConfig, simulate, step_endpoints


def summarize(groups):
    summaries, jitter = [], []
    for (kind, sigma, dt, method), records in groups.items():
        base = {"neuron_type": kind, "noise_amplitude": sigma, "dt_ms": dt, "method": method}
        summary = {**base, "trials": len(records)}
        for metric in records[0][0]:
            if metric in ("neuron_type", "noise_amplitude", "dt_ms", "method", "seed"):
                continue
            values = [r[metric] for r, _ in records if r[metric] is not None]
            summary[metric + "_n"] = len(values)
            summary[metric + "_mean"] = average(values)
            summary[metric + "_std"] = deviation(values)
        summaries.append(summary)
        max_spikes = max(len(times) for _, times in records)
        for index in range(max_spikes):
            values = [times[index] for _, times in records if len(times) > index]
            jitter.append({**base, "spike_index": index+1, "observed_trials": len(values),
                "total_trials": len(records), "time_mean_ms": average(values), "time_std_ms": deviation(values)})
    return summaries, jitter


def run_sweep(args):
    if args.repeats < 2:
        raise ValueError("Use at least two trials to estimate spike-time variability.")
    # Validate the entire grid before creating any outputs.
    reference_config = SimulationConfig(duration_ms=args.duration, dt_ms=args.reference_dt,
        current=args.current, current_start_ms=args.current_start, method="heun")
    grid_index(args.duration, args.reference_dt)
    grid_index(args.current_start, args.reference_dt)
    if not args.steps or min(args.steps) <= args.reference_dt:
        raise ValueError("Reference dt must be smaller than every experiment step.")
    configs = []
    for sigma in dict.fromkeys(args.noises):
        for dt in dict.fromkeys(args.steps):
            grid_index(dt, args.reference_dt)
            for method in dict.fromkeys(args.methods):
                configs.append(SimulationConfig(duration_ms=args.duration, dt_ms=dt,
                    current=args.current, current_start_ms=args.current_start,
                    noise_amplitude=sigma, method=method, seed=args.seed))
    output = args.output or Path("results/sweep")
    output.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    runs, spike_rows, isi_rows, examples = [], [], [], []
    started = perf_counter()
    for kind in dict.fromkeys(args.neurons):
        parameters = PRESETS[kind]
        for sigma in dict.fromkeys(args.noises):
            for trial in range(args.repeats):
                seed = args.seed + trial
                path = BrownianPath.generate(args.duration, args.reference_dt, seed)
                ref_config = SimulationConfig(**{**asdict(reference_config), "noise_amplitude": sigma, "seed": seed})
                reference = simulate(ref_config, parameters, path.increments)
                for template in configs:
                    if template.noise_amplitude != sigma:
                        continue
                    config = SimulationConfig(**{**asdict(template), "seed": seed})
                    increments = path.on_grid(step_endpoints(config))
                    tick = perf_counter()
                    result = simulate(config, parameters, increments)
                    elapsed = perf_counter() - tick
                    base = {"neuron_type": kind, "noise_amplitude": sigma, "dt_ms": config.dt_ms,
                        "method": config.method, "seed": seed}
                    row = {**base, **spike_metrics(result), **numerical_error(result, reference),
                        "simulation_seconds": elapsed}
                    runs.append(row)
                    groups[(kind, sigma, config.dt_ms, config.method)].append((row, result.spike_times_ms))
                    spike_rows.extend({**base, "spike_index": i, "time_ms": t}
                        for i, t in enumerate(result.spike_times_ms, 1))
                    isi_rows.extend({**base, "interval_index": i, "isi_ms": b-a}
                        for i, (a, b) in enumerate(zip(result.spike_times_ms, result.spike_times_ms[1:]), 1))
                    if trial == 0 and config.dt_ms == min(args.steps):
                        folder = output / "examples" / f"{kind}_sigma{sigma:g}_{config.method}"
                        export_result(folder, result, config, parameters, kind, elapsed)
                        if args.plot:
                            from .visualization import plot_trajectory
                            plot_trajectory(folder, result, config, parameters, kind)
            print(f"Completed {kind}, sigma={sigma}, trials={args.repeats}", flush=True)
        # Always export a deterministic demonstration of each selected regime.
        demo_config = SimulationConfig(duration_ms=args.duration, dt_ms=min(args.steps),
            current=args.current, current_start_ms=args.current_start, method="heun")
        tick = perf_counter()
        demo = simulate(demo_config, parameters)
        export_result(output / "regimes" / kind, demo, demo_config, parameters, kind, perf_counter()-tick)
        examples.append((kind, demo, demo_config, parameters))
    summary, jitter = summarize(groups)
    write_csv(output / "runs.csv", runs)
    write_csv(output / "summary.csv", summary)
    base_fields = ["neuron_type", "noise_amplitude", "dt_ms", "method", "seed"]
    write_csv(output / "spikes.csv", spike_rows, base_fields + ["spike_index", "time_ms"])
    write_csv(output / "isi.csv", isi_rows, base_fields + ["interval_index", "isi_ms"])
    write_csv(output / "spike_jitter.csv", jitter, base_fields[:-1] +
        ["spike_index", "observed_trials", "total_trials", "time_mean_ms", "time_std_ms"])
    write_json(output / "experiment.json", {"neurons": args.neurons, "noises": args.noises,
        "steps_ms": args.steps, "methods": args.methods, "repeats": args.repeats,
        "seeds": list(range(args.seed, args.seed+args.repeats)), "duration_ms": args.duration,
        "current": args.current, "current_start_ms": args.current_start,
        "reference_method": "heun", "reference_dt_ms": args.reference_dt,
        "noise_coupling": "coarse increments sum fine Wiener increments",
        "rng": "random.Random.gauss", "python": sys.version, "platform": platform.platform(),
        "run_count": len(runs), "reference_run_count": len(args.neurons)*len(args.noises)*args.repeats,
        "elapsed_before_summary_plots_seconds": perf_counter()-started})
    if args.plot:
        from .visualization import plot_ensemble, plot_regimes
        plot_regimes(output, examples)
        plot_ensemble(output, groups, summary)
    write_report(output, summary, args)
    print(f"Completed {len(runs)} runs. Results: {output.resolve()}", flush=True)


def write_report(output, summary, args):
    lines = ["# Результаты серии экспериментов", "",
        f"Режимы: {', '.join(args.neurons)}. Шум σ: {args.noises} мВ/√мс. Шаги: {args.steps} мс.",
        f"Повторов: {args.repeats}; длительность {args.duration} мс; ток {args.current} с {args.current_start} мс.",
        f"Опорное решение: Хойн, шаг {args.reference_dt} мс, та же броуновская траектория.", "",
        "| Режим | σ | Метод | dt, мс | Спайки, среднее ± SD | Первый спайк: SD, мс | RMSE v, мВ | RMSE времени спайков, мс |",
        "|---|---:|---|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return "—" if value is None else f"{value:.4g}"
    for r in summary:
        lines.append(f"| {r['neuron_type']} | {r['noise_amplitude']} | {r['method']} | {r['dt_ms']} | "
            f"{fmt(r['spike_count_mean'])} ± {fmt(r['spike_count_std'])} | "
            f"{fmt(r['first_spike_ms_std'])} | {fmt(r['voltage_rmse_mv_mean'])} | "
            f"{fmt(r['ordinal_spike_time_rmse_ms_mean'])} |")
    lines.extend(["", "## Интерпретация и ограничения", "",
        "σ=0 — детерминированный контроль; повторы при σ=0 дают одинаковые траектории. "
        "При σ>0 каждый seed задаёт отдельную траекторию, общую для всех шагов и методов. "
        "Разброс первого спайка и спайка с заданным порядковым номером оценивается между повторами, "
        "а SD межспайковых интервалов — внутри каждого запуска. Это разные величины.", "",
        "В runs.csv сохранены длительность расчёта, RMSE потенциала и восстановления, ошибка числа спайков "
        "и RMSE времени спайков по порядковому номеру. Последняя метрика условна: при появлении лишнего "
        "спайка соответствие последующих номеров может нарушиться. Число сопоставленных и несопоставленных "
        "спайков сохранено отдельно. В spike_jitter.csv указан размер выборки каждого номера спайка.", "",
        "Опорное решение — численное приближение, не точное решение. RMSE потенциала чувствителен "
        "к небольшим сдвигам сбросов. Проверка более мелкого опорного шага нужна перед выводами о "
        "сходимости; порядок метода для гладкого СДУ нельзя автоматически переносить на модель со сбросами. "
        "Время расчёта измеряет только simulate, включая запись состояний в память; шумовая сетка, экспорт "
        "и графики не входят. Это одиночные замеры времени, не строгий бенчмарк.", "",
        "Частота rate_hz вычислена по полной длительности, включая период до включения тока. "
        "Шум действует с t=0. Пустые метрики обозначают недостаток событий, а не нулевой разброс. "
        "summary.csv усредняет метрики запусков, а гистограммы ISI объединяют интервалы всех повторов.", "",
        "Euler–Maruyama и Milstein совпадают при постоянной диффузии. Хойн используется как "
        "отличающийся второй метод; заранее утверждать его преимущество для каждого режима нельзя.", ""])
    lines.extend(["## Наблюдения по этой серии", ""])
    finest = min(args.steps)
    for kind in args.neurons:
        records = [r for r in summary if r["neuron_type"] == kind and r["dt_ms"] == finest
                   and r["method"] == "euler_maruyama"]
        if records:
            descriptions = [f"σ={r['noise_amplitude']:g}: число спайков {fmt(r['spike_count_mean'])}, "
                f"SD первого спайка {fmt(r['first_spike_ms_std'])} мс" for r in records]
            lines.append(f"- {kind}, Euler–Maruyama, dt={finest} мс: " + "; ".join(descriptions) + ".")
    lines.extend(["", "Эти значения относятся к выбранным току, интервалу и seed. "
        "Рост шума не обязан монотонно увеличивать число спайков во всех режимах. "
        "Точность и вычислительная стоимость оцениваются совместно по таблице и графикам.", "",
        "Для проверки опорного шага запустите `scripts/check_reference.py` или "
        "`run.ps1 -Mode reference <папка серии>`. Результат: [reference_report.md](reference_report.md).", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
