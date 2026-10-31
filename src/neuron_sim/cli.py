"""Single simulations and reproducible experiment batches."""
import argparse
from pathlib import Path
from time import perf_counter
from .export import export_result
from .model import PRESETS
from .simulation import SimulationConfig, simulate


def main():
    parser = argparse.ArgumentParser(description="Izhikevich neuron with additive Brownian voltage noise")
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--duration", type=float, default=500.0)
    parser.add_argument("--current", type=float, default=10.0)
    parser.add_argument("--current-start", type=float, default=100.0)
    parser.add_argument("--neuron", choices=PRESETS, default="RS")
    parser.add_argument("--noise", type=float, default=0.0, help="sigma in mV/sqrt(ms)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method", choices=("euler", "euler_maruyama", "milstein", "heun"), default="euler_maruyama")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--neurons", nargs="+", choices=PRESETS, default=list(PRESETS))
    parser.add_argument("--noises", nargs="+", type=float, default=[0.0, 1.0, 3.0])
    parser.add_argument("--steps", nargs="+", type=float, default=[0.2, 0.1, 0.05])
    parser.add_argument("--methods", nargs="+", choices=("euler", "euler_maruyama", "milstein", "heun"), default=["euler_maruyama", "heun"])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--reference-dt", type=float, default=0.0125)
    args = parser.parse_args()
    try:
        if args.plot:
            from .visualization import pyplot
            pyplot()
        if args.sweep:
            from .experiments import run_sweep
            run_sweep(args)
            return
        config = SimulationConfig(duration_ms=args.duration, dt_ms=args.dt, current=args.current,
            current_start_ms=args.current_start, noise_amplitude=args.noise, seed=args.seed, method=args.method)
        parameters = PRESETS[args.neuron]
        started = perf_counter()
        result = simulate(config, parameters)
        elapsed = perf_counter() - started
        output = args.output or Path(f"results/{args.neuron.lower()}")
        export_result(output, result, config, parameters, args.neuron, elapsed)
        if args.plot:
            from .visualization import plot_trajectory
            plot_trajectory(output, result, config, parameters, args.neuron)
        print(f"Spikes: {len(result.spike_times_ms)}; solver time: {elapsed:.6f} s")
        print(f"Results: {output.resolve()}")
    except ImportError:
        parser.error('Plotting requires: pip install -e ".[plot]"')
    except (ValueError, ArithmeticError) as error:
        parser.error(str(error))
