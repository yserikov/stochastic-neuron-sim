# stochastic-neuron-sim

A Python simulator for studying how noise amplitude, integration step size, and numerical method affect spiking in a single Izhikevich neuron. It uses additive Brownian voltage noise and fixed seeds for reproducible experiments.

The simulator supports regular spiking (RS), intrinsically bursting (IB), chattering (CH), and fast spiking (FS). It implements deterministic Euler, Euler–Maruyama, Milstein, and stochastic Heun. With the constant diffusion coefficient used here, Milstein and Euler–Maruyama are equivalent, so the main experiment compares Euler–Maruyama with Heun.

## Research use and maintenance

[yserikov](https://github.com/yserikov) developed and maintains the simulator. It was used for [coursework on stochastic spiking-neuron dynamics](docs/report/chapter_3.md), which compared spike counts, spike timing, and interspike intervals across 720 simulations. The commands below reproduce the experiment, and the Results section shows the measured effects and the limits of the numerical comparison.

The [research report](docs/report/conclusion.md) identifies three ways to extend the study: use more noise realizations, vary the applied current and observation time, and test finer integration and reference grids. These extensions would help assess how the findings depend on the tested conditions.

## Quick start

Requires Python 3.11 or newer. From the repository root, create and activate a virtual environment.

**Windows PowerShell**

~~~powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
~~~

**macOS or Linux**

~~~bash
python3 -m venv .venv
source .venv/bin/activate
~~~

Install with plotting support and run a regular-spiking neuron with a fixed seed.

~~~text
python -m pip install -e ".[plot]"
python -m neuron_sim --neuron RS --noise 3 --method euler_maruyama --dt 0.1 --seed 42 --plot --output results/rs_noisy
~~~

The terminal prints the spike count and solver time. The example above produces 10 spikes. The output folder contains `trajectory.csv`, `spikes.csv`, `isi.csv`, `metadata.json`, and `trajectory.png`. For CSV and JSON output only, install with `python -m pip install -e .` and omit `--plot`. Use `python -m neuron_sim --help` for available options.

By default, the simulation lasts 500 ms, integrates with a 0.1 ms step, and applies a current of 10 model units starting at 100 ms. Nonzero noise acts from the start of the simulation. Its amplitude is given in mV/√ms. The trajectory CSV records the state after reset and marks spikes with `spike=1`. Plots mark spike events at 30 mV.

## Reproduce the reported experiment

Run the same grid used in the [coursework analysis](docs/report/chapter_3.md), followed by the reference-step check. Each run lasts 500 ms.

~~~text
python -m neuron_sim --sweep --neurons RS IB CH FS --noises 0 1 3 --steps 0.2 0.1 0.05 --methods euler_maruyama heun --reference-dt 0.0125 --duration 500 --current 10 --current-start 100 --seed 100 --repeats 10 --plot --output results/research_01
python scripts/check_reference.py results/research_01
~~~

The grid covers four firing regimes, three noise amplitudes, three integration steps, two methods, and ten repeats with seeds 100–109. This produces **720 main runs** and **120 Heun reference solutions** at 0.0125 ms. The second command compares those reference solutions with a 0.00625 ms step in **120 paired comparisons**.

For a given seed, the methods and time grids share a Brownian path. Coarser increments are formed by summing finer increments. The reference check uses Brownian bridge refinement to preserve the original Brownian values at the coarser grid points.

For a custom sweep, use at least two repeats. Each tested integration step, the duration, and the current onset must be integer multiples of the reference step, which must be smaller than every tested step. Use a new output directory for each configuration to keep generated files together.

| Output in `results/research_01/` | Contents |
| --- | --- |
| `experiment.json` | Experiment grid, seeds, simulation settings, and runtime environment |
| `runs.csv`, `summary.csv` | Per-run metrics plus grouped means, sample standard deviations, and counts |
| `spikes.csv`, `isi.csv`, `spike_jitter.csv` | Spike times, interspike intervals, and timing variability across repeats |
| `examples/`, `regimes/` | Example trajectories at the finest tested step and deterministic regime demonstrations |
| `report.md` and PNG plots | Generated experiment summary, firing patterns, spike rasters, interval histograms, and metrics by step size |
| `reference_check.csv`, `reference_check.json`, `reference_report.md` | Results of the paired reference-step comparison |

Metrics include spike count, firing rate over the full simulation, interval statistics, first-spike time, and differences from the numerical reference in voltage, recovery state, spike count, and spike timing. Spike timing is compared by event order, with unmatched events counted separately. Empty CSV fields indicate unavailable metrics. Solver timing covers integration and storing states in memory. Noise preparation, export, and plotting are outside that measurement.

Generated files under `results/` are ignored by Git. The repository includes the [analysis with tables](docs/report/chapter_3.md), its [conclusions](docs/report/conclusion.md), and the figures below.

## Results

### Baseline firing patterns

![Voltage traces for regular spiking, intrinsically bursting, chattering, and fast spiking](docs/figures/en/deterministic_regimes.svg)

The four presets reproduce distinct firing patterns under the same applied current. The traces were generated with Heun at a 0.05 ms step and zero noise.

### Effect of noise on spike counts

![Mean spike count and standard deviation by firing regime and noise amplitude](docs/figures/en/noise_spike_count.svg)

| Firing regime | σ = 0 | σ = 1 | σ = 3 |
| --- | ---: | ---: | ---: |
| RS | 10.00 ± 0.00 | 10.00 ± 0.00 | 10.40 ± 0.52 |
| IB | 15.00 ± 0.00 | 16.20 ± 0.63 | 17.90 ± 0.74 |
| CH | 38.00 ± 0.00 | 37.50 ± 0.97 | 38.00 ± 1.89 |
| FS | 54.00 ± 0.00 | 54.10 ± 0.32 | 55.90 ± 0.88 |

Values are mean spike counts ± sample standard deviation over ten runs per setting, using Euler–Maruyama at a 0.05 ms step. Noise amplitude σ is in mV/√ms. Increasing noise raised the mean count in IB. In CH, the mean returned to 38 at the highest noise level, where individual runs ranged from 35 to 40 spikes.

### Spike timing and interspike intervals

![Spike rasters for regular and fast spiking across noise levels](docs/figures/en/raster_rs_fs.svg)

![Spike rasters for intrinsically bursting and chattering across noise levels](docs/figures/en/raster_ib_ch.svg)

Each raster row is one run. The dashed line marks current onset at 100 ms. In RS at σ = 1, every run still had 10 spikes, with visible changes in event timing.

![Interspike interval distributions for regular and fast spiking](docs/figures/en/isi_rs_fs.svg)

![Interspike interval distributions for intrinsically bursting and chattering](docs/figures/en/isi_ib_ch.svg)

The histograms pool intervals from ten runs at each noise level using Euler–Maruyama at 0.05 ms. From σ = 0 to σ = 3, the mean interval in IB fell from 27.79 to 22.42 ms. In FS, the mean coefficient of variation of the intervals rose from 0.072 to 0.274, indicating less regular firing.

### Integration step and runtime

![Spike-timing RMSE versus step size for Euler–Maruyama and Heun without noise](docs/figures/en/method_step_spike_error.svg)

In the noise-free RS control, reducing the step from 0.2 to 0.05 ms lowered spike-timing RMSE from 3.44 to 1.13 ms with Euler–Maruyama and from 1.54 to 0.155 ms with Heun. The comparison uses a Heun reference at 0.0125 ms. The relative performance of the two methods varied across regimes and step sizes.

![Solver runtime for regular and fast spiking across step sizes](docs/figures/en/runtime_rs_fs.svg)

![Solver runtime for intrinsically bursting and chattering across step sizes](docs/figures/en/runtime_ib_ch.svg)

For RS without noise, mean solver time increased from 3.95 to 14.78 ms with Euler–Maruyama and from 3.91 to 20.25 ms with Heun over the same step-size range. The timings are measurements from this experiment and include integration and storing states in memory.

### Sensitivity of the numerical reference

| Firing regime | Pairs with a different spike count |
| --- | ---: |
| RS | 0 of 10 |
| IB | 6 of 10 |
| CH | 10 of 10 |
| FS | 0 of 10 |

At σ = 3 mV/√ms, halving the Heun reference step from 0.0125 to 0.00625 ms changed spike counts in the bursting regimes even when using consistent Brownian paths. The sensitivity of the reference limits conclusions about absolute accuracy and convergence rates. The results are descriptive and apply to the single-neuron configurations and seeds tested here. See the [full experiment analysis](docs/report/chapter_3.md) for additional measurements.

## Tests and model documentation

~~~text
python -m unittest discover -s tests -v
~~~

The tests cover spike detection and reset, noise variance and scaling, reproducibility across time grids, the numerical methods, Brownian bridge refinement, metrics, and export for runs without spikes.

On Windows, `run.ps1` is also available as a wrapper for the simulation CLI, tests (`-Mode test`), and the reference check (`-Mode reference`).

The [model notes](docs/model.md) explain the equations, units, reset rule, numerical methods, and limitations in Russian. Report reproducibility issues through the [repository issue tracker](https://github.com/yserikov/stochastic-neuron-sim/issues), with the command, seed, and Python version used.

## License

The simulator code is distributed under the MIT License. See the repository's `LICENSE` file for the license text.
