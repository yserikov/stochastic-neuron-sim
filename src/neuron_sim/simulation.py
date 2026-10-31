"""Deterministic and additive-noise solvers with endpoint spike detection."""

from dataclasses import dataclass
from math import ceil, isfinite, sqrt
from random import Random
from collections.abc import Sequence

from .model import NeuronParameters, drift


@dataclass(frozen=True)
class SimulationConfig:
    duration_ms: float = 500.0
    dt_ms: float = 0.1
    current: float = 10.0
    current_start_ms: float = 100.0
    initial_v: float = -65.0
    initial_u: float | None = None
    noise_amplitude: float = 0.0
    method: str = "euler"
    seed: int = 0

    def __post_init__(self) -> None:
        values = (self.duration_ms, self.dt_ms, self.current, self.current_start_ms, self.initial_v)
        if not all(isfinite(x) for x in values):
            raise ValueError("Simulation parameters must be finite.")
        if self.duration_ms <= 0 or self.dt_ms <= 0:
            raise ValueError("Duration and integration step must be positive.")
        if not 0 <= self.current_start_ms <= self.duration_ms:
            raise ValueError("Current onset must lie within the simulation interval.")
        if self.initial_u is not None and not isfinite(self.initial_u):
            raise ValueError("Initial recovery variable must be finite.")
        if not isfinite(self.noise_amplitude) or self.noise_amplitude < 0:
            raise ValueError("Noise amplitude must be finite and nonnegative.")
        if self.method not in ("euler", "euler_maruyama", "milstein", "heun"):
            raise ValueError("Unknown integration method.")
        if self.method == "euler" and self.noise_amplitude != 0:
            raise ValueError("Use euler_maruyama, milstein or heun with noise.")
        if not isinstance(self.seed, int):
            raise ValueError("Seed must be an integer.")


@dataclass(frozen=True)
class Sample:
    time_ms: float
    v_mv: float
    u: float
    current: float
    spike: bool


@dataclass(frozen=True)
class SimulationResult:
    samples: tuple[Sample, ...]
    spike_times_ms: tuple[float, ...]


def step_endpoints(config: SimulationConfig) -> list[float]:
    """Include onset and final time, including when they are off the time grid."""
    times = [0.0]
    for index in range(1, ceil(config.duration_ms / config.dt_ms) + 1):
        end = min(index * config.dt_ms, config.duration_ms)
        if times[-1] < config.current_start_ms < end:
            times.append(config.current_start_ms)
        if end > times[-1]:
            times.append(end)
    return times


def simulate(config: SimulationConfig, parameters: NeuronParameters | None = None,
             increments: Sequence[float] | None = None) -> SimulationResult:
    """Integrate dv=f dt+sigma dW, du=g dt; reset at step endpoints.

    Provided increments are Wiener increments (not standard normal draws).
    Milstein equals Euler-Maruyama because diffusion is constant. Heun uses
    the same increment in its predictor and corrector; no intermediate reset.
    Noise acts throughout the experiment, including before current onset.
    """
    p = parameters or NeuronParameters()
    v = config.initial_v
    u = config.initial_u if config.initial_u is not None else p.b * v
    if v >= p.threshold:
        raise ValueError("Initial potential must be below the spike threshold.")

    initial_current = config.current if config.current_start_ms == 0 else 0.0
    samples = [Sample(0.0, v, u, initial_current, False)]
    spikes: list[float] = []
    times = step_endpoints(config)
    if increments is not None and (len(increments) != len(times) - 1
                                   or not all(isfinite(x) for x in increments)):
        raise ValueError("Need one finite Wiener increment per integration interval.")
    rng = Random(config.seed)
    t = 0.0
    for index, end in enumerate(times[1:]):
        h = end - t
        current = config.current if t >= config.current_start_ms else 0.0
        dw = (increments[index] if increments is not None else rng.gauss(0.0, sqrt(h))) if config.noise_amplitude else 0.0
        noise = config.noise_amplitude * dw
        dv, du = drift(v, u, current, p)
        v_next = v + h * dv + noise
        u_next = u + h * du
        if config.method == "heun":
            dv_predict, du_predict = drift(v_next, u_next, current, p)
            v_next = v + h * (dv + dv_predict) / 2 + noise
            u_next = u + h * (du + du_predict) / 2
        if not isfinite(v_next) or not isfinite(u_next):
            raise ArithmeticError("Non-finite state; reduce the integration step.")
        fired = v_next >= p.threshold
        if fired:
            spikes.append(end)
            v_next = p.c
            u_next += p.d
        v, u, t = v_next, u_next, end
        samples.append(Sample(t, v, u, current, fired))

    return SimulationResult(tuple(samples), tuple(spikes))
