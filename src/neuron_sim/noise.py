"""Nested Brownian increments: compare methods along the SAME random path."""

from dataclasses import dataclass
from math import isclose, isfinite, sqrt
from random import Random


def grid_index(value: float, dt: float) -> int:
    index = round(value / dt)
    if not isclose(value / dt, index, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Experiment times and steps must be multiples of reference dt.")
    return index


@dataclass(frozen=True)
class BrownianPath:
    dt_ms: float
    increments: tuple[float, ...]

    @classmethod
    def generate(cls, duration_ms: float, dt_ms: float, seed: int):
        if not isfinite(dt_ms) or dt_ms <= 0 or not isfinite(duration_ms) or duration_ms <= 0:
            raise ValueError("Brownian path duration and step must be positive and finite.")
        count = grid_index(duration_ms, dt_ms)
        rng = Random(seed)
        return cls(dt_ms, tuple(rng.gauss(0, sqrt(dt_ms)) for _ in range(count)))

    def on_grid(self, times: list[float]) -> tuple[float, ...]:
        indices = [grid_index(t, self.dt_ms) for t in times]
        if not indices or indices[0] != 0 or indices[-1] > len(self.increments):
            raise ValueError("Requested grid lies outside the Brownian path.")
        if any(b <= a for a, b in zip(indices, indices[1:])):
            raise ValueError("Requested grid must increase strictly.")
        return tuple(sum(self.increments[a:b]) for a, b in zip(indices, indices[1:]))

    def refine(self, seed: int):
        """Brownian bridge refinement preserves each existing interval sum."""
        rng = Random(seed)
        refined = []
        for increment in self.increments:
            left = increment / 2 + rng.gauss(0, sqrt(self.dt_ms / 4))
            refined.extend((left, increment - left))
        return BrownianPath(self.dt_ms / 2, tuple(refined))
