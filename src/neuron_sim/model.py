"""Original Izhikevich dynamics; time in ms, potential in mV."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class NeuronParameters:
    """Regular Spiking (RS) parameters by default."""

    a: float = 0.02
    b: float = 0.2
    c: float = -65.0
    d: float = 8.0
    threshold: float = 30.0

    def __post_init__(self) -> None:
        if not all(isfinite(x) for x in (self.a, self.b, self.c, self.d, self.threshold)):
            raise ValueError("Neuron parameters must be finite.")
        if self.a <= 0 or self.c >= self.threshold:
            raise ValueError("Require a > 0 and reset potential c < threshold.")


def drift(v: float, u: float, current: float, p: NeuronParameters) -> tuple[float, float]:
    """Return derivatives before threshold/reset handling."""
    return 0.04 * v * v + 5.0 * v + 140.0 - u + current, p.a * (p.b * v - u)


PRESETS = {
    "RS": NeuronParameters(),
    "IB": NeuronParameters(c=-55.0, d=4.0),
    "CH": NeuronParameters(c=-50.0, d=2.0),
    "FS": NeuronParameters(a=0.1, d=2.0),
}
