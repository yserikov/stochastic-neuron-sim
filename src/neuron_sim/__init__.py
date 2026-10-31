"""Numerical simulation of the Izhikevich neuron model."""

from .model import NeuronParameters, PRESETS
from .simulation import SimulationConfig, SimulationResult, simulate

__all__ = ["NeuronParameters", "PRESETS", "SimulationConfig", "SimulationResult", "simulate"]
