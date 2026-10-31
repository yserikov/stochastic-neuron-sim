"""Tests of Wiener coupling, solver semantics, and spike statistics."""
from argparse import Namespace
from dataclasses import replace
import csv
from math import sqrt
from pathlib import Path
from statistics import mean, variance
import tempfile
import unittest

from neuron_sim import PRESETS, SimulationConfig, simulate
from neuron_sim.experiments import run_sweep
from neuron_sim.metrics import numerical_error, spike_metrics
from neuron_sim.noise import BrownianPath
from neuron_sim.simulation import SimulationResult, Sample, step_endpoints


class StochasticTests(unittest.TestCase):
    def test_zero_noise_matches_deterministic_euler(self):
        config = SimulationConfig()
        baseline = simulate(config)
        for method in ("euler_maruyama", "milstein"):
            self.assertEqual(simulate(replace(config, method=method)), baseline)

    def test_seed_reproducibility_and_milstein_equivalence(self):
        config = SimulationConfig(noise_amplitude=3, method="euler_maruyama", seed=12)
        result = simulate(config)
        self.assertEqual(result, simulate(config))
        self.assertEqual(result, simulate(replace(config, method="milstein")))
        self.assertNotEqual(result, simulate(replace(config, seed=13)))

    def test_noise_variance_scales_with_dt(self):
        fine = BrownianPath.generate(1000, 0.025, 42)
        coarse = fine.on_grid([i*0.1 for i in range(10001)])
        self.assertLess(abs(mean(fine.increments)), 0.004)
        self.assertLess(abs(variance(fine.increments)-0.025), 0.001)
        self.assertLess(abs(variance(coarse)-0.1), 0.005)

    def test_coupled_path_and_invalid_grids(self):
        path = BrownianPath.generate(1, 0.05, 7)
        coarse = path.on_grid([0, 0.2, 0.4, 1])
        self.assertAlmostEqual(sum(coarse), sum(path.increments), places=14)
        self.assertEqual(coarse[0], sum(path.increments[:4]))
        with self.assertRaises(ValueError):
            path.on_grid([0, 0.13, 1])
        with self.assertRaises(ValueError):
            path.on_grid([0, 2])

    def test_bridge_refinement_preserves_original_path(self):
        path = BrownianPath.generate(1, 0.05, 7)
        fine = path.refine(123)
        self.assertEqual(fine.dt_ms, 0.025)
        reconstructed = fine.on_grid([i*0.05 for i in range(21)])
        for original, refined_sum in zip(path.increments, reconstructed):
            self.assertAlmostEqual(original, refined_sum, places=14)
        self.assertEqual(fine, path.refine(123))

    def test_known_wiener_increment_and_heun_corrector(self):
        config = SimulationConfig(duration_ms=0.1, dt_ms=0.1, current_start_ms=0,
            current=0, initial_v=-65, initial_u=-13, noise_amplitude=2, method="euler_maruyama")
        em = simulate(config, increments=[0.3])
        self.assertAlmostEqual(em.samples[-1].v_mv, -64.7)
        heun = simulate(replace(config, method="heun"), increments=[0.3])
        dv_predict = 0.04 * (-64.7)**2 + 5 * (-64.7) + 140 + 13
        self.assertAlmostEqual(heun.samples[-1].v_mv, -65 + 0.05 * (-3 + dv_predict) + 0.6)
        self.assertAlmostEqual(heun.samples[-1].u, -13 + 0.05 * 0.02 * (0.2*(-64.7)+13))

    def test_reset_in_all_methods_and_presets(self):
        for kind, parameters in PRESETS.items():
            for method in ("euler_maruyama", "milstein", "heun"):
                with self.subTest(kind=kind, method=method):
                    result = simulate(SimulationConfig(method=method, noise_amplitude=1), parameters)
                    self.assertTrue(result.spike_times_ms)
                    self.assertTrue(all(s.v_mv == parameters.c for s in result.samples if s.spike))

    def test_regime_patterns(self):
        config = SimulationConfig(dt_ms=0.05, method="heun")
        times = {k: simulate(config, p).spike_times_ms for k, p in PRESETS.items()}
        isi = {k: [b-a for a, b in zip(t, t[1:])] for k, t in times.items()}
        self.assertGreater(isi["RS"][-1], isi["RS"][0]*2)
        self.assertLess(isi["IB"][0], isi["RS"][0])
        self.assertGreater(max(isi["CH"]), min(isi["CH"])*3)
        self.assertGreater(len(times["FS"]), len(times["RS"])*3)

    def test_metrics_missing_events_and_numerical_error(self):
        empty = simulate(SimulationConfig(current=0))
        metrics = spike_metrics(empty)
        self.assertIsNone(metrics["first_spike_ms"])
        self.assertIsNone(metrics["isi_std_ms"])
        self.assertEqual(metrics["spike_count"], 0)
        ref = SimulationResult((Sample(0, -65, -13, 0, False), Sample(1, -65, -5, 0, True)), (0.4, 0.8))
        result = SimulationResult((Sample(0, -65, -13, 0, False), Sample(1, -63, -3, 0, False)), (0.5,))
        error = numerical_error(result, ref)
        self.assertAlmostEqual(error["voltage_rmse_mv"], sqrt(2))
        self.assertAlmostEqual(error["ordinal_spike_time_rmse_ms"], 0.1)
        self.assertEqual(error["unmatched_spikes"], 1)
        self.assertEqual(error["spike_count_error"], -1)

    def test_heun_and_em_approach_fine_deterministic_reference(self):
        reference = simulate(SimulationConfig(duration_ms=2, current_start_ms=0, dt_ms=0.00625, method="heun"))
        for method in ("euler_maruyama", "heun"):
            coarse = simulate(SimulationConfig(duration_ms=2, current_start_ms=0, dt_ms=0.2, method=method))
            fine = simulate(SimulationConfig(duration_ms=2, current_start_ms=0, dt_ms=0.025, method=method))
            # Endpoint avoids comparing RMSE on different sampling grids.
            coarse_error = abs(coarse.samples[-1].v_mv-reference.samples[-1].v_mv)
            fine_error = abs(fine.samples[-1].v_mv-reference.samples[-1].v_mv)
            self.assertLess(fine_error, coarse_error)

    def test_invalid_stochastic_parameters_and_increment_count(self):
        for kwargs in ({"noise_amplitude": -1}, {"noise_amplitude": float("nan")},
                       {"noise_amplitude": 1, "method": "euler"}, {"method": "unknown"}):
            with self.assertRaises(ValueError):
                SimulationConfig(**kwargs)
        config = SimulationConfig(duration_ms=1.05, dt_ms=0.2, current_start_ms=0.35,
            noise_amplitude=1, method="euler_maruyama")
        count = len(step_endpoints(config))-1
        with self.assertRaises(ValueError):
            simulate(config, increments=[0]*(count-1))
        self.assertEqual(simulate(config, increments=[0]*count).samples[-1].time_ms, 1.05)

    def test_sweep_exports_no_spike_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Namespace(repeats=2, duration=5, reference_dt=0.0125, current=0,
                current_start=0, steps=[0.05, 0.1], noises=[0, 1], methods=["euler_maruyama", "heun"],
                seed=0, neurons=["RS"], output=Path(tmp), plot=False)
            run_sweep(args)
            with (Path(tmp)/"runs.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 16)
            self.assertTrue((Path(tmp)/"report.md").exists())
            self.assertTrue((Path(tmp)/"spike_jitter.csv").exists())


if __name__ == "__main__":
    unittest.main()
