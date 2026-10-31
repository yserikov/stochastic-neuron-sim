"""Behavioral checks for the deterministic baseline."""

import unittest

from neuron_sim import NeuronParameters, SimulationConfig, simulate


class SimulationTests(unittest.TestCase):
    def test_rs_at_rest_does_not_spike_without_input(self):
        result = simulate(SimulationConfig(current=0.0))
        self.assertEqual(result.spike_times_ms, ())
        self.assertAlmostEqual(result.samples[-1].v_mv, -70.0, places=2)

    def test_rs_adapts_to_sustained_current(self):
        result = simulate(SimulationConfig(current_start_ms=0.0))
        times = result.spike_times_ms
        self.assertGreater(len(times), 5)
        self.assertGreater(times[-1] - times[-2], times[1] - times[0])
        parameters = NeuronParameters()
        for sample in result.samples:
            if sample.spike:
                self.assertEqual(sample.v_mv, parameters.c)

    def test_first_spike_approaches_fine_step_reference(self):
        def first_spike(dt):
            result = simulate(SimulationConfig(duration_ms=20.0, dt_ms=dt, current_start_ms=0.0))
            return result.spike_times_ms[0]

        reference = first_spike(0.00625)
        coarse_error = abs(first_spike(0.2) - reference)
        fine_error = abs(first_spike(0.025) - reference)
        self.assertLess(fine_error, coarse_error)
        self.assertLess(fine_error, 0.1)

    def test_current_onset_and_final_time_are_preserved_off_grid(self):
        config = SimulationConfig(duration_ms=1.05, dt_ms=0.2, current_start_ms=0.35)
        result = simulate(config)
        times = [sample.time_ms for sample in result.samples]
        self.assertIn(config.current_start_ms, times)
        self.assertEqual(times[-1], config.duration_ms)
        self.assertTrue(all(left < right for left, right in zip(times, times[1:])))

    def test_invalid_step_is_rejected(self):
        for dt in (0.0, -0.1, float("nan")):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                SimulationConfig(dt_ms=dt)


if __name__ == "__main__":
    unittest.main()
