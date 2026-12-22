import unittest
from unittest.mock import patch

import numpy as np

from f110_gym.envs.f110_env import F110Env


class LapHistoryTest(unittest.TestCase):
    @patch("f110_gym.envs.f110_env.Simulator")
    def test_saved_observations_retain_their_lap_data(self, simulator):
        def observation(x):
            return dict(ego_idx=0, poses_x=[x], poses_y=[0.],
                        poses_theta=[0.], collisions=np.zeros(1))

        simulator.return_value.step.side_effect = [observation(1.), observation(0.)]
        with patch.object(F110Env, "current_obs", None, create=True):
            env = F110Env(num_agents=1, timestep=0.01)
            first = env.step(np.zeros((1, 2)))[0]
            second = env.step(np.zeros((1, 2)))[0]
            self.assertEqual(first["lap_counts"][0], 0)
            self.assertEqual(second["lap_counts"][0], 1)
            self.assertAlmostEqual(first["lap_times"][0], 0.01)
            self.assertAlmostEqual(second["lap_times"][0], 0.02)
