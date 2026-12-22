import unittest
from unittest.mock import patch

import numpy as np

from f110_gym.envs.f110_env import F110Env


class ResetPoseTest(unittest.TestCase):
    @patch("f110_gym.envs.f110_env.Simulator")
    def test_start_line_does_not_follow_pose_buffer(self, simulator):
        poses = np.array([[1., 2., 0.]])
        simulator.return_value.step.return_value = dict(
            ego_idx=0, poses_x=[1.], poses_y=[2.], poses_theta=[0.],
            collisions=np.zeros(1))
        with patch.object(F110Env, "current_obs", None, create=True):
            env = F110Env(num_agents=1)
            env.reset(poses)
            poses[:] = [6., 7., 1.]
            env._check_done()
            self.assertEqual(env.toggle_list[0], 0)
            np.testing.assert_array_equal(env.start_xs, [1.])
            np.testing.assert_array_equal(env.start_ys, [2.])
            np.testing.assert_array_equal(env.start_thetas, [0.])
