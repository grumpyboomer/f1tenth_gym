import unittest

import numpy as np

from f110_gym.envs.base_classes import RaceCar, Simulator


class CollisionSizeTest(unittest.TestCase):
    def test_resize_one_agent(self):
        sim = Simulator.__new__(Simulator)
        sim.num_agents = 2
        sim.params = {"length": 1., "width": 0.5}
        sim.agents = []
        for x in (0., 1.3):
            car = RaceCar.__new__(RaceCar)
            car.params = sim.params
            car.state = np.array([x, 0., 0., 0., 0., 0., 0.])
            sim.agents.append(car)

        sim.check_collision()
        np.testing.assert_array_equal(sim.collisions, [0., 0.])
        sim.update_params(dict(sim.params, length=2.), agent_idx=1)
        sim.check_collision()
        np.testing.assert_array_equal(sim.collisions, [1., 1.])
        sim.update_params(sim.params)
        sim.check_collision()
        np.testing.assert_array_equal(sim.collisions, [0., 0.])
