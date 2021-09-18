from .cassiemujoco import CassieSim, CassieVis
from .cassiemotion import CassieControlEngine
import numpy as np


class CassieEnv:
    def __init__(self, dynamics_randomization=False):
        self.sim = CassieSim("./cassie/cassiemujoco/cassie.xml")
        self.vis = None
        self.control_engine = CassieControlEngine(self, dynamics_randomization)

    def step(self, action):
        return self.control_engine.processStep(action)

    def reset(self):
        return self.initializer.reset()

    def reset_w_params(self, hyperparams):
        return self.initializer.reset_w_params(hyperparams)

    def get_damping(self):
        return np.array(self.sim.get_dof_damping())

    def get_mass(self):
        return np.array(self.sim.get_body_mass())

    def get_ipos(self):
        return np.array(self.sim.get_body_ipos()[3:6])

    def render(self):
        if self.vis is None:
            self.vis = CassieVis(self.sim)
            self.vis.set_cam('cassie-pelvis', 3, 120, -20)
            self.vis.ispaused()

        return self.vis.draw(self.sim)
