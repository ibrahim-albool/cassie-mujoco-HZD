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
        return self.control_engine.initializer.reset()

    def get_damping(self):
        return np.array(self.sim.get_dof_damping())

    def get_mass(self):
        return np.array(self.sim.get_body_mass())

    def get_ipos(self):
        return np.array(self.sim.get_body_ipos()[3:6])

    # get the corresponding state from the reference trajectory for the current phase
    # def get_ref_state(self, phase=None):
    #     if phase is None:
    #         phase = self.phase
    #
    #     if phase > self.phaselen:
    #         phase = 0
    #
    #     pos = np.copy(self.trajectory.qpos[phase * self.simrate])
    #
    #     ###### Setting variable speed  #########
    #     pos[0] *= self.speed
    #     pos[0] += (self.trajectory.qpos[-1, 0] - self.trajectory.qpos[0, 0]) * self.counter * self.speed
    #     ######                          ########
    #
    #     # setting lateral distance target to 0
    #     # regardless of reference trajectory
    #     pos[1] = 0
    #
    #     vel = np.copy(self.trajectory.qvel[phase * self.simrate])
    #     vel[0] *= self.speed
    #
    #     return pos, vel

    def render(self):
        if self.vis is None:
            self.vis = CassieVis(self.sim, "./cassie/cassiemujoco/cassie.xml")

        return self.vis.draw(self.sim)
