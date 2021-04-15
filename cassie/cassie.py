from .cassiemujoco import pd_in_t, state_out_t, CassieSim, CassieVis

from .trajectory import CassieTrajectory
from .cassiemotion import *

from math import floor

import numpy as np
import os
import random

import pickle


class CassieEnv:
    def __init__(self, dynamics_randomization=False):
        self.sim = CassieSim("./cassie/cassiemujoco/cassie.xml")
        self.vis = None

        self.initializer = CassieInitializer(self, dynamics_randomization)
        self.trajectory = CassieTrajectory(self)
        self.hzd = CassieHZD(self)
        self.step_proc = CassieLowStepProcessor(self)
        self.reward_proc = CassieRewardProcessor(self)
        self.u = pd_in_t()
        self.cassie_state = state_out_t()

    def step(self, action):

        # print("min,max actions: " + str(np.max(action)) + ", " + str(np.min(action)))
        action = np.clip(action, 0., 1.)
        alphas = action[:32]
        pd_gains = action[32:]
        # self.check_legs_impact()

        # ----------------------------------------------------------------------------change this before training
        # if self.first_tick_:
        # self.qpossss = np.copy(self.sim.qpos()).reshape(-1,1)[self.pos_idx]
        self.step_proc.calculate_phi_theta_psi()
        self.trajectory.process_trajectories(alphas)
        self.step_proc.process_pd_gains(pd_gains)
        self.trajectory.process_averages()
        self.hzd.hzd_regulations()
        # self.first_tick_ = False

        # self.D = np.array([45.0,35.0, 45.0,20.0,  20.0])
        # self.Kfp = np.array([15.0, 6.0, 19.0, 2.0])
        # self.Kt = np.array([9.0, 9.0, -6.39108513, -6.513])
        # self.D[3] = 10.
        # self.P[3] = 50.

        for _ in range(self.simrate):
            self.step_proc.step_simulation()

        height = self.sim.qpos()[2]

        self.time += 1
        # self.phase += self.phase_add

        # if self.phase > self.phaselen:
        #     self.phase = 0
        #     self.counter += 1

        ft_pos = np.zeros((6,))
        self.sim.foot_pos(ft_pos)
        foot_distance = np.linalg.norm(ft_pos[:2] - ft_pos[3:5])

        # Early termination
        done = not (height > 0.75 and height < 1.1) or \
               not (foot_distance > 0.05) or \
               not (np.abs(self.psi) < 0.5) or \
               not (np.abs(self.phi) < 0.5) or \
               not (np.abs(self.theta) < 0.5) or \
               not (self.steps_counter < 10000)

        # print("height, foot_distance, psi, phi, theta, steps_counter:" + str([height,foot_distance, self.psi, self.phi, self.theta, self.steps_counter]))

        reward = self.reward_proc.compute_reward()

        # this is for evaluation
        # if done:
        #     self.countert +=1
        #     done = False
        #     if self.countert>5000:
        #         self.countert = 0
        #         done = True
        #         print("done,t,r:" + str(self.sim.time()) + ", " + str(reward))

        # if reward < 0.3:
        #     done = True
        # print("step:rwrd,done,times,time,#stps: " + str([reward,done,self.time,self.sim.time(),self.steps_counter]))
        # print("D,Kfp,Kt: " + str([self.D,self.Kfp,self.Kt]))
        # print("rwrd,done,#stps: " + str([reward,done,self.steps_counter]))

        # print("knee trq l,r: " + str([self.cassie_state.motor.torque[3],self.cassie_state.motor.torque[8]]))

        # print("roll,yaw,pitch,nr,ny,np: " + str([self.phi,self.psi,self.theta,self.get_full_state()[6],self.get_full_state()[8],self.get_full_state()[7]]))

        if self.steps_counter == 9900:
            print("Successfully walked for 9900 steps.")

        return self.get_full_state(), reward, done, {}

    def reset(self):
        return self.initializer.reset()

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

    def get_full_state(self):
        qpos = np.copy(self.sim.qpos())
        qvel = np.copy(self.sim.qvel())

        states = np.array([
            self.v_x_desired,
            self.v_y_desired,
            self.v_x_avg,
            self.v_y_avg,
            self.e_v_x_avg,
            self.e_v_y_avg,
            self.phi,
            self.theta,
            self.psi,
            qvel[3],
            qvel[4],
            qvel[5]
        ])

        states = np.clip(states, self.states_normal_low_clip, self.states_normal_up_clip)
        states += self.states_normal_bias
        states *= self.states_normal_multp

        # clip at -0.5 to 1.0
        # self.v_x_desired

        # clip at -0.3 to 0.3
        # self.v_y_desired

        # clip at -1.0 to 2.0
        # self.v_x_avg

        # clip at -0.6 to 0.6
        # self.v_y_avg

        # clip at -2.0 to 2.5
        # self.e_v_x_avg

        # clip at -1.0 to 1.0
        # self.e_v_y_avg

        # roll: range form -pi to pi
        # self.phi

        # pitch range from -pi/2 to pi/2
        # self.theta

        # yaw: range from -pi to pi
        # self.psi

        # qvel[3] clip at 15
        # qvel[4] clip at 20.0
        # qvel[5] clip at 15.0

        return states

    def render(self):
        if self.vis is None:
            self.vis = CassieVis(self.sim, "./cassie/cassiemujoco/cassie.xml")

        return self.vis.draw(self.sim)
