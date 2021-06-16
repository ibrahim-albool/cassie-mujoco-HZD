import numpy as np

from . import CassieInitializer, CassieHZD, CassieLowStepProcessor, CassieRewardProcessor, CassieStatePlotter
from ..cassiemujoco import pd_in_t, state_out_t
from ..trajectory import CassieTrajectory


class CassieControlEngine:
    def __init__(self, cassie_env, dynamics_randomization):
        self.env = cassie_env
        self.initializer = CassieInitializer(cassie_env, dynamics_randomization)
        self.trajectory = CassieTrajectory(cassie_env)
        self.hzd = CassieHZD(cassie_env)
        self.step_proc = CassieLowStepProcessor(cassie_env)
        self.reward_proc = CassieRewardProcessor(cassie_env)
        self.state_plotter = CassieStatePlotter(cassie_env)
        cassie_env.u = pd_in_t()
        cassie_env.cassie_state = state_out_t()

    def processStep(self, action):
        env = self.env
        # print("min,max actions: " + str(np.max(action)) + ", " + str(np.min(action)))
        # action = np.random.rand(39)
        action = np.clip(action, 0., 1.)
        alphas = action[:24]
        pd_gains = action[24:]

        self.trajectory.process_averages()
        self.step_proc.check_legs_impact()
        if env.robot_is_initializing:
            if env.init_counter < 10:
                env.init_counter += 1
            else:
                env.robot_is_initializing = False

        self.step_proc.process_pd_gains(pd_gains)
        if env.counter == 0 and env.trigger_swinging and not env.robot_is_initializing or env.first_tick:
            self.trajectory.process_trajectories()
        self.trajectory.get_current_location(alphas)

        env.first_tick = False
        env.internal_loop_counter = 0
        reward = 0
        avg_state = np.zeros_like(env.observation_space)
        for _ in range(env.simrate):
            self.step_proc.calculate_phi_theta_psi()
            self.hzd.periodic_process()
            self.hzd.instantaneous_process()
            self.step_proc.step_simulation()
            reward += self.reward_proc.compute_reward()
            avg_state += self.get_full_state()
            env.internal_loop_counter += 1
        avg_state /= env.simrate


        height = env.sim.qpos()[2]

        env.time += 1

        ft_pos = np.zeros((6,))
        env.sim.foot_pos(ft_pos)
        foot_distance = np.linalg.norm(ft_pos[:2] - ft_pos[3:5])

        # Early termination
        done = not (height > 0.75 and height < 1.1) or \
               not (foot_distance > 0.05) or \
               not (np.abs(env.psi) < 0.5) or \
               not (np.abs(env.phi) < 0.5) or \
               not (np.abs(env.theta) < 0.5) or \
               not (env.steps_counter < 10000)

        # print("height, foot_distance, psi, phi, theta, steps_counter:" + str([height,foot_distance, env.psi, env.phi, env.theta, env.steps_counter]))


        # if done:
        #     print("done")
        # print(env.left_leg_swinging)
        # print(env.counter)
        # print(np.copy(env.sim.qpos()).reshape(-1, 1)[env.pos_idx][5])
        # print(env.Kt)

        # this is for evaluation
        # if done:
        #     env.countert += 1
        #     done = False
        #     if env.countert > 800:
        #         env.countert = 0
        #         done = True
        #         print("done,t,r:" + str(env.sim.time()) + ", " + str(reward))
        #
        # if done or (env.counter == 0 and env.prev_counter == env.step_length - 1) or \
        #         (env.counter == env.step_length - 1 and env.prev_counter == env.step_length - 1):
        #     self.state_plotter.plot_rewards()
        #     self.state_plotter.plot_robot_hzd_velocity_control()
        #     self.state_plotter.plot_robot_height()
        #     self.state_plotter.plot_trajectories(plot_sw=True,
        #                                          plot_st=True,
        #                                          plot_orient=False,
        #                                          plot_cycles=False,
        #                                          plot_roll=True, plot_yaw=True,
        #                                          plot_pitch=True, plot_knee=True)
        # self.state_plotter.capture_sample_for_plotting(include_stance=True, include_swing=True,
        #                                                include_orientation=False)
        # env.prev_counter = env.counter

        # if done or env.counter == env.step_length-1:
        #     from datetime import datetime
        #     now = datetime.now()
        #     reward_file = now.strftime("reward_%Y%m%d_%H%M%S.csv")
        #     rwrd = np.array(env.reward_list)
        #     print('Writing reward to file')
        #     np.savetxt(reward_file, rwrd, delimiter=",")

        # if reward < 0.3:
        #     done = True
        # print("step:rwrd,done,times,time,#stps: " + str([reward,done,env.time,env.sim.time(),env.steps_counter]))
        # print("D,Kfp,Kt: " + str([env.D,env.Kfp,env.Kt]))
        # print("rwrd,done,#stps: " + str([reward,done,env.steps_counter]))

        # print("knee trq l,r: " + str([env.cassie_state.motor.torque[3],env.cassie_state.motor.torque[8]]))

        # print("roll,yaw,pitch,nr,ny,np: " + str([env.phi,env.psi,env.theta,env.get_full_state()[6],env.get_full_state()[8],env.get_full_state()[7]]))

        if env.steps_counter == 9900:
            print("Successfully walked for 9900 steps.")

        return avg_state, reward, done, {}

    def get_full_state(self):
        env = self.env
        qpos = np.copy(env.sim.qpos())
        qvel = np.copy(env.sim.qvel())

        states = np.array([
            env.v_x_desired,
            env.v_y_desired,
            qvel[0],
            qvel[1],
            env.phi,
            env.theta,
            env.psi,
            qvel[3],
            qvel[4],
            qvel[5]
        ])

        states = np.clip(states, env.states_normal_low_clip, env.states_normal_up_clip)
        states += env.states_normal_bias
        states *= env.states_normal_multp

        # clip at -0.5 to 1.0
        # env.v_x_desired

        # clip at -0.3 to 0.3
        # env.v_y_desired

        # clip at -20.0 to 20.0
        # x vel

        # clip at -20.0 to 20.0
        # y vel

        # roll: range form -1.00 to 1.00
        # env.phi

        # pitch range from -1.00 to 1.00
        # env.theta

        # yaw: range from -1.00 to 1.00
        # env.psi

        # qvel[3] clip at 20
        # qvel[4] clip at 20.0
        # qvel[5] clip at 15.0

        return states
