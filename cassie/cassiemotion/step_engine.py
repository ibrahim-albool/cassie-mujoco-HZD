import numpy as np

from . import CassieInitializer, CassieHZD, CassieLowStepProcessor, CassieRewardProcessor, CassieStatePlotter
from ..cassiemujoco import pd_in_t, state_out_t
from ..trajectory import CassieTrajectory
from ..trajectory import TrajectoryUtils


class CassieControlEngine:
    def __init__(self, cassie_env, dynamics_randomization):
        self.env = cassie_env
        cassie_env.initializer = CassieInitializer(cassie_env, dynamics_randomization)
        cassie_env.trajectory = CassieTrajectory(cassie_env)
        cassie_env.trajectory_utils = TrajectoryUtils(cassie_env)
        cassie_env.hzd = CassieHZD(cassie_env)
        cassie_env.step_proc = CassieLowStepProcessor(cassie_env)
        cassie_env.reward_proc = CassieRewardProcessor(cassie_env)
        cassie_env.state_plotter = CassieStatePlotter(cassie_env)
        cassie_env.u = pd_in_t()
        cassie_env.cassie_state = state_out_t()


    def processStep(self, action):
        env = self.env
        # print("min,max actions: " + str(np.max(action)) + ", " + str(np.min(action)))
        # action = np.random.rand(39)
        action = np.clip(action, 0., 1.)
        alphas = action[:24]
        pd_gains = action[24:]

        env.trajectory.process_averages()
        env.step_proc.check_legs_impact()
        # if env.robot_is_initializing:
        #     if env.init_counter < 10:
        #         env.init_counter += 1
        #     else:
        #         env.robot_is_initializing = False
        # print(env.tg_velocity_x_fil)
        env.step_proc.process_pd_gains(pd_gains)
        if (env.s_prev > 0.5 and env.swing_grf > env.stance_thre_ub) or env.s_unsat_prev >= env.step_force_end_time or (
                env.task_prev == 2 and env.task == 1):
            env.trajectory.swap_legs_trajectories()
            # print(env.left_leg_swinging)
            env.swap_legs = False
        env.trajectory.prepare_alphas(alphas)

        env.first_tick = False
        env.internal_loop_counter = 0
        reward = 0
        avg_state = np.zeros_like(env.observation_space)
        for _ in range(env.simrate):
            env.step_proc.calculate_phi_theta_psi()
            env.trajectory_utils.calc_s_LR()
            if env.robot_is_initializing:
                env.hzd.stance_stage_controller()
            env.trajectory.process_instant_trajectories()
            env.trajectory_utils.calc_FK()
            env.hzd.foot_placement_controller()
            env.hzd.torso_orient_controller()
            #env.hzd.torque_compensator()
            env.step_proc.step_simulation()
            reward += env.reward_proc.compute_reward()
            avg_state += self.get_full_state()
            env.internal_loop_counter += 1
            env.hzd.fix_pelvis_translation()


        avg_state /= env.simrate

        env.task_prev = env.task
        if env.task_next == 1 and env.s1 > 1 and env.robot_is_initializing:
            env.task = env.task_next
            env.P_feedback_toe_fil = 0
            qpos = np.copy(env.sim.qpos())[env.pos_idx]
            env.u.rightLeg.motorPd.pTarget[3] = qpos[8]
            env.u.leftLeg.motorPd.pTarget[3] = qpos[3]
            env.u.rightLeg.motorPd.pTarget[2] = qpos[7]
            env.u.leftLeg.motorPd.pTarget[2] = qpos[2]
            env.robot_is_initializing = False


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
               not (env.steps_counter < 10000) or \
               not (env.time < 5000) # episode time 30 sec

        # print("height, foot_distance, psi, phi, theta, steps_counter:" + str([height,foot_distance, env.psi, env.phi, env.theta, env.steps_counter]))

        # if done:
        #     env.state_plotter.plot_stance_joints()

        # if done:
        #     import matplotlib.pyplot as plt
        #     # plt.plot(np.arange(len(env.x_vel))/250.,env.x_vel)
        #     # plt.plot(np.arange(len(env.x_vel))/250.,env.x_vel_fltr)
        #     # plt.plot(np.arange(len(env.x_vel))/250.,env.x_des_fltr)
        #     plt.plot(np.arange(len(env.y_vel)) / 250., env.y_vel)
        #     plt.plot(np.arange(len(env.y_vel)) / 250., env.y_vel_fltr)
        #     plt.plot(np.arange(len(env.y_vel)) / 250., env.y_des_fltr)
        #     # print(np.sum(env.long_reward_lst))
        #     # plt.plot(env.long_reward_lst)
        #     # print(len(env.x_vel))
        #     # print(len(env.x_vel_fltr))
        #     plt.show()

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
        # if done or (env.trajectories_cnt == 87):
        #     # env.state_plotter.plot_rewards()
        #     # env.state_plotter.plot_robot_hzd_velocity_control()
        #     # env.state_plotter.plot_robot_height()
        #     env.state_plotter.plot_trajectories(plot_sw=True,
        #                                          plot_st=True,
        #                                          plot_orient=False,
        #                                          plot_cycles=False,
        #                                          plot_roll=True, plot_yaw=False,
        #                                          plot_pitch=False, plot_knee=False)
        # env.state_plotter.capture_sample_for_plotting(include_stance=True, include_swing=True,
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

        # print(env.steps_counter)

        if env.steps_counter == 9900:
            print("Successfully walked for 9900 steps.")

        return avg_state, reward, done, {}

    def get_full_state(self):
        env = self.env
        qpos = np.copy(env.sim.qpos())
        qvel = np.copy(env.sim.qvel())

        states = np.array([
            env.tg_velocity_x_fil,
            env.lateral_move_fil,
            env.dqx_b_fil,
            env.dqy_b_fil,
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
