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
        # alphas = action[:20]
        # pd_gains = action[20:]
        pd_gains = action[24:]

        env.trajectory.process_averages()
        env.step_proc.check_legs_impact()

        env.step_proc.process_pd_gains(pd_gains)
        if (env.s_prev > 0.99 and env.swing_grf > env.stance_thre_ub) or env.s_unsat_prev >= env.step_force_end_time or (
                env.task_prev == 2 and env.task == 1):
            env.trajectory.swap_legs_trajectories()
            env.update_prev_speed = True
            # print(env.left_leg_swinging)
            env.swap_legs = False
        env.trajectory.prepare_alphas(alphas)

        env.first_tick = False
        env.internal_loop_counter = 0
        reward = 0
        avg_state = np.zeros_like(env.observation_space)
        for _ in range(env.simrate):
            env.step_proc.calculate_phi_theta_psi() # 1.9 % ----
            env.trajectory_utils.calc_s_LR()  # 6.5 %  -----------
            if env.robot_is_initializing:
                env.hzd.stance_stage_controller()
            env.trajectory.process_instant_trajectories()  # 33%  ------------------------------------------
            env.trajectory_utils.calc_FK()  # 6 % -----------
            env.hzd.foot_placement_controller()  # 0.6 %
            env.hzd.torso_orient_controller()  # 0.6 %
            #env.hzd.torque_compensator()
            env.step_proc.step_simulation() # around 35 % of processing time  --------------------------------------------
            reward += env.reward_proc.compute_reward() # around 10 % of processing time  ------------------
            avg_state += self.get_full_state() # 3%
            env.internal_loop_counter += 1
            env.hzd.fix_pelvis_translation() # 1%


        avg_state /= env.simrate

        env.task_prev = env.task
        if env.task_next == 1 and env.s1 > 1 and env.robot_is_initializing:
            env.task = env.task_next
            env.P_feedback_toe_fil = 0
            qpos = np.copy(env.sim.qpos())[env.pos_idx]
            env.ref_traj_sw_leg[3] = -1.37632633
            env.ref_traj_st_leg[1] = -1.35336031
            env.u.leftLeg.motorPd.pTarget[3] = -1.37632633
            env.u.rightLeg.motorPd.pTarget[3] = -1.35336031
            # env.u.rightLeg.motorPd.pTarget[2] = qpos[7]
            # env.u.leftLeg.motorPd.pTarget[2] = qpos[2]
            env.ref_traj_sw_leg[2] = qpos[2] # env.u.leftLeg.motorPd.pTarget[2] - 0.1
            env.ref_traj_sw_leg[0] = qpos[0]
            env.u.leftLeg.motorPd.pTarget[0] = qpos[0]
            env.robot_is_initializing = False

        if env.time == 700:
            # print(env.s)
            # env.v_x_desired = 0.8
            # a = np.random.uniform(0., 1.)
            # if a > 0.5:
            env.v_x_desired = 0.3
            # else:
            # env.v_x_desired = np.random.uniform(-0.2, 0.7)
            # print(env.v_x_desired)

        # if env.time == 1500:
        #     env.v_x_desired = 0.6
        #
        # if env.time == 2500:
        #     env.v_x_desired = 0.8
        #
        #
        if env.time == 3750:
            # env.v_x_desired = 0.6
            env.v_x_desired = 0.0
        #
        # if env.time == 5000:
        #     env.v_x_desired = 0.3
        #
        # if env.time == 6250:
        #     env.v_x_desired = 0.0
        #
        # if env.time == 7500:
        #     env.v_x_desired = -0.2

        # if env.time > 1250 and env.s > 0.99:
        #     print(env.s)
        #     print("now")
        #     print(env.sim.qpos())
        #     print(env.sim.qvel())
        #     while True:
        #         pass
        # if env.time == 1250:
        #     # a = np.random.uniform(0., 1.0)
        #     # if a >= 0.5:
        #     env.v_x_desired = 0.8
        #     # else:
        #     #     env.v_x_desired = 0.
        #     # env.v_x_desired = np.random.uniform(0., 0.3)
        #     # print(env.v_x_desired)
        # if env.time == 2750:
        #     env.v_x_desired = 0.0
        # if env.time == 3774:
        #     env.v_x_desired = 0.8



        # print(env.sim.get_geom_friction())
        # if env.time == 500:
        #     env.v_x_desired = 0.5
        # if env.time == 2000:
        #     env.v_x_desired = 0.2
        # if env.time == 3500:
        #     env.v_x_desired = 0.5
        # if env.time == 5000:
        #     env.v_x_desired = 0.75
        # if env.time == 6500:
        #     env.v_x_desired = 1.00
        # if env.time == 8000:
        #     env.v_x_desired = 0.5
        # if env.time == 9500:
        #     env.v_x_desired = 0.0
        # 11000

        # if env.time >= 3750 and env.time <= 3775:
        #     print('Applying Force')
        #     forces = [-40., 0., 0., 0., 0., 0.]
        #     env.vis.apply_force(forces, body_name="cassie-pelvis")



        height = env.sim.qpos()[2]

        env.time += 1

        # ft_pos = np.zeros((6,))
        ft_pos = np.array(env.sim.foot_pos())
        foot_distance = np.linalg.norm(ft_pos[:2] - ft_pos[3:5])

        # Early termination
        done = not (height > 0.75 and height < 1.1) or \
               not (foot_distance > 0.05) or \
               not (np.abs(env.phi) < 0.5) or \
               not (np.abs(env.theta) < 0.5) or \
               not (env.steps_counter < 10000) or \
               not (env.time < 2500) # episode time 30 sec
               # not (env.time < 8750) # episode time 30 sec

        # print("height, foot_distance, psi, phi, theta, steps_counter:" + str([height,foot_distance, env.psi, env.phi, env.theta, env.steps_counter]))

        # if done:
        #     env.state_plotter.plot_stance_joints()


        # Kpx, Kdx, _, _ = env.Kfp
        # beta, omega, lambda_, Ks = env.smo
        # if not env.robot_is_initializing:
        #     if not hasattr(env, 'min_max_kpx'):
        #         env.min_max_kpx = [Kpx, Kpx]
        #         env.min_max_kdx = [Kdx, Kdx]
        #         env.min_max_beta = [beta, beta]
        #         env.min_max_omega = [omega, omega]
        #         env.min_max_lambda_ = [lambda_, lambda_]
        #         env.min_max_Ks = [Ks, Ks]
        #     else:
        #         if Kpx < env.min_max_kpx[0]:
        #             env.min_max_kpx[0] = Kpx
        #         if Kpx > env.min_max_kpx[1]:
        #             env.min_max_kpx[1] = Kpx
        #
        #         if Kdx < env.min_max_kdx[0]:
        #             env.min_max_kdx[0] = Kdx
        #         if Kdx > env.min_max_kdx[1]:
        #             env.min_max_kdx[1] = Kdx
        #
        #         if beta < env.min_max_beta[0]:
        #             env.min_max_beta[0] = beta
        #         if beta > env.min_max_beta[1]:
        #             env.min_max_beta[1] = beta
        #
        #         if omega < env.min_max_omega[0]:
        #             env.min_max_omega[0] = omega
        #         if omega > env.min_max_omega[1]:
        #             env.min_max_omega[1] = omega
        #
        #         if lambda_ < env.min_max_lambda_[0]:
        #             env.min_max_lambda_[0] = lambda_
        #         if lambda_ > env.min_max_lambda_[1]:
        #             env.min_max_lambda_[1] = lambda_
        #
        #         if Ks < env.min_max_Ks[0]:
        #             env.min_max_Ks[0] = Ks
        #         if Ks > env.min_max_Ks[1]:
        #             env.min_max_Ks[1] = Ks

        # if done:
        #     # import matplotlib.pyplot as plt
        #     # plt.plot(np.arange(len(env.long_list)) / 2000., env.long_list)
        #     # plt.show()
        #
        #     # print("min_max_kpx " + str(env.min_max_kpx))
        #     # print("min_max_kdx " + str(env.min_max_kdx))
        #     # print("min_max_beta " + str(env.min_max_beta))
        #     # print("min_max_omega " + str(env.min_max_omega))
        #     # print("min_max_lambda_ " + str(env.min_max_lambda_))
        #     # print("min_max_Ks " + str(env.min_max_Ks))
        #     # env.state_plotter.plot_torso_controller_outputs()
        #     # env.state_plotter.plot_long_2_SMC_Vars()
        #     env.state_plotter.plot_torso_velocities(longitudinal=True, lateral=False)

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

        # if done or (env.counter == 0 and env.prev_counter == env.step_length - 1) or \
        #         (env.counter == env.step_length - 1 and env.prev_counter == env.step_length - 1):
        # if done:# or (np.abs(env.s - 1.0) < 0.01):
        #     # env.state_plotter.plot_rewards()
        #     # env.state_plotter.plot_robot_hzd_velocity_control()
        #     env.state_plotter.plot_robot_height()
        #
        #     # env.state_plotter.plot_trajectories(plot_sw=True,
        #     #                                      plot_st=False,
        #     #                                      plot_orient=False,
        #     #                                      plot_cycles=False,
        #     #                                      plot_roll=False, plot_yaw=False,
        #     #                                      plot_pitch=False, plot_knee=True)
        # env.state_plotter.capture_sample_for_plotting(include_stance=False, include_swing=False,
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
            env.tg_velocity_x_fil - env.dqx_b_fil,
            env.lateral_move_fil - env.dqy_b_fil,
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
