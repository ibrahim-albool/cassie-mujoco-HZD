from .cassiemujoco import pd_in_t, state_out_t, CassieSim, CassieVis

from .trajectory import CassieTrajectory

from math import floor

import numpy as np 
import os
import random

import pickle

class CassieEnv:
  def __init__(self, dynamics_randomization=False):
    self.sim = CassieSim("./cassie/cassiemujoco/cassie.xml")
    self.vis = None

    self.qpos_init = np.copy(self.sim.qpos())
    self.qvel_init = np.copy(self.sim.qvel())
    
    self.dynamics_randomization = dynamics_randomization

    #state_est_size = 46
    #clock_size     = 2
    #speed_size     = 1
    state_est_size = 12

    #self.observation_space = np.zeros(state_est_size + clock_size + speed_size)
    self.observation_space = np.zeros(state_est_size)
    self.action_space      = np.zeros(45)

    dirname = os.path.dirname(__file__)

    traj_path = os.path.join(dirname, "trajectory", "stepdata.bin")

    self.trajectory = CassieTrajectory(traj_path)

    self.u = pd_in_t()

    self.cassie_state = state_out_t()

    self.simrate = 2  # simulate X mujoco steps with same pd target
                      # 2 brings simulation from 2000Hz to 1000Hz
    self.time    = 0  # number of time steps in current episode
    self.phase   = 0  # portion of the phase the robot is in
    self.counter = 0  # number of phase cycles completed in episode

    # NOTE: a reference trajectory represents ONE phase cycle
    self.phaselen = floor(len(self.trajectory) / self.simrate) - 1

    # see include/cassiemujoco.h for meaning of these indices
    self.pos_idx   = [7, 8, 9, 14, 20, 21, 22, 23, 28, 34]
    self.vel_idx   = [6, 7, 8, 12, 18, 19, 20, 21, 25, 31]
    self.speed     = 0
    self.phase_add = 1

    # Record default dynamics parameters
    self.default_damping = self.sim.get_dof_damping()
    self.default_mass = self.sim.get_body_mass()
    self.default_ipos = self.sim.get_body_ipos()
    
    
    
    self.step_time = 0.35 # 350ms
    self.step_start_time = 0.0
    
    self.start_traj_sw_leg = np.zeros((8,1))
    self.end_traj_sw_leg = np.zeros((8,1))
    self.left_leg_swinging = False
    
    self.joints_upper_limit = np.array([0.401,0.418,1.42,-0.609,-0.454,0.27,0.418,1.42,-0.609,-0.454])
    self.joints_lower_limit = np.array([-0.27,-0.418,-0.899,-2.9,-2.51,-0.401,-0.418,-0.899,-2.9,-2.51])
    self.max_joint_speed = np.array([15., 10., 30., 50.]).reshape(-1,1)
    #self.joint_offset = np.array([-0.27, -0.418, -0.899, -2.9, -2.51, -0.401, -0.418, -0.899, -2.9, -2.51]).reshape(-1,1)
    #self.joint_gain = np.array([0.671, 0.836, 2.319, 2.291, 2.056, 0.671, 0.836, 2.319, 2.291, 2.056]).reshape(-1,1)
    self.joint_offset = np.array([-0.27, -0.418, -0.899, -2.9, -2.51]).reshape(-1,1)
    self.joint_gain = np.array([0.54, 0.836, 2.319, 2.291, 2.056]).reshape(-1,1)
    
    
    #self.P = np.array([100,  100,  88,  96,  50])
    self.P     = np.array([250,  280,  120,  250,  100])
    #self.D = np.array([3.0, 12.0, 20.0, 0.1, 5.0])
    self.D     = np.array([45.0, 35.0, 45.0, 20.0, 20.0])
    self.D_max = np.array([55.0, 45.0, 55.0, 40.0, 35.0])
    
    self.Kfp = np.array([15.0, 6.0, 19.0, 2.0])
    #self.Kfp_max = np.array([20.0, 10.0, 25.0, 10.0])
    self.Kfp_max = np.array([45.0, 30.0, 50.0, 30.0])
    
    self.Kt = np.array([9.0, 9.0, 9.0, 9.0])
    #self.Kt_max = np.array([15.0, 15.0, 15.0, 15.0])
    self.Kt_max = np.array([45.0, 45.0, 45.0, 45.0])
    
    self.delta_sw_hpitch = 0.
    self.delta_sw_hroll = 0.
    self.u_st_hroll = 0.
    self.u_st_hpitch = 0.
    self.gamma_sw_foot = 0.
    

    self.v_x_sum = 0.
    self.v_y_sum = 0.
    self.v_x_e_sum = 0.
    self.v_y_e_sum = 0.
    self.v_x_sums = []
    self.v_y_sums = []
    self.v_x_e_sums = []
    self.v_y_e_sums = []
    
    self.v_x_desired = 1.
    self.v_y_desired = 0.
    self.v_x_avg = 0.
    self.v_y_avg = 0.
    self.e_v_x_avg = 0.
    self.e_v_y_avg = 0.

    
    self.v_x_k = 0.
    self.v_y_k = 0.
    self.v_x_k_1 = 0. 
    self.v_y_k_1 = 0.
    
    self.v_k_counter = 0.
    
    self.phi_desired = 0.
    self.phi_rate_desired = 0.
    self.theta_desired = 0.
    self.theta_rate_desired = 0.
    
    #roll
    self.phi = 0.
    
    #pitch
    self.theta = 0.
    
    #yaw
    self.psi = 0.
    
    self.ref_traj_sw_leg = np.zeros((8,))
    self.ref_traj_st_leg = np.zeros((8,))
    
    self.impact_filter_alpha = 0.9
    self.impact_filter_thrshld = 0.7
    self.impact_left_filter_mmry = 0.
    self.impact_right_filter_mmry = 0.
    
    self.impact_delay_timer_active = False
    self.impact_delay_timer_counter = 0 
    self.impact_delay_timer_buffer = False
    self.impact_delay_timer_count = 5
    
    self.steps_counter = 0
    
    
    self.states_normal_bias = np.array([
        -0.25,
        0.0,
        -0.5,
        0.0,
        -0.25,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
        ])
    
    self.states_normal_multp = np.array([
        0.666666667,
        1.666666667,
        0.333333333,
        0.833333333,
        0.222222222,
        0.5,
        1.0, #0.159154943,
        1.0, #0.318309886,
        1.0, #0.159154943,
        1.0, #0.033333333,
        1.0, #0.025,
        1.0 #0.033333333
        ])
    
    self.states_normal_up_clip = np.array([
        1.0, 
        0.3,
        2.0,
        0.6,
        2.5,
        1.0,
        0.5, #np.pi, 
        0.5, #np.pi/2,
        0.5, #np.pi,
        2.0, #15.0,
        2.0, #20.0,
        2.0 #15.0
        ])
    
    self.states_normal_low_clip = np.array([
        -0.5,
        -0.3,
        -1.0,
        -0.6,
        -2.0,
        -1.0,
        -0.5, #np.pi,
        -0.5, #np.pi/2,
        -0.5, #np.pi,
        -2.0, #15.0,
        -2.0, #20.0,
        -2.0 #15.0
        ])
    
    self.countert=0
    self.first_tick = True
    
    self.first_tick_ = True

    
    
    
    
  def calculate_phi_theta_psi(self):
    qpos = np.copy(self.sim.qpos())
    qw,qx,qy,qz = qpos[3:7]
    # roll (x-axis rotation)
    sinr_cosp = 2 * (qw * qx + qy * qz)
    cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
    self.phi = np.arctan2(sinr_cosp, cosr_cosp)
    
    # pitch (y-axis rotation)
    sinp = 2 * (qw * qy - qz * qx)
    if np.abs(sinp) >= 1:
        self.theta = np.copysign(np.pi / 2, sinp) # use 90 degrees if out of range
    else:
        self.theta = np.arcsin(sinp)
    
    # yaw (z-axis rotation)
    siny_cosp = 2 * (qw * qz + qx * qy)
    cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
    self.psi = np.arctan2(siny_cosp, cosy_cosp)

    
  def set_step_start_end_trajectories(self):
    qpos = np.copy(self.sim.qpos()).reshape(-1,1)[self.pos_idx]
    qvel = np.copy(self.sim.qvel()).reshape(-1,1)[self.vel_idx]
    if self.left_leg_swinging == False:
        self.start_traj_sw_leg[:4] = qpos[5:-1]
        self.start_traj_sw_leg[4:] = qvel[5:-1]
        self.end_traj_sw_leg[:4] = qpos[:4]
        self.end_traj_sw_leg[4:] = qvel[:4]
    else:
        self.start_traj_sw_leg[:4] = qpos[:4]
        self.start_traj_sw_leg[4:] = qvel[:4]
        self.end_traj_sw_leg[:4] = qpos[5:-1]
        self.end_traj_sw_leg[4:] = qvel[5:-1]
    
    
  # Generates speed and position trajectories basically for all the motors of the swinging leg except for the ankle's motor.
  # The function also generates the trajectory for the hip motors (roll and pitch) of the stance leg in the reverse direction 
  # of the swing leg.
  def process_trajectories(self,alphas):
    if self.first_tick:
        # print("first Tick")
        self.step_start_time = self.sim.time()
        self.set_step_start_end_trajectories()
        self.first_tick = False
    
    taw = (self.sim.time() - self.step_start_time)/self.step_time
    if np.abs(taw)<=0.0014:
        taw=0
    if np.abs(taw-0.5)<=0.0014:
        taw=0.5
    if taw>=1:
        taw = 1.0
        self.step_start_time = self.sim.time() + 0.001
        self.left_leg_swinging = not self.left_leg_swinging
        self.set_step_start_end_trajectories()
        self.steps_counter += 1
    self.taw = taw
    taws = np.power(1.0 - taw,np.arange(5,-1,-1)) * np.power(taw,np.arange(6))
    taws *= np.array([1.0, 5, 10.0, 10.0, 5.0, 1.0])
    #max_values = np.array([1., 0.4096, 0.3456, 0.3456, 0.4096, 1.])
    taws = taws.reshape(-1,1)
    
    #print("taw taws: " + str([taw,taws]))
    #print("taw : " + str(taw))
    
    alphas = alphas.reshape(8,-1)
    #alphas 8x4
    # first four raws are for position 
    # 1) Roll (different configuration)
    # 2) Yaw  (different configuration)
    # 3) Pitch (same configuration)
    # 4) Knee (same configuration)
    # second four raws are for velocities
    # the same as above
    # (same configuration for all legs)
    
    # if self.left_leg_swinging == False:
    #     alphas[:2] = 1.0 - alphas[:2]
    #     alphas[:4] *= self.joint_gain[5:-1,:]
    #     alphas[:4] += self.joint_offset[5:-1,:]
    # else:
    alphas[:4] *= self.joint_gain[:4,:]
    alphas[:4] += self.joint_offset[:4,:]
    
    alphas[4:] *= 2*self.max_joint_speed
    alphas[4:] -= self.max_joint_speed
    alphas = np.concatenate((self.start_traj_sw_leg,alphas,self.end_traj_sw_leg),axis=1)
    
    # swinging leg 
    # 1) Roll Pos
    # 2) Yaw  Pos
    # 3) Pitch Pos
    # 4) Knee Pos
    # 5) Roll Vel
    # 6) Yaw Vel
    # 7) Pitch Vel
    # 8) Knee Vel
    self.ref_traj_sw_leg = np.dot(alphas,taws).reshape(-1)
    
    #print("taw,swr,str: " + str([taw,self.ref_traj_sw_leg[0],self.ref_traj_st_leg[0]]))
    
    #stance leg will have the mirrored pos and vel trajectories for 
    #hip (roll, pitch and yaw)
    #knee's motor will stay still
    
    hip_joints = np.r_[0:3,4:7]
    self.ref_traj_st_leg[hip_joints] = self.start_traj_sw_leg[hip_joints].reshape(-1,) - self.ref_traj_sw_leg[hip_joints] + self.end_traj_sw_leg[hip_joints].reshape(-1,)
    self.ref_traj_st_leg[3] = self.end_traj_sw_leg[3]
    self.ref_traj_st_leg[-1] = 0
    #print("taw pitch: " + str([taw,self.ref_traj_st_leg[2]]))
    
  # Kd length of 5
  # Kfp length of 4
  # Kt length of 4
  def process_pd_gains(self,pd_gains):
    self.D = pd_gains[:5] * self.D_max
    self.Kfp = pd_gains[5:9] * self.Kfp_max
    self.Kt = pd_gains[9:] * self.Kt_max
    # self.D[2] *= 1.8


    # calculate the average of :
    # self.v_x_avg
    # self.v_y_avg
    # self.e_v_x_avg
    # self.e_v_y_avg
  def process_averages(self):
    qvel = np.copy(self.sim.qvel())
    
    self.v_x_sum += qvel[0]
    self.v_x_sums.append(qvel[0])
    if len(self.v_x_sums) > int(self.step_time*1000.0):
        self.v_x_sum -= self.v_x_sums.pop(0)
    self.v_x_avg = self.v_x_sum/len(self.v_x_sums)

    self.v_y_sum += qvel[1]
    self.v_y_sums.append(qvel[1])
    if len(self.v_y_sums) > int(self.step_time*1000.0):
        self.v_y_sum -= self.v_y_sums.pop(0)
    self.v_y_avg = self.v_y_sum/len(self.v_y_sums)

    
    self.v_x_e_sum += self.v_x_desired - self.v_x_avg
    self.v_x_e_sums.append(self.v_x_desired - self.v_x_avg)
    if len(self.v_x_e_sums) > int(self.step_time*1000.0):
        self.v_x_e_sum -= self.v_x_e_sums.pop(0)
    self.e_v_x_avg = self.v_x_e_sum/len(self.v_x_e_sums)

    self.v_y_e_sum += self.v_y_desired - self.v_y_avg
    self.v_y_e_sums.append(self.v_y_desired - self.v_y_avg)
    if len(self.v_y_e_sums) > int(self.step_time*1000.0):
        self.v_y_e_sum -= self.v_y_e_sums.pop(0)
    self.e_v_y_avg = self.v_y_e_sum/len(self.v_y_e_sums)
    
        
    if self.taw == 0.5:
        self.v_x_k_1 = self.v_x_k
        self.v_y_k_1 = self.v_y_k
        self.v_x_k = self.v_x_avg
        self.v_y_k = self.v_y_avg
    
    
    
  def hzd_regulations(self):
    Kpx, Kdx, Kpy, Kdy = self.Kfp
    Kproll, Kdroll, Kppitch, Kdpitch = self.Kt
    
    self.delta_sw_hpitch = Kpx * (self.v_x_k - self.v_x_desired) + Kdx * (self.v_x_k - self.v_x_k_1)
    self.delta_sw_hroll = Kpy * (self.v_y_k - self.v_y_desired) + Kdy * (self.v_y_k - self.v_y_k_1)
    
    self.u_st_hroll = Kproll * (self.phi - self.phi_desired) + Kdroll * (self.sim.qvel()[3] - self.phi_rate_desired)
    self.u_st_hpitch = Kppitch * (self.theta - self.theta_desired) + Kdpitch * (self.sim.qvel()[4] - self.theta_rate_desired)

    self.gamma_sw_foot = self.theta - 1.099557429
    
  # when foot is on the ground foot position = 0.005646181489023121
  # when force > 0.015 robot is stepping on it
  def check_legs_impact(self):
    qpos = np.copy(self.sim.qpos())
    leftHeelSpring = qpos[17]
    rightHeelSpring = qpos[31]
    pos = np.zeros((6,))
    self.sim.foot_pos(pos)
    zPosLeft = pos[2]
    zPosRight = pos[-1]
    #print("rightHeelSpringc "  + str(rightHeelSpring))
    #print("zPosRight "  + str(zPosRight))
    
    steppingOnLeftLeg = np.abs(leftHeelSpring) > 0.015 and zPosLeft < 0.0065
    steppingOnRightLeg = np.abs(rightHeelSpring) > 0.015 and zPosRight < 0.0065
    
    #print("steppingOnLeftLeg "  + str(steppingOnLeftLeg))
    #print("steppingOnRightLeg "  + str(steppingOnRightLeg))
    
    left_filter_out = self.impact_filter_alpha * float(steppingOnLeftLeg) + (1 - self.impact_filter_alpha) * self.impact_left_filter_mmry
    right_filter_out = self.impact_filter_alpha * float(steppingOnRightLeg) + (1 - self.impact_filter_alpha) * self.impact_right_filter_mmry
    
    if left_filter_out >= self.impact_filter_thrshld and self.impact_left_filter_mmry < self.impact_filter_thrshld:
        self.step_start_time = self.sim.time()
        self.impact_delay_timer_active = True
        self.impact_delay_timer_counter = 0 
        self.impact_delay_timer_buffer = False
    
    if right_filter_out >= self.impact_filter_thrshld and self.impact_right_filter_mmry < self.impact_filter_thrshld:
        self.step_start_time = self.sim.time()
        self.impact_delay_timer_active = True
        self.impact_delay_timer_counter = 0 
        self.impact_delay_timer_buffer = True
    
    self.impact_delay_timer()
    self.impact_left_filter_mmry = left_filter_out
    self.impact_right_filter_mmry = right_filter_out


  # the left_leg_swinging next value is stored in impact_delay_timer_buffer
  # when the time comes the value is moved to left_leg_swinging
  def impact_delay_timer(self):
    if self.impact_delay_timer_active:
        self.impact_delay_timer_counter +=1
        if self.impact_delay_timer_counter >= self.impact_delay_timer_count:
            self.left_leg_swinging = self.impact_delay_timer_buffer
            self.steps_counter += 1
            self.impact_delay_timer_counter = 0
            self.impact_delay_timer_active = False

  def step_simulation(self):
    self.u = pd_in_t()
    for i in range(5):
        self.u.leftLeg.motorPd.pGain[i]  = self.P[i]
        self.u.rightLeg.motorPd.pGain[i] = self.P[i]
    
        self.u.leftLeg.motorPd.dGain[i]  = self.D[i]
        self.u.rightLeg.motorPd.dGain[i] = self.D[i]
    
        self.u.leftLeg.motorPd.torque[i]  = 0 # Feedforward torque
        self.u.rightLeg.motorPd.torque[i] = 0 
    
    if self.left_leg_swinging:
        self.u.rightLeg.motorPd.pGain[4]=0
        self.u.rightLeg.motorPd.dGain[4]=0
        self.u.leftLeg.motorPd.pGain[4] = np.clip(self.gamma_sw_foot,self.joints_lower_limit[4],self.joints_upper_limit[4])
        for i in range(4):
            self.u.leftLeg.motorPd.pTarget[i]  = self.ref_traj_sw_leg[i]
            self.u.leftLeg.motorPd.dTarget[i]  = self.ref_traj_sw_leg[i+4]
            
            self.u.rightLeg.motorPd.pTarget[i] = self.ref_traj_st_leg[i]
            self.u.rightLeg.motorPd.dTarget[i] = self.ref_traj_st_leg[i+4]
            
        self.u.leftLeg.motorPd.pTarget[0] += self.delta_sw_hroll
        self.u.leftLeg.motorPd.pTarget[2] += self.delta_sw_hpitch

        self.u.rightLeg.motorPd.pTarget[0] += self.u_st_hroll
        self.u.rightLeg.motorPd.pTarget[2] += self.u_st_hpitch
        
    else:
        self.u.leftLeg.motorPd.pGain[4]=0
        self.u.leftLeg.motorPd.dGain[4]=0
        self.u.rightLeg.motorPd.pGain[4] = np.clip(self.gamma_sw_foot,self.joints_lower_limit[9],self.joints_upper_limit[9])
        for i in range(4):
            self.u.rightLeg.motorPd.pTarget[i]  = self.ref_traj_sw_leg[i]
            self.u.rightLeg.motorPd.dTarget[i]  = self.ref_traj_sw_leg[i+4]
            
            self.u.leftLeg.motorPd.pTarget[i] = self.ref_traj_st_leg[i]
            self.u.leftLeg.motorPd.dTarget[i] = self.ref_traj_st_leg[i+4]
        self.u.rightLeg.motorPd.pTarget[0] += self.delta_sw_hroll
        self.u.rightLeg.motorPd.pTarget[2] += self.delta_sw_hpitch

        self.u.leftLeg.motorPd.pTarget[0] += self.u_st_hroll
        self.u.leftLeg.motorPd.pTarget[2] += self.u_st_hpitch
    for i in range(4):
        self.u.leftLeg.motorPd.pTarget[i] = np.clip(self.u.leftLeg.motorPd.pTarget[i],self.joints_lower_limit[i],self.joints_upper_limit[i])
        self.u.leftLeg.motorPd.dTarget[i] = np.clip(self.u.leftLeg.motorPd.dTarget[i],-self.max_joint_speed[i],self.max_joint_speed[i])

        self.u.rightLeg.motorPd.pTarget[i]  = np.clip(self.u.rightLeg.motorPd.pTarget[i],self.joints_lower_limit[i+5],self.joints_upper_limit[i+5])
        self.u.rightLeg.motorPd.dTarget[i]  = np.clip(self.u.rightLeg.motorPd.dTarget[i],-self.max_joint_speed[i],self.max_joint_speed[i])
    
    # qpos = np.copy(self.sim.qpos()).reshape(-1,1)[self.pos_idx]
    # print("qpos lp,lk,rp,rk: " + str([qpos[[2,3,7,8]]]))
    # print("swing:r,y,p,k,speeds, dswr,dswp: " + str([self.ref_traj_sw_leg,self.delta_sw_hroll,self.delta_sw_hpitch]))
    
    #right leg pitch and knee joints' position
    # print("err rght p,k:" + str(self.ref_traj_sw_leg[[2,3]] - qpos[[7,8]][:,0]))
    
    #right leg roll and yaw joints' positions
    # print("err rght r,y:" + str(self.ref_traj_sw_leg[[0,1]] - qpos[[5,6]][:,0]))

    # print("stnc:r,y,p,k,speeds, dstr,dstp: " + str([self.ref_traj_st_leg,self.u_st_hroll,self.u_st_hpitch]))
    self.cassie_state = self.sim.step_pd(self.u)

  def step(self, action):
      
    #print("min,max actions: " + str(np.max(action)) + ", " + str(np.min(action)))
    action = np.clip(action, 0.,1.)
    alphas = action[:32]
    pd_gains = action[32:]
    #self.check_legs_impact()
    
    #----------------------------------------------------------------------------change this before training
    # if self.first_tick_:
    # self.qpossss = np.copy(self.sim.qpos()).reshape(-1,1)[self.pos_idx]
    self.calculate_phi_theta_psi()
    self.process_trajectories(alphas)
    self.process_pd_gains(pd_gains)
    self.process_averages()
    self.hzd_regulations()
    # self.first_tick_ = False
    
    #self.P = np.array([100,  100,  88,  96,  50])
    # self.P = np.array([250,  280,  120,  250,  100])
    #self.D = np.array([3.0, 12.0, 20.0, 0.1, 5.0])
    #self.D = np.array([2.58561313,7.32490808, 45.0,3.82002443,  3.99056321])
    # self.D = np.array([45.0,35.0, 45.0,20.0,  20.0])

    
    for _ in range(self.simrate):
        self.step_simulation()
    
    height = self.sim.qpos()[2]
    
    self.time  += 1
    # self.phase += self.phase_add
    
    # if self.phase > self.phaselen:
    #     self.phase = 0
    #     self.counter += 1
    
    ft_pos = np.zeros((6,))
    self.sim.foot_pos(ft_pos)
    foot_distance = np.linalg.norm(ft_pos[:2]-ft_pos[3:5])
    
    # Early termination
    done = not(height > 0.75 and height < 1.1) or \
        not(foot_distance>0.05) or \
        not(np.abs(self.psi)<0.5) or \
        not(np.abs(self.phi)<0.5) or \
        not(np.abs(self.theta)<0.5) or \
        not(self.steps_counter<10000)
        
    
    reward = self.compute_reward()
    
    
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
    #print("step:rwrd,done,times,time,#stps: " + str([reward,done,self.time,self.sim.time(),self.steps_counter]))
    # print("D,Kfp,Kt: " + str([self.D,self.Kfp,self.Kt]))
    #print("rwrd,done,#stps: " + str([reward,done,self.steps_counter]))
    
    # print("knee trq l,r: " + str([self.cassie_state.motor.torque[3],self.cassie_state.motor.torque[8]]))
    
    
    #print("roll,yaw,pitch,nr,ny,np: " + str([self.phi,self.psi,self.theta,self.get_full_state()[6],self.get_full_state()[8],self.get_full_state()[7]]))
    
    if self.steps_counter==9900:
        print("Successfully walked for 9900 steps.")
    
    return self.get_full_state(), reward, done, {}

  def reset(self):
    self.phase = random.randint(0, self.phaselen)
    self.time = 0
    self.counter = 0
    
    qpos = self.qpos_init
    qvel = self.qvel_init
    
    self.sim.set_qpos(qpos)
    self.sim.set_qvel(qvel)
    
    self.steps_counter = 0
    
    self.first_tick = True
    
    # Randomize dynamics:
    if self.dynamics_randomization:
        damp = self.default_damping
        weak_factor = 0.5
        strong_factor = 1.5
        pelvis_damp_range = [[damp[0], damp[0]], 
                             [damp[1], damp[1]], 
                             [damp[2], damp[2]], 
                             [damp[3], damp[3]], 
                             [damp[4], damp[4]], 
                             [damp[5], damp[5]]]                 # 0->5
    
        hip_damp_range = [[damp[6]*weak_factor, damp[6]*strong_factor],
                          [damp[7]*weak_factor, damp[7]*strong_factor],
                          [damp[8]*weak_factor, damp[8]*strong_factor]]  # 6->8 and 19->21
    
        achilles_damp_range = [[damp[9]*weak_factor,  damp[9]*strong_factor],
                               [damp[10]*weak_factor, damp[10]*strong_factor], 
                               [damp[11]*weak_factor, damp[11]*strong_factor]] # 9->11 and 22->24
    
        knee_damp_range     = [[damp[12]*weak_factor, damp[12]*strong_factor]]   # 12 and 25
        shin_damp_range     = [[damp[13]*weak_factor, damp[13]*strong_factor]]   # 13 and 26
        tarsus_damp_range   = [[damp[14], damp[14]]]             # 14 and 27
        heel_damp_range     = [[damp[15], damp[15]]]                           # 15 and 28
        fcrank_damp_range   = [[damp[16]*weak_factor, damp[16]*strong_factor]]   # 16 and 29
        prod_damp_range     = [[damp[17], damp[17]]]                           # 17 and 30
        foot_damp_range     = [[damp[18]*weak_factor, damp[18]*strong_factor]]   # 18 and 31
    
        side_damp = hip_damp_range + achilles_damp_range + knee_damp_range + shin_damp_range + tarsus_damp_range + heel_damp_range + fcrank_damp_range + prod_damp_range + foot_damp_range
        damp_range = pelvis_damp_range + side_damp + side_damp
        damp_noise = [np.random.uniform(a, b) for a, b in damp_range]
    
        hi = 1.3
        lo = 0.7
        m = self.default_mass
        pelvis_mass_range      = [[lo*m[1],  hi*m[1]]]  # 1
        hip_mass_range         = [[lo*m[2],  hi*m[2]],  # 2->4 and 14->16
                                  [lo*m[3],  hi*m[3]], 
                                  [lo*m[4],  hi*m[4]]] 
    
        achilles_mass_range    = [[lo*m[5],  hi*m[5]]]  # 5 and 17
        knee_mass_range        = [[lo*m[6],  hi*m[6]]]  # 6 and 18
        knee_spring_mass_range = [[lo*m[7],  hi*m[7]]]  # 7 and 19
        shin_mass_range        = [[lo*m[8],  hi*m[8]]]  # 8 and 20
        tarsus_mass_range      = [[lo*m[9],  hi*m[9]]]  # 9 and 21
        heel_spring_mass_range = [[lo*m[10], hi*m[10]]] # 10 and 22
        fcrank_mass_range      = [[lo*m[11], hi*m[11]]] # 11 and 23
        prod_mass_range        = [[lo*m[12], hi*m[12]]] # 12 and 24
        foot_mass_range        = [[lo*m[13], hi*m[13]]] # 13 and 25
    
        side_mass = hip_mass_range + achilles_mass_range \
                    + knee_mass_range + knee_spring_mass_range \
                    + shin_mass_range + tarsus_mass_range \
                    + heel_spring_mass_range + fcrank_mass_range \
                    + prod_mass_range + foot_mass_range
    
        mass_range = [[0, 0]] + pelvis_mass_range + side_mass + side_mass
        mass_noise = [np.random.uniform(a, b) for a, b in mass_range]
    
        delta_y_min, delta_y_max = self.default_ipos[4] - 0.07, self.default_ipos[4] + 0.07
        delta_z_min, delta_z_max = self.default_ipos[5] - 0.04, self.default_ipos[5] + 0.04
        com_noise = [0, 0, 0] + [np.random.uniform(-0.25, 0.06)] + [np.random.uniform(delta_y_min, delta_y_max)] + [np.random.uniform(delta_z_min, delta_z_max)] + list(self.default_ipos[6:])
    
        self.sim.set_dof_damping(np.clip(damp_noise, 0, None))
        self.sim.set_body_mass(np.clip(mass_noise, 0, None))
        self.sim.set_body_ipos(com_noise)
    else:
        self.sim.set_dof_damping(self.default_damping)
        self.sim.set_body_mass(self.default_mass)
        self.sim.set_body_ipos(self.default_ipos)
    
    self.sim.set_const()
    
    self.cassie_state = self.sim.step_pd(self.u)
    if np.random.rand() > 0.4:
        self.v_x_desired = np.random.uniform(-0.5, 1.0)
        self.v_y_desired = 0.
    else:
        self.v_x_desired = 0.
        self.v_y_desired = np.random.uniform(-0.3, 0.3)
    
    #print("Robot state is reset")
    self.left_leg_swinging = False
    self.D   = np.array([45.0, 35.0, 45.0, 20.0, 20.0])
    self.Kfp = np.array([15.0, 6.0, 19.0, 2.0])
    self.Kt  = np.array([9.0, 9.0, 9.0, 9.0])
    
    self.v_x_avg = 0.
    self.v_y_avg = 0.
    self.e_v_x_avg = 0.
    self.e_v_y_avg = 0.
        
    self.v_x_k = 0.
    self.v_y_k = 0.
    self.v_x_k_1 = 0. 
    self.v_y_k_1 = 0.

    self.v_x_sum = 0.
    self.v_y_sum = 0.
    self.v_x_e_sum = 0.
    self.v_y_e_sum = 0.
    self.v_x_sums = []
    self.v_y_sums = []
    self.v_x_e_sums = []
    self.v_y_e_sums = []

    
    # print("reset")
    
    return self.get_full_state()

  def compute_reward(self):
    qpos = np.copy(self.sim.qpos())
    qvel = np.copy(self.sim.qvel())
    
    ref_pos = np.zeros((10,))
    ref_vel = np.zeros((10,))
    motor_torques = np.zeros((10,))
    for i in range(5):
        ref_pos[i] = self.u.leftLeg.motorPd.pTarget[i]
        ref_vel[i] = self.u.leftLeg.motorPd.dTarget[i]
        ref_pos[i+5] = self.u.rightLeg.motorPd.pTarget[i]
        ref_vel[i+5] = self.u.rightLeg.motorPd.dTarget[i]
        
        motor_torques[i] = self.cassie_state.motor.torque[i]
        motor_torques[i+5] = self.cassie_state.motor.torque[i+5]
    
    
    
    # each joint pos
    weight = np.array([0.15, 0.15, 0.1, 0.05, 0.05, 0.15, 0.15, 0.1, 0.05, 0.05])
    
    joint_error = np.sum(weight * np.square(ref_pos - qpos[self.pos_idx]))
    joint_vel_error = np.sum(weight * np.square(ref_vel - qvel[self.vel_idx]))
    
    #print("ref,act pos: " + str(ref_pos) + ", " + str(qpos[self.pos_idx]))
    
    #print("swr,swp,str,stp: "+str(np.array([self.delta_sw_hroll,self.delta_sw_hpitch,self.u_st_hroll,self.u_st_hpitch])))
    
    #same as the motors input (with a scale)
    motor_torques_punishment = np.sum(weight * np.square(motor_torques))
    
    
    
    #forward_diff = 15.0 * np.abs(qvel[0] - self.v_x_desired)
    forward_diff = np.square(qvel[0] - self.v_x_desired)
    if forward_diff < 0.05:
       forward_diff = 0
    
    #lateral_diff = 100.0 * np.abs(qvel[1] - self.v_y_desired)
    lateral_diff = np.square(qvel[1] - self.v_y_desired)
    if lateral_diff < 0.03:
      lateral_diff = 0   
    
    # straight_diff = np.abs(qpos[1])
    # if straight_diff < 0.05:
    #   straight_diff = 0
    
    #foot placement reward
    ft_pos = np.zeros((6,))
    self.sim.foot_pos(ft_pos)
    foot_distance = np.linalg.norm(ft_pos[:2]-ft_pos[3:5])
    foot_distance_error = 0.
    if foot_distance > 0.4:
        foot_distance_error = (foot_distance-0.4)**2
    elif foot_distance < 0.2:
        foot_distance_error = 30.0 * (foot_distance-0.2)**2
    #foot_distance_error *= 1500.0
    # else:
    #     foot_distance_error = 0*(foot_distance-0.3)**2


    #pelvis height reward
    pelvis_height = qpos[2]
    pelvis_height_error = 0.
    if pelvis_height < 0.90:
        pelvis_height_error = (pelvis_height-0.90)**2
    elif pelvis_height > 1.05:
        pelvis_height_error = (pelvis_height-1.05)**2
    #pelvis_height_error *= 1500.0
    
    
    #COM reward
    distance = 0.1
    s = (ft_pos[:2] + ft_pos[3:5])/2
    r = np.linalg.norm(s - qpos[:2])
    if r < distance:
        COM_reward = np.clip(0.05/(r+np.finfo(float).eps),0.,1.)
    else:
        COM_reward = np.clip(0.03/(r+np.finfo(float).eps),0.,1.)



    # for i, j in enumerate(self.pos_idx):
    #     target = ref_pos[j]
    #     actual = qpos[j]
        
    #     joint_error += 30 * weight[i] * (target - actual) ** 2
    

    
    # straight_diff = np.abs(qpos[1])
    # if straight_diff < 0.05:
    #   straight_diff = 0
    
    
    # actual_q = qpos[3:7]
    # target_q = [1, 0, 0, 0]
    # orientation_error = 5 * (1 - np.inner(actual_q, target_q) ** 2)
    
    # # left and right shin springs
    # for i in [15, 29]:
    #     target = ref_pos[i]
    #     actual = qpos[i]
    
    #     spring_error += 1000 * (target - actual) ** 2      
    
    #print("r:avel,a,vx,vy,fd,com,h,u" + str(np.array([joint_vel_error,joint_error,forward_diff,lateral_diff,foot_distance_error,COM_reward,pelvis_height_error,motor_torques_punishment])))
    #print("err:fd,com,h" + str(np.array([foot_distance,r,pelvis_height])))
    
    
    errors = np.array([motor_torques_punishment, # 0.008
                       joint_vel_error, # 3.0
                       joint_error, # 30.0
                       forward_diff, # 15.0
                       lateral_diff, # 100.0
                       foot_distance_error, # 1500.0
                       COM_reward, # 1500.0
                       pelvis_height_error]) # 1500.0
    
    errors_weights = np.array([0.00008, #0.008,
                               0.7, #3.0,
                               1.0, #10.0, #30.0,
                               0.3, #5.0, #15.0,
                               5.0,
                               1.0, #1500.0,
                               1.0, #1500.0,
                               50.0]) #1500.0]) * 0.5
    
    
    exp_weights = np.array([0.100,
                            0.100,
                            0.200,
                            0.200,
                            0.200,
                            0.075,
                            0.075,
                            0.050]) 
    
    
    reward = exp_weights * np.exp( - errors * errors_weights)
    
    
    #print("r,s : " + str(reward) + ", " + str(np.sum(reward)))
    
    reward = np.sum(reward)
    
    # reward = 0.000 + \
    #          0.100 * np.exp(-motor_torques_punishment) + \
    #          0.100 * np.exp(-joint_vel_error) + \
    #          0.200 * np.exp(-joint_error) +       \
    #          0.200 * np.exp(-forward_diff) +      \
    #          0.200 * np.exp(-lateral_diff) +      \
    #          0.075 * np.exp(-foot_distance_error) + \
    #          0.075 * np.exp(-COM_reward) + \
    #          0.050 * np.exp(-pelvis_height_error)
    
    #print("r: " + str(reward))
    #print("errors: " + str(errors))
    
    return reward

  def get_damping(self):
    return np.array(self.sim.get_dof_damping())

  def get_mass(self):
    return np.array(self.sim.get_body_mass())

  def get_ipos(self):
    return np.array(self.sim.get_body_ipos()[3:6])

  # get the corresponding state from the reference trajectory for the current phase
  def get_ref_state(self, phase=None):
    if phase is None:
        phase = self.phase
    
    if phase > self.phaselen:
        phase = 0
    
    pos = np.copy(self.trajectory.qpos[phase * self.simrate])
    
    ###### Setting variable speed  #########
    pos[0] *= self.speed
    pos[0] += (self.trajectory.qpos[-1, 0] - self.trajectory.qpos[0, 0]) * self.counter * self.speed
    ######                          ########
    
    # setting lateral distance target to 0
    # regardless of reference trajectory
    pos[1] = 0
    
    vel = np.copy(self.trajectory.qvel[phase * self.simrate])
    vel[0] *= self.speed
    
    return pos, vel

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
    
    #clip at -0.5 to 1.0
    #self.v_x_desired
    
    #clip at -0.3 to 0.3
    #self.v_y_desired
    
    #clip at -1.0 to 2.0
    #self.v_x_avg
    
    #clip at -0.6 to 0.6
    #self.v_y_avg
    
    #clip at -2.0 to 2.5
    #self.e_v_x_avg
    
    #clip at -1.0 to 1.0
    #self.e_v_y_avg
    
    #roll: range form -pi to pi
    #self.phi
    
    #pitch range from -pi/2 to pi/2
    #self.theta
    
    #yaw: range from -pi to pi
    #self.psi
    
    #qvel[3] clip at 15
    #qvel[4] clip at 20.0
    #qvel[5] clip at 15.0
    
    return states

  def render(self):
    if self.vis is None:
        self.vis = CassieVis(self.sim, "./cassie/cassiemujoco/cassie.xml")
    
    return self.vis.draw(self.sim)
