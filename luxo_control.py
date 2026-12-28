import mujoco
import mujoco.viewer
import numpy as np
import time
import sympy as sp
from math import sin, cos, pi, ceil

# Load model from XML file
model = mujoco.MjModel.from_xml_path("luxo_model.xml")
data = mujoco.MjData(model)

# Function to compute the CoM Velocity Jacobian
# Inputs: 
# Current joint values q (rads)
# Joint lengths L (m)
# Joint masses M (kg)

def Jv(q, L, M):
    l1, l2, l3 = L
    m1, m2, m3, m4 = M
    Mt = m1 + m2 + m3 + m4

    A =  l1 * (0.5 *m2 + m3 + m4) / Mt
    B = l2 * (0.5 * m3 + m4) / Mt
    C =  (l3 * 0.5 * m4) / Mt

    a = np.cumsum(q)  # absolute angles: T1, T1+T2, T1+T2+T3
    r = np.array([A, B, C])
    x = r * np.cos(a)
    y = -r * np.sin(a)

    # column j sums the terms from link j outward
    return np.array([
        np.cumsum(x[::-1])[::-1],
        np.cumsum(y[::-1])[::-1],
    ],dtype=float)

with mujoco.viewer.launch_passive(model, data) as viewer:

    # Useful helper functions
    def set_pose(pose):
        data.qpos[7:10] = pose
        mujoco.mj_forward(model, data)
    
    def get_joint_values():
        q = np.array((float(data.joint('joint1').qpos),float(data.joint('joint2').qpos),(float(data.joint('joint3').qpos))))
        qd = np.array((float(data.joint('joint1').qvel),float(data.joint('joint2').qvel),(float(data.joint('joint3').qvel))))
        return q, qd

    class PID_Controller:
        def __init__(self, kp, ki, kd):
            self.integral = 0.0 
            self.kp, self.ki, self.kd = kp, ki, kd
            self.integral_limit = 5.0
            self.dt = model.opt.timestep

        def control(self, q, qd, qdes):
            # Clamp integral term
            if self.integral > 0.0:
                ui = min(self.integral_limit, self.integral)
            else:
                ui = max(-1.0 * self.integral_limit, self.integral)

            u = self.kp * (qdes - q) + self.ki * ui + self.kd * qd
            self.integral += self.dt * (qdes - q)
            return u

    # linearly move to a desired pose in joint space, optionally in a set time t
    def move_to_pose(q_des, t = None, num_steps=100):
        q0 = np.array((float(data.joint('joint1').qpos),float(data.joint('joint2').qpos),(float(data.joint('joint3').qpos))))
        
        trajectory = []

        # Create and execute trajectory with linear distance between each waypoint
        if t == None:
            for i in range(num_steps):
                trajectory.append([q0[0] + i* (q_des [0] - q0[0])/num_steps, q0[1] + i* (q_des [1] - q0[1])/num_steps, q0[2] + i* (q_des [2] - q0[2])/num_steps,])

            for waypoint in trajectory:
                q, qd = get_joint_values()
                angle_tol = 0.1
                while((abs(q[0]-waypoint[0]) > angle_tol) or (abs(q[1]-waypoint[1]) > angle_tol) or (abs(q[2]-waypoint[2]) > angle_tol)):
                            
                    q, qd = get_joint_values()
                    data.ctrl[0] = joint_1_pid.control(q[0], qd[0], waypoint[0]) + data.qfrc_bias[6]
                    data.ctrl[1] = joint_2_pid.control(q[1], qd[1], waypoint[1]) + data.qfrc_bias[7]
                    data.ctrl[2] = joint_3_pid.control(q[2], qd[2], waypoint[2]) + data.qfrc_bias[8]
            
                    mujoco.mj_step(model, data)
                    viewer.sync()
                    time.sleep(dt)

        # Create and execute a trajectory to be executed in time t
        else:
            for i in range(round(t/dt)):
                trajectory.append([q0[0] + i*dt* (q_des [0] - q0[0]), q0[1] + i*dt* (q_des [1] - q0[1]), q0[2] + i*dt* (q_des [2] - q0[2]),])

            for waypoint in trajectory:
                q, qd = get_joint_values()
                data.ctrl[0] = joint_1_pid.control(q[0], qd[0], waypoint[0]) + data.qfrc_bias[6]
                data.ctrl[1] = joint_2_pid.control(q[1], qd[1], waypoint[1]) + data.qfrc_bias[7]
                data.ctrl[2] = joint_3_pid.control(q[2], qd[2], waypoint[2]) + data.qfrc_bias[8]
                
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt)

    # Perform a jump at the desired acceleration vector
    def jump(a_des, dt, q0, N):
        
        trajectory = [q0]
        qi = np.array((q0))
        a_des = np.array((a_des))
        v = np.array(([0.0, 0.0]))

        q_min = np.array([-1.57, -3.14, -3.14])   
        q_max = np.array([ 1.57,  3.14,  3.14])

        # Generate trajectory
        for i in range(N+1):
            
            v += a_des * dt
            qd = np.linalg.pinv(Jv(trajectory[i], [0.6, 0.6, 0.3], [2.0, 1.0, 1.5, 1.5])) @ v

            qi = np.clip(qi + qd.copy() * dt, q_min, q_max)  #clamp joint angles
            if (qi.copy()[0] < 0.025):
                break
                
            trajectory.append(qi.copy())

        for waypoint in trajectory:
            q, qd = get_joint_values()

            data.ctrl[0] = joint_1_pid.control(q[0], qd[0], waypoint[0]) + data.qfrc_bias[6]
            data.ctrl[1] = joint_2_pid.control(q[1], qd[1], waypoint[1]) + data.qfrc_bias[7]
            data.ctrl[2] = joint_3_pid.control(q[2], qd[2], waypoint[2]) + data.qfrc_bias[8]

            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(dt)

    # Initial Pose
    mujoco.mj_resetData(model, data)
    q0 = [1.2, -2.5, 2.5]
    set_pose(q0)
    
    while viewer.is_running():
        dt = model.opt.timestep

        # Create PID controller objects with gains
        joint_1_pid = PID_Controller(74.0, 8.0, -4.8)
        joint_2_pid = PID_Controller(21.0, 9.0, -1.0)
        joint_3_pid = PID_Controller(11.0, 2.0, -0.4)

        # Find a way to determine the desired acceleration vector to produce controlled jump
        # Perform Jump
        jump([-0.1, 7.0], dt, q0, 100)

        # Reset Position
        move_to_pose(q0, num_steps=30)

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(dt)





