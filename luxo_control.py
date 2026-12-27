import mujoco
import mujoco.viewer
import numpy as np
import time
import sympy as sp
from math import sin, cos, pi, ceil

# Load model from XML file
model = mujoco.MjModel.from_xml_path("luxo_model.xml")
data = mujoco.MjData(model)

def Jv(q, L, M):
    """2x3 Jacobian of the COM velocity: v_com = Jv @ qdot.

    q: joint angles [T1, T2, T3] in rad
    L: link lengths [l1, l2, l3]
    M: point masses [m1, m2, m3, m4] at p0..p3
    """
    l1, l2, l3 = L
    m1, m2, m3, m4 = M
    Mt = m1 + m2 + m3 + m4

    A = l1 * (m2 + m3 + m4) / Mt
    B = l2 * (m3 + m4) / Mt
    C = (l3 * m4) / Mt

    a = np.cumsum(q)  # absolute angles: T1, T1+T2, T1+T2+T3
    r = np.array([A, B, C])
    x = -r * np.sin(a)
    y = r * np.cos(a)

    # column j sums the terms from link j outward
    return np.array([
        np.cumsum(x[::-1])[::-1],
        np.cumsum(y[::-1])[::-1],
    ],dtype=float)

with mujoco.viewer.launch_passive(model, data) as viewer:
    start_time = time.time()    

    class PID_Controller:
        def __init__(self, kp, ki, kd):
            self.integral = 0.0 
            self.kp, self.ki, self.kd = kp, ki, kd
            self.integral_limit = 5.0
            self.dt = model.opt.timestep

        def set_integral_limit(self, limit):
            self.integral_limit = limit

        def reset_integral(self):
            self.integral = 0.0

        def control(self, q, qd, qdes):

            # Clamp integral term
            if self.integral > 0.0:
                ui = min(self.integral_limit, self.integral)
            else:
                ui = max(-1.0 * self.integral_limit, self.integral)

            u = self.kp * (qdes - q) + self.ki * ui + self.kd * qd
            self.integral += self.dt * (qdes - q)
            return u

    def set_pose(pose):
        data.qpos[7:10] = pose
        mujoco.mj_forward(model, data)

    def execute_trajectory(trajectory):
        jac_com = np.zeros((3, model.nv))
        for waypoint in trajectory:
            print(f"moving to {waypoint}")
            q = np.array((float(data.joint('joint1').qpos),float(data.joint('joint2').qpos),(float(data.joint('joint3').qpos))))
            qd = np.array((float(data.joint('joint1').qvel),float(data.joint('joint2').qvel),(float(data.joint('joint3').qvel))))
            angle_tol = 0.01
            vel_tol = 0.25
            while((abs(q[0]-waypoint[0]) > angle_tol) or (abs(q[1]-waypoint[1]) > angle_tol) or (abs(q[2]-waypoint[2]) > angle_tol)):
                
                q = np.array((float(data.joint('joint1').qpos),float(data.joint('joint2').qpos),(float(data.joint('joint3').qpos))))
                qd = np.array((float(data.joint('joint1').qvel),float(data.joint('joint2').qvel),(float(data.joint('joint3').qvel))))
                data.ctrl[0] = joint_1_pid.control(q[0], qd[0], waypoint[0]) + data.qfrc_bias[6]
                data.ctrl[1] = joint_2_pid.control(q[1], qd[1], waypoint[1]) + data.qfrc_bias[7]
                data.ctrl[2] = joint_3_pid.control(q[2], qd[2], waypoint[2]) + data.qfrc_bias[8]

                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt)

    # linearly move to a desired pose
    def move_to_pose(q_des, num_steps=100):
        q0 = np.array((float(data.joint('joint1').qpos),float(data.joint('joint2').qpos),(float(data.joint('joint3').qpos))))

        trajectory = []
        for i in range(num_steps):
            trajectory.append([q0[0] + i* (q_des [0] - q0[0])/num_steps, q0[1] + i* (q_des [1] - q0[1])/num_steps, q0[2] + i* (q_des [2] - q0[2])/num_steps,])

        execute_trajectory(trajectory)

    def track_acceleration(a_des, v_des, dt, q0, N):
        trajectory = [q0]
        q = np.array((q0))
        a_des = np.array((a_des))
        v_des = np.array((v_des))

        # Generate trajectory
        for i in range(N+1):
            
            v_des += a_des * dt
            qd = np.linalg.pinv(Jv(trajectory[i], [0.3, 0.6, 0.3], [5.0, 1.0, 1.0, 1.0])) @ v_des

            q += qd.copy() * dt
            trajectory.append(q.copy())

        for waypoint in trajectory:


            q = np.array((float(data.joint('joint1').qpos),float(data.joint('joint2').qpos),(float(data.joint('joint3').qpos))))
            qd = np.array((float(data.joint('joint1').qvel),float(data.joint('joint2').qvel),(float(data.joint('joint3').qvel))))
            data.ctrl[0] = joint_1_pid.control(q[0], qd[0], waypoint[0]) + data.qfrc_bias[6]
            data.ctrl[1] = joint_2_pid.control(q[1], qd[1], waypoint[1]) + data.qfrc_bias[7]
            data.ctrl[2] = joint_3_pid.control(q[2], qd[2], waypoint[2]) + data.qfrc_bias[8]
            
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(dt)

        
    while viewer.is_running():
        dt = model.opt.timestep

        # Initial Pose
        q0 = [1.4, -2.0, 2.0]
        set_pose(q0)


        # Create PID controller objects with gains
        joint_1_pid = PID_Controller(74.0, 8.0, -4.8)
        joint_2_pid = PID_Controller(21.0, 9.0, -1.0)
        joint_3_pid = PID_Controller(11.0, 2.0, -0.4)

        track_acceleration([5.0, 0.0], [0.0, 0.0], dt, q0, 100)

        time.sleep(10)
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(dt)





