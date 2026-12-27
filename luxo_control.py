import mujoco
import mujoco.viewer
import numpy as np
import time
import sympy as sp
from math import sin, cos, pi, ceil
# Load model from XML file

model = mujoco.MjModel.from_xml_path("luxo_model.xml")
data = mujoco.MjData(model)

# Precompute the trajectory for the joints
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

def create_linear_trajectory(p0, p1, num_steps):
    trajectory = [p0]
    p_step = np.linalg.norm(p1-p0) * (1.0/num_steps)

    for i in range(num_steps):
        trajectory.append(p0 + i*p_step)
    return trajectory

# Physical Parameters
L = [0.3, 0.3, 0.3]
M = [2, 0.1, 0.1, 0.1]
q0 = np.array(([0.5, -0.8, -0.5]))

# Jump parameters
t_end = 1.0                                 # Duration of jump (s)
a_des = np.array(([0.0,0.1]))               # Desired jump acceleration (m/s^2)
v = np.array(([0.0,0.0]))                   # Initial linear velocity (m/s) 

# Trajectory Generation Parameters
time_step = np.float(0.1)         # Time step for forward-euler
trajectory = [q0.copy()]
traj_time = 0

q = q0.copy()

# Generate Trajectory
while traj_time <= t_end:
    v += a_des * time_step
    qd = np.matmul(np.linalg.pinv(Jv(q, L, M)) , v)
    q += qd * time_step
    trajectory.append(q.copy())
    traj_time += time_step
# Run the simulation with a viewer

has_ran = False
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

            #print(f"P: {round(self.kp * (qdes - q), 5)} | I: {round(self.ki * ui, 5)} | D: {round(self.kd * qd, 5)}") # PID Debug
            return u

    def execute_trajectory(trajectory):
        for waypoint in trajectory:
            print(f"moving to {waypoint}")
            q = np.array((float(data.joint('joint1').qpos),float(data.joint('joint2').qpos),(float(data.joint('joint3').qpos))))
            qd = np.array((float(data.joint('joint1').qvel),float(data.joint('joint2').qvel),(float(data.joint('joint3').qvel))))
            angle_tol = 0.01
            while((abs(q[0]-waypoint[0]) > angle_tol) or (abs(q[1]-waypoint[1]) > angle_tol) or (abs(q[2]-waypoint[2]) > angle_tol) or abs(qd[0]) > angle_tol or abs(qd[1]) > angle_tol or abs(qd[2]) > angle_tol):
                
                q = np.array((float(data.joint('joint1').qpos),float(data.joint('joint2').qpos),(float(data.joint('joint3').qpos))))
                qd = np.array((float(data.joint('joint1').qvel),float(data.joint('joint2').qvel),(float(data.joint('joint3').qvel))))

                print(f"moving to {waypoint} | Current pose: {round(q[0], 5)}  {round(q[1], 5)}  {round(q[2], 5)}")

                data.ctrl[0] = joint_1_pid.control(q[0], qd[0], waypoint[0])
                data.ctrl[1] = joint_2_pid.control(q[1], qd[1], waypoint[1])
                data.ctrl[2] = joint_3_pid.control(q[2], qd[2], waypoint[2])

                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt)


    while viewer.is_running():
        current_time = time.time() - start_time
        dt = model.opt.timestep

        # Move the robot to the initial pose
        q = np.array((float(data.joint('joint1').qpos),float(data.joint('joint2').qpos),(float(data.joint('joint3').qpos))))
        qd = np.array((float(data.joint('joint1').qvel),float(data.joint('joint2').qvel),(float(data.joint('joint3').qvel))))
        # Move to initial position
        angle_tol = 0.01

        # Create PID controller objects with gains
        joint_1_pid = PID_Controller(140.0, 165, -3.0)
        joint_2_pid = PID_Controller(50.0, 45.0, -0.6)
        joint_3_pid = PID_Controller(45.0, 13.0, -0.4)

        trajectory = []
        for x in range(80):
            trajectory.append([0.0125*x, -0.0125*x, 0.0125*x])
        for x in range(160):
                    trajectory.append([0.0125*80 - 0.0125*x , -0.0125*80 + 0.0125 * x, 0.0125*80 - 0.0125*x])
        execute_trajectory(trajectory)


        
        # Update sim
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(dt)

