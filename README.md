# Jumping Lamp

This repo contains the code for a mujoco simulation (and in future hopefully a real robot) inspired by Luxo Jr (the Pixar jumping lamp)

At a high level, we can make the robot jump (or follow similar, non-ground-contacting trajectories) by accelerating the center of mass using the joints.  To do this we:
1. Choose a desired acceleration, a_des. Currently this is fixed, but in future will be controlled to determine speed/height of jump
2. Using a simple Newton approximation, the required next center-of-mass velocity to achieve this is v_new = v_prev + a_des * dt
3. Compute the center-of-mass Jacobian using the current joint values and use it to calculate the required joint velocities, qd
4. Use a simple Newton approximation to find the required joint angles, q = q_prev + qd * dt
5. Repeat, limiting the duration of the jump to avoid a singularity (more robust singlularity checking in future)

Video of current status:

[Screencast from 12-27-2026 07:19:40 PM.webm](https://github.com/user-attachments/assets/ffc4bbbe-c105-44d2-b838-ae9db3bdb687)
