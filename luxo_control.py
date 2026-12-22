import mujoco
import mujoco.viewer
import numpy as np
import time

# Load model from XML file

model = mujoco.MjModel.from_xml_path("luxo_model.xml")
data = mujoco.MjData(model)


# Run the simulation with a viewer
with mujoco.viewer.launch_passive(model, data) as viewer:
    start_time = time.time()    

    while viewer.is_running():
        current_time = time.time() - start_time
        dt = model.opt.timestep
        
        # Get current joint position
        current_positions = [float(data.joint('joint1').qpos)]  






        
        # Update sim
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(dt)