# Mapping with `pug_slam` (Hiwonder ROSPug)

This guide explains how to build and save a 2D occupancy grid map on the Hiwonder ROSPug (Ubuntu 18.04, ROS Melodic) using the `pug_slam` package (`gmapping`).

---

## 1. What `pug_slam` Launches

`pug_slam/launch/gmapping.launch` starts the complete standalone SLAM pipeline:

| Component | Launch File | Role |
|---|---|---|
| CSI Camera | `pug_peripherals/launch/camera.launch` | Publishes `/csi_camera/*` and `web_video_server` |
| IMU & Robot Controller | `pug_peripherals/launch/imu.launch` | Starts `ros_robot_controller_node`, `imu_calib`, and `imu_filter` (`/imu`) |
| MS200 LiDAR | `pug_peripherals/launch/lidar.launch` | Publishes `/scan_raw` and filtered `/scan` |
| Quadruped Control & URDF | `pug_control/launch/pug_control.launch` | Loads `robot_description`, TF (`robot_state_publisher`), and `pug_node.py` |
| Gamepad Teleop | `pug_peripherals/launch/joystick_control.launch` | Reads `/dev/input/js0` and drives the robot during mapping |
| Laser Odometry | `pug_slam/launch/include/rf2o_laser_odometry.launch` | Estimates `/odom_raw` from `/scan` at 5 Hz |
| EKF Odometry Fusion | `pug_slam/launch/include/ekf_template.launch` | Fuses `/odom_raw` + `/imu` into `/odom` and `odom -> base_footprint` TF |
| Gmapping SLAM | `pug_slam/launch/include/slam_gmapping_pr2.launch` | Builds `/map` (`0.05 m/cell`) and publishes `map -> odom` TF |

> **Default frames & topics:** `map` → `odom` → `base_footprint`, laser topic `/scan`, map topic `/map`.

---

## 2. Prerequisites & Pre-Flight Checks

1. Place the robot on a flat surface in the area you want to map with good battery charge.
2. **Stop the background bringup service** so it releases the LiDAR (`/dev/lidar`), STM32 controller (`/dev/ttyACM0`), and CSI camera, then restart Jetson's camera daemon:
   ```bash
   sudo systemctl stop pug_bringup.service
   sudo service nvargus-daemon restart
   ```
3. Source the ROS Melodic and `~/pug` workspace environments in every terminal you open:
   ```bash
   source /opt/ros/melodic/setup.bash
   source ~/pug/devel/setup.bash
   ```

---

## 3. Step-by-Step: Creating a Map

### Step 1 — Start SLAM (`Terminal 1`)
Launch Gmapping and all robot sensors:
```bash
roslaunch pug_slam gmapping.launch
```
Wait a few seconds for the IMU gyro calibration (`Calibrating gyros; do not move the IMU` — keep the robot completely still until it finishes) and for `/scan`, `/odom`, and `/map` to initialize.

### Step 2 — Visualize the Map Live in RViz (`Terminal 2`)
Open the preconfigured mapping RViz view (on the Jetson desktop/VNC, or from a remote ROS workstation with `ROS_MASTER_URI` configured):
```bash
roslaunch pug_slam rviz_slam.launch
```
You should see the robot model, live LiDAR scan points, and the growing occupancy grid (`/map`).

### Step 3 — Drive the Robot Slowly Around the Area
`gmapping.launch` automatically starts `joystick_control.launch` for the paired wireless controller (`/dev/input/js0`):
- **Left stick (up/down):** Walk forward / backward
- **Left stick (left/right):** Strafe left / right
- **Right stick (left/right):** Turn left / right

*(If you don't have the gamepad connected, you can install keyboard teleop with `sudo apt install ros-melodic-teleop-twist-keyboard` and run `rosrun teleop_twist_keyboard teleop_twist_keyboard.py`, or drive via `/cmd_vel`.)*

**Tips for a clean, accurate map:**
- **Move slowly and steadily**, especially during turns (`rf2o_laser_odometry` runs at 5 Hz, and fast turns cause scan-matching drift).
- **Pause for 1–2 seconds** at corners, doorways, and intersections so Gmapping can integrate clean scans.
- **Avoid moving obstacles** (people walking past the LiDAR) while mapping.
- **Close loops:** Walk back to an area you already mapped so Gmapping can align walls and correct accumulated drift.
- Remember the rear LiDAR sector (`2.0–4.28 rad`) is filtered out by `pug_peripherals/config/laser_filter.yaml`, so turn the robot to face walls/corners you want mapped clearly.

### Step 4 — Save the Map (`Terminal 3`)
**Keep `gmapping.launch` running** while saving the map. Run `map_saver` and choose a descriptive `<map_name>` (no file extension):
```bash
rosrun map_server map_saver -f ~/pug/src/pug_slam/maps/<map_name>
```
Example:
```bash
rosrun map_server map_saver -f ~/pug/src/pug_slam/maps/lab_floor
```
This writes two files into `~/pug/src/pug_slam/maps/`:
- `<map_name>.pgm` — grayscale occupancy grid image
- `<map_name>.yaml` — map metadata (`image`, `resolution`, `origin`, thresholds)

Verify both files were created and look reasonable before closing SLAM:
```bash
ls -lh ~/pug/src/pug_slam/maps/<map_name>.*
cat ~/pug/src/pug_slam/maps/<map_name>.yaml
```

### Step 5 — Stop SLAM
Press `Ctrl+C` in `Terminal 2` (RViz) and `Terminal 1` (`gmapping.launch`).

---

## 4. Using Your New Map in Navigation

Launch `pug_navigation` with your saved map name (without `.yaml`):
```bash
roslaunch pug_navigation navigation.launch map:=<map_name>
```
For example, for `lab_floor.yaml`:
```bash
roslaunch pug_navigation navigation.launch map:=lab_floor
```
*(Remember to set the robot's initial pose in RViz using **2D Pose Estimate** so the red LiDAR scan lines up with the black walls of your new map.)*

---

## 5. Optional: Re-enabling Default Bringup

If you want to return the robot to its default app mode after mapping:
```bash
sudo systemctl start pug_bringup.service
```

---

## 6. Troubleshooting

- **`map_saver` hangs on `Waiting for the map`:** Confirm `gmapping.launch` is still running and check `rostopic hz /map` and `rostopic hz /scan`.
- **Map looks smeared or walls are doubled:** You turned too quickly or `rf2o_laser_odometry` slipped. Re-map moving slower, pausing briefly before and after turns, and keep the robot completely still during startup IMU calibration.
- **`/csi_camera` crashes on startup:** Stop all ROS nodes, run `sudo service nvargus-daemon restart`, then re-launch `gmapping.launch`.
- **LiDAR or robot controller fails to connect:** Make sure `pug_bringup.service` is stopped (`sudo systemctl status pug_bringup.service`) and no stray ROS processes are holding `/dev/lidar` or `/dev/ttyACM0`.
- **Want to run SLAM on top of already-running hardware drivers?** See `~/pug/src/pug_alif/launch/slam_only.launch`, which runs only `rf2o_laser_odometry`, `ekf_template`, and `slam_gmapping_pr2`.
