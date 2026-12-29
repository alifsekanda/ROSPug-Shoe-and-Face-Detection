# ROSPug Autonomous Navigation, Roaming & Shoe/Face Interaction System

Autonomous navigation, roaming, and vision-triggered human interaction stack for the **Hiwonder ROSPug** quadruped robot running **ROS Melodic** on **NVIDIA Jetson Nano** (Ubuntu 18.04, Python 3.6).

While patrolling or roaming autonomously using LiDAR + AMCL + `move_base` (TEB), the robot continuously monitors its CSI camera with a **TensorRT FP16 YOLOv8 shoe detector**. When a person's shoes are detected, it automatically pauses navigation, sits, runs **RFB-320 face detection** in the center ROI, greets the person (`shake_hands1`), and resumes patrolling once no face is detected for 10 seconds.

---

## 1. System Specifications

| Component | Configuration |
|---|---|
| Robot | Hiwonder ROSPug (12-DOF quadruped) |
| Compute | NVIDIA Jetson Nano (`p3448`, L4T 32.7.6) |
| OS / ROS / Python | Ubuntu 18.04.6 LTS · ROS Melodic · Python 3.6 |
| Sensors | Oradar MS200 2D LiDAR · CSI Camera · Onboard IMU |
| Workspace | `~/pug` (this repo lives at `~/pug/src/pug_alif`) |
| Navigation Stack | `map_server` + `amcl` + `rf2o_laser_odometry` + `robot_localization` (EKF) + `move_base` (`GlobalPlanner` + `TebLocalPlannerROS`) |
| Vision Models | YOLOv8 TensorRT FP16 (`best_jetson_fp16.engine`, 640×640) · RFB-320 ONNX (`version-RFB-320.onnx`, 320×240) |
| Active Map / Waypoints | `map_new` (`~/pug/src/pug_slam/maps/map_new.yaml`) · `mapnewwaypoint.yaml` (`~/pug/src/pug_navigation/waypoints/mapnewwaypoint.yaml`) |

---

## 2. Repository Structure

```text
pug_alif/
├── README.md
├── shoe_face_test/                          # ROS catkin package (launch files & script wrappers)
│   ├── CMakeLists.txt
│   ├── package.xml
│   ├── launch/
│   │   ├── shoe_face_detection_only_tensorrt.launch  # Vision only (TensorRT 1-frame) → pauses /waypoint_player
│   │   ├── shoe_face_roaming.launch                  # Vision only (TensorRT 1-frame) → pauses /random_roaming
│   │   ├── shoe_face_detection_only.launch           # Vision only (ONNX CPU) → pauses /waypoint_player
│   │   ├── shoe_face_test_tensorrt.launch            # Standalone (CSI camera + pug_control + TensorRT vision)
│   │   └── shoe_face_test.launch                     # Standalone (CSI camera + pug_control + ONNX vision)
│   └── scripts/                                      # Executable runpy wrappers into ../shoe_detection/
│       ├── narrow.py
│       ├── shoe_camera_test_single_tensorrt_1frame.py
│       ├── shoe_camera_test_single_tensorrt_1frame_random_roaming.py
│       ├── shoe_camera_test_single_tensorrt.py
│       └── shoe_camera_test_single_onnx.py
└── shoe_detection/                          # Vision implementations, tests, utilities & guides
    ├── shoe_camera_test_single_tensorrt_1frame.py                 # Active TensorRT 1-frame detector (waypoint_player)
    ├── shoe_camera_test_single_tensorrt_1frame_random_roaming.py  # Active TensorRT 1-frame detector (random/path roaming)
    ├── shoe_camera_test_single_tensorrt.py                        # TensorRT 2-frame detector (waypoint_player)
    ├── shoe_camera_test_single_onnx*.py                           # ONNX Runtime CPU shoe detection variants
    ├── narrow.py                                                  # Active RFB-320 face detector (middle 50% horizontal ROI)
    ├── face_detect_custom.py / face_detect_custom_new.py          # Earlier YuNet / full-frame RFB-320 face nodes
    ├── rfb_face_detector.py / hhh.py / slim320_*.py               # Standalone face model test scripts
    ├── build_slim320_engine.py / engine_memory_test.py / transfer.py  # TensorRT build & benchmark helpers
    ├── launch_system.sh / launch_tmux.sh / csi_camera_only.launch # Shell/tmux test launchers
    ├── waypoint_player.py                                         # Local backup copy (active node is in pug_navigation)
    └── SLAM_mapping_guide.md                                      # Guide for building maps with SLAM
```

### Related Workspace Packages (`~/pug/src/`)

| Package | Key Files |
|---|---|
| `pug_navigation` | `launch/navigation.launch`, `launch/rviz_navigation.launch`, `launch/waypoint_player.launch`, `launch/random_roaming.launch`, `launch/path_roaming.launch`, `waypoints/mapnewwaypoint.yaml` |
| `pug_slam` | `launch/gmapping.launch`, `launch/rviz_slam.launch`, `maps/map_new.{pgm,yaml}`, `README.md` |
| `pug_peripherals` | `launch/csi_camera.launch`, `launch/lidar.launch`, `launch/imu.launch`, `launch/imu_calibrate.launch` |
| `pug_driver/pug_control` | `scripts/pug_node.py`, `config/walking_param.yaml` |

> **Note on model weights:** Large `.onnx` / `.engine` files are excluded from Git. Ensure `/home/hiwonder/best_jetson_fp16.engine` (for TensorRT shoe scripts) and `shoe_detection/version-RFB-320.onnx` (for `narrow.py`) exist on the Jetson before launching.

---

## 3. How the Shoe → Face → Greeting Pipeline Works

```text
CSI Camera (/csi_camera/image_rect_color)
   │
   ▼
Shoe Detector (shoe_camera_test_single_tensorrt_1frame*.py, TensorRT FP16 @ 2 Hz, conf ≥ 0.70)
   │  Shoe detected (1 frame; 2 frames in non-1frame script)
   ├──► Pause patrol: /waypoint_player/stop  (or /random_roaming/stop)
   ├──► Enter face mode: /face_detect_custom/enter        → robot sits ('sit')
   └──► Enable detector: /face_detect_custom/set_running(True)
                                 │
                                 ▼
Face Detector (narrow.py / face_detect_custom, RFB-320 ONNX, middle 50% horizontal ROI)
   ├──► Publishes /face_detect_custom/face_found (std_msgs/Bool)
   └──► Sustained face (>30 frames) → /pug_control/run_action_group('shake_hands1')
                                 │
                                 ▼  (No face for 10.0 s)
   ├──► Exit face mode: /face_detect_custom/exit          → robot stands ('up')
   └──► Resume patrol:  /waypoint_player/resume (or /random_roaming/resume)
```

---

## 4. Prerequisites & Connecting to the Jetson

### SSH & TigerVNC (for RViz)

From your workstation:
```bash
ssh hiwonder@<JETSON_IP>
```

To open RViz on the Jetson desktop over VNC:
```bash
# On Jetson:
sudo x11vnc -display :0 -auth /run/user/1000/gdm/Xauthority -forever -shared -rfbauth /home/hiwonder/.vnc/passwd -localhost -rfbport 5900

# On workstation (separate terminal):
ssh -L 5900:localhost:5900 hiwonder@<JETSON_IP>
```
Connect TigerVNC Viewer to `localhost:5900`.

### Stop Default Bringup & Restart Camera Daemon (Required!)

Always stop `pug_bringup.service` before running `navigation.launch` or `shoe_face_test` so hardware ports (`/dev/lidar`, `/dev/ttyACM0`, CSI camera) do not conflict, and restart `nvargus-daemon` so `gscam` does not hang or crash:

```bash
sudo systemctl stop pug_bringup.service
sudo systemctl status pug_bringup.service   # expect: Active: inactive (dead)
sudo service nvargus-daemon restart
```

### Source the ROS Environment (Every New Terminal)

```bash
source /opt/ros/melodic/setup.bash
source ~/pug/devel/setup.bash
```

---

## 5. Quick Start A — Standalone Shoe & Face Detection (No Navigation)

Use this to test camera inference, sitting, face detection, and greeting without starting `move_base` or AMCL:

```bash
# TensorRT FP16 (recommended — 1-frame shoe trigger + narrow RFB-320 face)
roslaunch --screen shoe_face_test shoe_face_test_tensorrt.launch

# Or ONNX CPU fallback:
roslaunch --screen shoe_face_test shoe_face_test.launch
```

These launch files automatically start `csi_camera.launch`, `ros_robot_controller_node.launch`, and `pug_control.launch`.

---

## 6. Quick Start B — Full Autonomous Navigation + Shoe/Face Interaction

### Terminal 1 — Start Navigation Stack (Keep Running)

`navigation.launch` starts the CSI camera, IMU, LiDAR, `pug_control`, `rf2o_laser_odometry`, EKF, `map_server`, AMCL, and `move_base_node`:

```bash
roslaunch --screen pug_navigation navigation.launch map:=map_new
```

*(Replace `map_new` with `map_03` or another map in `~/pug/src/pug_slam/maps/` as needed.)*

### Terminal 2 — Open RViz & Localize the Robot

Inside the Jetson desktop / VNC:

```bash
roslaunch pug_navigation rviz_navigation.launch
```

1. Confirm Fixed Frame is `map`, `/map` is visible, and `/scan` updates at ~10 Hz.
2. Use **2D Pose Estimate** in RViz so the red LiDAR scan aligns cleanly with the black map walls.
3. Verify the CSI camera is publishing before launching vision:
   ```bash
   rostopic hz /csi_camera/image_rect_color
   ```

### Terminal 3 — Choose ONE Autonomous Movement Mode

> Never run more than one patrol/roaming node at the same time — they all send goals to `/move_base`.

#### Mode 1: Fixed Waypoint Patrol (`waypoint_player`)

```bash
roslaunch --screen pug_navigation waypoint_player.launch \
  yaml_path:=/home/hiwonder/pug/src/pug_navigation/waypoints/mapnewwaypoint.yaml
```

- Defaults: `timeout_sec:=120.0`, `retry_limit:=2`, `skip_on_fail:=false` (keeps retrying the current waypoint instead of silently skipping), `loop:=true`, `clear_costmaps_srv:=/move_base_node/clear_costmaps`.
- Control services:
  ```bash
  rosservice call /waypoint_player/stop    # pause + cancel active move_base goal
  rosservice call /waypoint_player/resume  # resume patrol
  rosservice call /waypoint_player/pause   # pause after current goal
  rosservice call /waypoint_player/next    # cancel current goal & skip to next
  rosservice call /waypoint_player/prev    # cancel current goal & go to previous
  rosservice call /waypoint_player/reload  # reload YAML file
  rosservice call /waypoint_player/count   # show loaded waypoint count
  ```

#### Mode 2: Random Free-Space Roaming (`random_roaming`)

Selects random clearance-safe, connected free cells directly from `/map` (no waypoint YAML required):

```bash
roslaunch --screen pug_navigation random_roaming.launch \
  start_paused:=true \
  min_goal_distance:=1.0 \
  max_goal_distance:=3.0 \
  robot_radius:=0.22 \
  obstacle_clearance:=0.25 \
  goal_timeout:=90.0
```

Start/stop via services:
```bash
rosservice call /random_roaming/status
rosservice call /random_roaming/resume
rosservice call /random_roaming/stop
```

#### Mode 3: Hybrid Path-Guided Looping Roaming (`path_roaming`)

Follows a looping patrol route while picking random clearance-safe destinations within a corridor (or automatically looping clockwise around `/map` sectors with zero YAML):

```bash
# Corridor Loop Mode (reusing mapnewwaypoint.yaml as a rough loop):
roslaunch --screen pug_navigation path_roaming.launch \
  node_name:=random_roaming \
  path_yaml:=/home/hiwonder/pug/src/pug_navigation/waypoints/mapnewwaypoint.yaml \
  corridor_radius:=0.80 \
  min_step_distance:=1.2 \
  max_step_distance:=2.2 \
  start_paused:=true

# Or Automatic Sector-Loop Mode (zero YAML):
roslaunch --screen pug_navigation path_roaming.launch \
  node_name:=random_roaming \
  mode:=sector \
  num_sectors:=8 \
  sector_direction:=cw \
  start_paused:=true
```

> Passing `node_name:=random_roaming` exposes `/random_roaming/stop` and `/random_roaming/resume`, making `path_roaming` directly compatible with `shoe_face_roaming.launch`. (Without `node_name:=random_roaming`, services are under `/path_roaming/*`.)

### Terminal 4 — Start Shoe & Face Detection

Pick the launch file that matches your Terminal 3 movement mode:

- **With `waypoint_player` (Mode 1):**
  ```bash
  roslaunch --screen shoe_face_test shoe_face_detection_only_tensorrt.launch
  ```
- **With `random_roaming` or `path_roaming` (`node_name:=random_roaming`) (Modes 2 & 3):**
  ```bash
  roslaunch --screen shoe_face_test shoe_face_roaming.launch
  ```

---

## 7. Building Maps (SLAM) & Robot Calibration

- **SLAM Mapping Guides:**
  - See [shoe_detection/SLAM_mapping_guide.md](shoe_detection/SLAM_mapping_guide.md) and `~/pug/src/pug_slam/README.md` for full instructions on mapping with `roslaunch pug_slam gmapping.launch` and saving maps via `rosrun map_server map_saver -f ~/pug/src/pug_slam/maps/<map_name>`.
- **Built-in Hardware & Gait Calibration Tools (on the Jetson):**
  - **Leg servo offsets** (run with ROS stopped): `python3 /home/hiwonder/software/servo_tool/main.py`
  - **Walking gait / straight-line drift trims** (requires `pug_control` running; updates `walking_param.yaml`, which `/cmd_vel` also uses): `python3 /home/hiwonder/software/walking_param_setting/main.py`
  - **IMU calibration** (robot stationary, `navigation.launch` stopped): `roslaunch pug_peripherals imu_calibrate.launch`

---

## 8. Stopping the System Safely

1. Stop active patrol/roaming:
   ```bash
   rosservice call /waypoint_player/stop   # or /random_roaming/stop
   ```
2. Press `Ctrl+C` in the vision terminal, patrol/roaming terminal, RViz terminal, and finally the `navigation.launch` terminal.
3. *(Optional)* Return to Hiwonder's default app bringup:
   ```bash
   sudo systemctl start pug_bringup.service
   ```

---

## 9. Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| Vision node stops at `Subscribing to /csi_camera/image_rect_color` | No active camera publisher. Ensure `navigation.launch` is still running, stop ROS, run `sudo service nvargus-daemon restart`, relaunch `navigation.launch`, and check `rostopic hz /csi_camera/image_rect_color`. |
| `random_roaming` or `path_roaming` waits on `Waiting for move_base action server` | `navigation.launch` wasn't started first (so `roslaunch` auto-started an empty master). `Ctrl+C`, start `navigation.launch` first, then launch roaming. |
| Roaming prints `Connected to move_base` and doesn't move | Launched with `start_paused:=true`. Call `rosservice call /random_roaming/resume` (or `/path_roaming/resume`). |
| `Patrol service /waypoint_player/stop unavailable` (or `/random_roaming/stop`) | Mismatch between vision launch file and patrol node. Use `shoe_face_detection_only_tensorrt.launch` for `waypoint_player` and `shoe_face_roaming.launch` for `random_roaming` / `path_roaming` (`node_name:=random_roaming`). |
| `Resource not found: shoe_face_test` or `pug_navigation` | Run `source /opt/ros/melodic/setup.bash && source ~/pug/devel/setup.bash`. If new scripts were added, run `catkin build shoe_face_test` / `catkin build pug_navigation` inside `~/pug`. |
| `WARNING: disk usage in log directory [~/.ros/log] is over 1GB` | Run `rosclean check` and `rosclean purge` when ROS is stopped. |
