cmake_minimum_required(VERSION 3.0.2)
project(shoe_face_test)

find_package(catkin REQUIRED COMPONENTS rospy)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/shoe_camera_test_single_onnx.py
  scripts/shoe_camera_test_single_tensorrt.py
  scripts/shoe_camera_test_single_tensorrt_1frame.py
  scripts/shoe_camera_test_single_tensorrt_1frame_random_roaming.py
  scripts/narrow.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
