cmake_minimum_required(VERSION 3.8)
project(sensor_data_preprocessor)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ==========================================
# 1. 查找依赖
# ==========================================
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(cv_bridge REQUIRED)     
find_package(OpenCV REQUIRED)        
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(nlohmann_json REQUIRED) 

# [新增] PCL 和 消息同步库
find_package(pcl_conversions REQUIRED)
find_package(PCL REQUIRED)
find_package(message_filters REQUIRED)

include_directories(include)
include_directories(${PCL_INCLUDE_DIRS}) # 包含 PCL 头文件

# ==========================================
# 2. 编译节点 A: calibration_publisher
# ==========================================
add_executable(calibration_publisher src/calibration_publisher.cpp)
target_link_libraries(calibration_publisher
  ${nlohmann_json_TARGET}
)
ament_target_dependencies(calibration_publisher
  rclcpp
  sensor_msgs
  geometry_msgs
  tf2
  tf2_ros
  tf2_eigen
  Eigen3
)

# ==========================================
# 3. 编译节点 B: image_resizer
# ==========================================
add_executable(image_resizer src/image_resizer.cpp)
ament_target_dependencies(image_resizer
  rclcpp
  sensor_msgs
  cv_bridge
  OpenCV 
)

# ==========================================
# [新增] 4. 编译节点 C: point_receiver_node
# ==========================================
add_executable(point_receiver_node src/point_receiver_node.cpp)
target_link_libraries(point_receiver_node
  ${PCL_LIBRARIES} # 链接 PCL 库
)
ament_target_dependencies(point_receiver_node
  rclcpp
  sensor_msgs
  pcl_conversions
  message_filters
)

# ==========================================
# 5. 安装规则
# ==========================================
install(TARGETS 
  calibration_publisher
  image_resizer
  point_receiver_node # [新增] 安装这个节点
  DESTINATION lib/${PROJECT_NAME}
)

# 安装配置文件 config/camera_config.json 到 share 目录
install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()