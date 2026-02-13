#!/bin/bash
source install/setup.bash

LIDAR_TOPIC="/merged/pointcloud" 
# [A] 启动 Launch 文件
# 这个 Launch 文件现在包含了：预处理节点(Resize+Calib) + BEVFusion核心
echo "🚀 [1/3] 启动 BEVFusion 系统 (包含预处理)..."
ros2 launch autoware_bevfusion bevfusion.launch.xml \
    build_only:=false \
    input/pointcloud:=$LIDAR_TOPIC \
    &
PID_LAUNCH=$!



# [B] 启动 Rviz
# echo "🎨 [2/3] 启动 Rviz..."
# sleep 3 # 等待节点初始化
# rviz2 -d $(ros2 pkg prefix autoware_bevfusion)/share/autoware_bevfusion/config/bevfusion.rviz &
# PID_RVIZ=$!

# ================= 4. 播放数据 =================
echo "▶️  [3/3] 3秒后开始播放数据 (带时钟信号)..."
sleep 3


# ================= 5. 退出清理 =================
trap "kill $PID_LAUNCH $PID_RVIZ" SIGINT SIGTERM EXIT
wait