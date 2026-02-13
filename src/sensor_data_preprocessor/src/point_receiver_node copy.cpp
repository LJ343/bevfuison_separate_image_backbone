#include <memory>
#include <string>
#include <vector>
#include <iostream>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"

// PCL 库
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/common/transforms.h> 

// Eigen 库
#include <Eigen/Dense>

// 消息同步库
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>

using std::placeholders::_1;
using std::placeholders::_2;
using std::placeholders::_3;

class PointReceiverNode : public rclcpp::Node
{
public:
  PointReceiverNode() : Node("point_receiver_node")
  {
    // 1. 初始化发布者
    pub_merged_cloud_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
      "/merged/pointcloud", rclcpp::QoS(10));

    // 2. 初始化订阅者
    sub_front_.subscribe(this, "/front/rslidar_points_unique", rclcpp::SensorDataQoS().get_rmw_qos_profile());
    sub_back_.subscribe(this, "/back/rslidar_points_unique", rclcpp::SensorDataQoS().get_rmw_qos_profile());
    sub_middle_.subscribe(this, "/middle_helios/rslidar_points_unique", rclcpp::SensorDataQoS().get_rmw_qos_profile());

    // [修改] 3. 初始化外参矩阵 (注释掉，因为不需要变换)
    // initTransforms();

    // 4. 配置同步策略
    sync_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
      SyncPolicy(100), sub_front_, sub_back_, sub_middle_);

    sync_->registerCallback(std::bind(&PointReceiverNode::syncCallback, this, _1, _2, _3));

    RCLCPP_INFO(this->get_logger(), "�� Point Receiver Node Started. Direct Merge enabled (No Transform).");
  }

private:
  using PointCloud2 = sensor_msgs::msg::PointCloud2;
  typedef message_filters::sync_policies::ApproximateTime<PointCloud2, PointCloud2, PointCloud2> SyncPolicy;

  message_filters::Subscriber<PointCloud2> sub_front_;
  message_filters::Subscriber<PointCloud2> sub_back_;
  message_filters::Subscriber<PointCloud2> sub_middle_;
  std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;
  rclcpp::Publisher<PointCloud2>::SharedPtr pub_merged_cloud_;

  // [修改] 注释掉变换矩阵变量
  // Eigen::Matrix4f transform_front_to_middle_;
  // Eigen::Matrix4f transform_rear_to_middle_;

  /* [修改] 注释掉初始化函数
  void initTransforms()
  {
    // LIDAR_FRONT -> Main (Middle)
    transform_front_to_middle_ << 
       0.67051924, -0.73920872,  0.06304384,  0.17979267,
      -0.73935148, -0.67283266, -0.02560743, -0.764293,
       0.06134718, -0.02944127, -0.99768215, -0.05193143,
       0.0,          0.0,          0.0,          1.0;

    // LIDAR_REAR -> Main (Middle)
    transform_rear_to_middle_ << 
      -7.41500745e-01,  6.70779721e-01, -1.52038093e-02, -2.57341647e+00,
       6.69872917e-01,  7.41402795e-01,  3.99039267e-02,  7.81595899e-01,
       3.80388918e-02,  1.94041749e-02, -9.99087824e-01, -5.05278161e-04,
       0.0,             0.0,             0.0,             1.0;

    RCLCPP_INFO(this->get_logger(), "Transforms initialized.");
  }
  */

  void syncCallback(
    const PointCloud2::ConstSharedPtr& msg_front,
    const PointCloud2::ConstSharedPtr& msg_back,
    const PointCloud2::ConstSharedPtr& msg_middle)
  {
    // 定义点云指针
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_front(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_back(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_middle(new pcl::PointCloud<pcl::PointXYZI>);
    
    // [修改] 注释掉存储变换后点云的变量
    // pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_front_transformed(new pcl::PointCloud<pcl::PointXYZI>);
    // pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_back_transformed(new pcl::PointCloud<pcl::PointXYZI>);
    
    // 最终合并的点云
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_merged(new pcl::PointCloud<pcl::PointXYZI>);

    // 1. ROS Msg -> PCL PointCloud
    pcl::fromROSMsg(*msg_front, *cloud_front);
    pcl::fromROSMsg(*msg_back, *cloud_back);
    pcl::fromROSMsg(*msg_middle, *cloud_middle);

    // 2. 执行坐标变换 
    // pcl::transformPointCloud(*cloud_front, *cloud_front_transformed, transform_front_to_middle_);
    // pcl::transformPointCloud(*cloud_back, *cloud_back_transformed, transform_rear_to_middle_);

    // [修改] 3. 合并点云 (Merge) - 直接使用原始点云拼接
    // 假设所有点云已经处于同一坐标系，或者用户只需要简单的拼接
    *cloud_merged = *cloud_middle + *cloud_front + *cloud_back;

    // 4. PCL PointCloud -> ROS Msg
    // sensor_msgs::msg::PointCloud2 output_msg;
    // pcl::toROSMsg(*cloud_merged, output_msg);

    // // 5. 设置 Header
    // // 关键：合并后的点云坐标系与主雷达保持一致
    // output_msg.header.frame_id = "base_link";
    // // output_msg.header.frame_id = msg_middle->header.frame_id; 
    // output_msg.header.stamp = msg_middle->header.stamp;

    // // 6. 发布
    // pub_merged_cloud_->publish(output_msg);
    // 4. 手动构建紧凑的 PointCloud2 消息 (去除 Padding)
    // BEVFusion 需要 x,y,z,intensity (16字节)，而 PCL 默认输出 32 字节
    sensor_msgs::msg::PointCloud2 output_msg;
    
    // 设置 Header
    output_msg.header.frame_id = "base_link"; 
    output_msg.header.stamp = msg_middle->header.stamp;

    // 设置基本参数
    output_msg.height = 1;
    output_msg.width = cloud_merged->points.size();
    output_msg.is_dense = true;
    output_msg.is_bigendian = false;
    
    // 设置 Fields (x, y, z, intensity)
    sensor_msgs::msg::PointField pf;
    pf.count = 1; 
    pf.datatype = sensor_msgs::msg::PointField::FLOAT32;
    
    pf.name = "x"; pf.offset = 0; output_msg.fields.push_back(pf);
    pf.name = "y"; pf.offset = 4; output_msg.fields.push_back(pf);
    pf.name = "z"; pf.offset = 8; output_msg.fields.push_back(pf);
    pf.name = "intensity"; pf.offset = 12; output_msg.fields.push_back(pf);

    // 关键：强制步长为 16 字节 (4个float)
    output_msg.point_step = 16; 
    output_msg.row_step = output_msg.point_step * output_msg.width;

    // 填充数据
    output_msg.data.resize(output_msg.row_step);
    // 使用指针直接操作内存，速度快
    float* data_ptr = reinterpret_cast<float*>(output_msg.data.data());

    for (const auto& p : cloud_merged->points) {
        *data_ptr++ = p.x;
        *data_ptr++ = p.y;
        *data_ptr++ = p.z;
        *data_ptr++ = p.intensity;
    }

    // 5. 发布
    pub_merged_cloud_->publish(output_msg);
  }
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<PointReceiverNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}