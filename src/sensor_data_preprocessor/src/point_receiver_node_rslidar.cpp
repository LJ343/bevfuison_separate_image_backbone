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
    // 使用 BestEffort QoS 还是 Reliable 取决于下游，通常 Reliable (默认) 比较稳妥
    pub_merged_cloud_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
      "/merged/pointcloud", 10);

    // 2. 初始化订阅者 (使用 message_filters)
    // 这里的 QoS 必须与发布者匹配 (如果是雷达驱动直发，通常是 SensorData/BestEffort)
    auto rmw_qos = rclcpp::SensorDataQoS().get_rmw_qos_profile();
    
    sub_front_.subscribe(this, "/front/rslidar_points_unique", rmw_qos);
    sub_back_.subscribe(this, "/back/rslidar_points_unique", rmw_qos);
    sub_middle_.subscribe(this, "/middle_helios/rslidar_points_unique", rmw_qos);

    // 3. 初始化外参矩阵
    initTransforms();

    // 4. 配置同步策略 
    // 队列长度 20 足够了，因为数据已经同步
    sync_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
      SyncPolicy(20), sub_front_, sub_back_, sub_middle_);

    sync_->registerCallback(std::bind(&PointReceiverNode::syncCallback, this, _1, _2, _3));

    RCLCPP_INFO(this->get_logger(), "�� Synced Merge Node Started. Ready to process aligned data.");
  }

private:
  using PointCloud2 = sensor_msgs::msg::PointCloud2;
  // ApproximateTime 策略足以应对 3ms 的抖动
  typedef message_filters::sync_policies::ApproximateTime<PointCloud2, PointCloud2, PointCloud2> SyncPolicy;

  message_filters::Subscriber<PointCloud2> sub_front_;
  message_filters::Subscriber<PointCloud2> sub_back_;
  message_filters::Subscriber<PointCloud2> sub_middle_;
  std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;
  rclcpp::Publisher<PointCloud2>::SharedPtr pub_merged_cloud_;

  Eigen::Matrix4f transform_front_to_middle_;
  Eigen::Matrix4f transform_rear_to_middle_;

  void initTransforms()
  {
    // 1. Front -> Middle (数据来自你的 Python 脚本)
    transform_front_to_middle_ << 
       0.67051924, -0.73920872,  0.06304384,  0.17979267,
      -0.73935148, -0.67283266, -0.02560743, -0.764293,
       0.06134718, -0.02944127, -0.99768215, -0.05193143,
       0.0,          0.0,          0.0,          1.0;

    // 2. Back (Rear) -> Middle (数据来自你的 Python 脚本)
    transform_rear_to_middle_ << 
      -7.41500745e-01,  6.70779721e-01, -1.52038093e-02, -2.57341647e+00,
       6.69872917e-01,  7.41402795e-01,  3.99039267e-02,  7.81595899e-01,
       3.80388918e-02,  1.94041749e-02, -9.99087824e-01, -5.05278161e-04,
       0.0,             0.0,             0.0,             1.0;

    RCLCPP_INFO(this->get_logger(), "✅ Transforms initialized from config.");
  }

  void syncCallback(
    const PointCloud2::ConstSharedPtr& msg_front,
    const PointCloud2::ConstSharedPtr& msg_back,
    const PointCloud2::ConstSharedPtr& msg_middle)
  {
    // 定义点云容器
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_front(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_back(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_middle(new pcl::PointCloud<pcl::PointXYZI>);
    
    // 1. 转换消息 ROS -> PCL
    pcl::fromROSMsg(*msg_front, *cloud_front);
    pcl::fromROSMsg(*msg_back, *cloud_back);
    pcl::fromROSMsg(*msg_middle, *cloud_middle);

    // 2. 执行坐标变换 (Front & Back -> Middle)
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_front_trans(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_back_trans(new pcl::PointCloud<pcl::PointXYZI>);

    pcl::transformPointCloud(*cloud_front, *cloud_front_trans, transform_front_to_middle_);
    pcl::transformPointCloud(*cloud_back, *cloud_back_trans, transform_rear_to_middle_);

    // 3. 合并点云 (Merge)
    // 直接相加即可，PCL 会自动处理 push_back
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_merged(new pcl::PointCloud<pcl::PointXYZI>);
    *cloud_merged = *cloud_middle + *cloud_front_trans + *cloud_back_trans;

    // 4. 手动构建 PointCloud2 消息 (确保 16字节对齐，适配 BEVFusion)
    sensor_msgs::msg::PointCloud2 output_msg;
    
    // 设置 Header：时间戳严格使用 Middle 雷达的时间
    output_msg.header = msg_middle->header;
    output_msg.header.frame_id = "rslidar"; // 或者使用 msg_middle->header.frame_id

    output_msg.height = 1;
    output_msg.width = cloud_merged->points.size();
    output_msg.is_dense = true;
    output_msg.is_bigendian = false;
    
    // 设置 Fields: x, y, z, intensity (float32)
    sensor_msgs::msg::PointField pf;
    pf.count = 1; 
    pf.datatype = sensor_msgs::msg::PointField::FLOAT32;
    
    pf.name = "x"; pf.offset = 0; output_msg.fields.push_back(pf);
    pf.name = "y"; pf.offset = 4; output_msg.fields.push_back(pf);
    pf.name = "z"; pf.offset = 8; output_msg.fields.push_back(pf);
    pf.name = "intensity"; pf.offset = 12; output_msg.fields.push_back(pf);

    // 关键：强制 PointStep = 16 字节
    output_msg.point_step = 16; 
    output_msg.row_step = output_msg.point_step * output_msg.width;

    // 填充数据 (使用 reinterpret_cast 快速操作内存)
    output_msg.data.resize(output_msg.row_step);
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