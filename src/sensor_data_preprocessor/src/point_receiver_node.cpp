#include <memory>
#include <vector>
#include <iostream>
#include <cstring> 

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"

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
    // [优化] QoS 设置：使用 BestEffort 以减少通信堆积，KEEP_LAST 1 保证拿到最新的
    rclcpp::QoS qos(rclcpp::KeepLast(1));
    qos.best_effort();
    qos.durability_volatile();
    
    pub_merged_cloud_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
      "/merged/pointcloud", qos);

    // 订阅者 QoS
    auto rmw_qos = rclcpp::SensorDataQoS().get_rmw_qos_profile();
    sub_front_.subscribe(this, "/front/rslidar_points_unique", rmw_qos);
    sub_back_.subscribe(this, "/back/rslidar_points_unique", rmw_qos);
    sub_middle_.subscribe(this, "/middle_helios/rslidar_points_unique", rmw_qos);

    // [优化] 队列大小设为 10 即可，太大的队列会增加延迟
    sync_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
      SyncPolicy(10), sub_front_, sub_back_, sub_middle_);

    sync_->registerCallback(std::bind(&PointReceiverNode::syncCallback, this, _1, _2, _3));

    RCLCPP_INFO(this->get_logger(), "🚀 Ultimate Fast Merge Node Started (Orin Optimized).");
  }

private:
  using PointCloud2 = sensor_msgs::msg::PointCloud2;
  typedef message_filters::sync_policies::ApproximateTime<PointCloud2, PointCloud2, PointCloud2> SyncPolicy;

  message_filters::Subscriber<PointCloud2> sub_front_;
  message_filters::Subscriber<PointCloud2> sub_back_;
  message_filters::Subscriber<PointCloud2> sub_middle_;
  std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;
  rclcpp::Publisher<PointCloud2>::SharedPtr pub_merged_cloud_;

  // [核心优化] 成员变量缓存，实现内存复用
  sensor_msgs::msg::PointCloud2 output_msg_cache_;

  void syncCallback(
    const PointCloud2::ConstSharedPtr& msg_front,
    const PointCloud2::ConstSharedPtr& msg_back,
    const PointCloud2::ConstSharedPtr& msg_middle)
  {
    // 1. 计算总点数
    const size_t total_points = msg_front->width * msg_front->height + 
                                msg_back->width * msg_back->height + 
                                msg_middle->width * msg_middle->height;

    // 2. 准备输出消息 (复用 output_msg_cache_)
    sensor_msgs::msg::PointCloud2& output = output_msg_cache_;
    
    output.header = msg_middle->header;
    output.header.frame_id = "base_link"; 
    output.height = 1;
    output.width = total_points;
    output.is_dense = true;
    output.is_bigendian = false;
    output.point_step = 16; // 强制 16 字节对齐 (x,y,z,i)
    output.row_step = output.point_step * output.width;
    
    // 初始化 Fields (仅执行一次)
    if (output.fields.empty()) {
        output.fields.resize(4);
        output.fields[0].name = "x"; output.fields[0].offset = 0; output.fields[0].datatype = 7; output.fields[0].count = 1;
        output.fields[1].name = "y"; output.fields[1].offset = 4; output.fields[1].datatype = 7; output.fields[1].count = 1;
        output.fields[2].name = "z"; output.fields[2].offset = 8; output.fields[2].datatype = 7; output.fields[2].count = 1;
        output.fields[3].name = "intensity"; output.fields[3].offset = 12; output.fields[3].datatype = 7; output.fields[3].count = 1;
    }

    // 3. 调整容器大小 (如果 capacity 足够，这里不耗时)
    output.data.resize(output.row_step);

    // 4. 获取目标指针
    uint8_t* dest_ptr = output.data.data();
    
    // [核心优化] 定义拷贝函数
    auto fast_copy = [&](const PointCloud2::ConstSharedPtr& src_msg) {
        const uint8_t* src_ptr = src_msg->data.data();
        const size_t num_points = src_msg->width * src_msg->height;
        const size_t src_step = src_msg->point_step; 

        // 如果源也是 16 字节，直接整块拷贝 (最快路径)
        if (src_step == 16) {
            size_t block_size = num_points * 16;
            std::memcpy(dest_ptr, src_ptr, block_size);
            dest_ptr += block_size;
        } 
        else {
            // 你的源数据是 26 字节，需要跳跃拷贝。
            // 使用 std::memcpy 而不是手写赋值，因为源地址可能不对齐 (26不是4的倍数)
            // 现代编译器会自动将固定大小的 memcpy 优化为寄存器指令
            for (size_t i = 0; i < num_points; ++i) {
                // 拷贝前 16 字节 (x,y,z,i)
                std::memcpy(dest_ptr, src_ptr, 16);
                
                dest_ptr += 16;       // 目标前进 16
                src_ptr += src_step;  // 源前进 26
            }
        }
    };

    // 依次处理，顺序不影响，看你需求
    fast_copy(msg_middle);
    fast_copy(msg_front);
    fast_copy(msg_back);

    // 5. 发布
    pub_merged_cloud_->publish(output);
  }
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PointReceiverNode>());
  rclcpp::shutdown();
  return 0;
}