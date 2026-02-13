#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
// [修改 1] 引入动态广播器头文件
#include <tf2_ros/transform_broadcaster.h> 
#include <tf2/LinearMath/Quaternion.h>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <nlohmann/json.hpp>

#include <fstream>
#include <vector>
#include <string>

using json = nlohmann::json;

class CalibrationPublisher : public rclcpp::Node {
public:
    CalibrationPublisher() : Node("calibration_publisher") {
        // use_sim_time 在 launch 中设置，这里只需声明
        // this->declare_parameter("use_sim_time", false);

        // [修改 2] 初始化动态广播器 (TransformBroadcaster)
        // 注意：不是 StaticTransformBroadcaster
        tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);

        // 加载配置
        if (!loadConfig("src/sensor_data_preprocessor/config/camera_config.json")) {
            RCLCPP_ERROR(this->get_logger(), "Failed to load camera_config.json");
        } else {
            RCLCPP_INFO(this->get_logger(), "Camera config loaded. Starting TF broadcast.");
        }

        // 定时器：10Hz 更新 TF 时间戳
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(100), 
            std::bind(&CalibrationPublisher::timerCallback, this)
        );
    }

private:
    // [修改 3] 类型改为 TransformBroadcaster
    std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    
    rclcpp::TimerBase::SharedPtr timer_;
    std::vector<geometry_msgs::msg::TransformStamped> tf_msgs_;

    bool loadConfig(const std::string& filename) {
        std::ifstream f(filename);
        if (!f.is_open()) {
            RCLCPP_ERROR(this->get_logger(), "Cannot open json file: %s. Check run_realtime.sh copy step!", filename.c_str());
            return false;
        }
        json cfg;
        f >> cfg;

        std::vector<int> real_cam_ids = {0, 4, 5, 6, 7};

        int i = 0;
        for (const auto& cam : cfg) {
            if (i >= real_cam_ids.size()) break;

            int real_id = real_cam_ids[i];
            std::string frame_id = "camera" + std::to_string(real_id);
            
            // --- TF 处理 ---
            std::vector<double> ext_vec = cam["camera_external"];
            Eigen::Matrix4d mat;
            for(int r=0; r<4; ++r) 
                for(int c=0; c<4; ++c) 
                    mat(r, c) = ext_vec[r*4 + c];

            // TF 计算 (保留 inverse，因为这是点云到相机的投影矩阵)
            Eigen::Matrix4d inv_mat = mat.inverse(); 
            Eigen::Vector3d t_vec = inv_mat.block<3, 1>(0, 3);
            Eigen::Matrix3d r_mat = inv_mat.block<3, 3>(0, 0);
            Eigen::Quaterniond q(r_mat);

            geometry_msgs::msg::TransformStamped t;
            // 初始时间戳，稍后会被定时器更新
            t.header.stamp = this->now(); 
            t.header.frame_id = "rslidar"; 
            t.child_frame_id = frame_id;
            
            t.transform.translation.x = t_vec.x();
            t.transform.translation.y = t_vec.y();
            t.transform.translation.z = t_vec.z();
            t.transform.rotation.x = q.x();
            t.transform.rotation.y = q.y();
            t.transform.rotation.z = q.z();
            t.transform.rotation.w = q.w();

            tf_msgs_.push_back(t);
            i++;
        }
        
        // 初始发送一次
        tf_broadcaster_->sendTransform(tf_msgs_);
        return true;
    }

    void timerCallback() {
        rclcpp::Time current_time = this->now();

        
        
        // 遍历所有存储的 TF，更新时间戳为当前时间
        for (auto& tf : tf_msgs_) {
            tf.header.stamp = current_time;
        }
        
        // 发布到动态 /tf 话题
        tf_broadcaster_->sendTransform(tf_msgs_);
    }
    // void timerCallback() {
    //     // [修改] 获取当前时间，并往后推 0.1s，确保覆盖数据延迟
    //     rclcpp::Time future_time = this->now() + rclcpp::Duration::from_seconds(0.1);
        
    //     for (auto& tf : tf_msgs_) {
    //         tf.header.stamp = future_time;
    //     }
        
    //     tf_broadcaster_->sendTransform(tf_msgs_);
    // }
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<CalibrationPublisher>());
    rclcpp::shutdown();
    return 0;
}