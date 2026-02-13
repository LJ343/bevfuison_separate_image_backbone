#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <tf2_ros/transform_broadcaster.h> 
#include <tf2/LinearMath/Quaternion.h>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <nlohmann/json.hpp>

#include <fstream>
#include <vector>
#include <string>
#include <map>
#include <unistd.h> // 用于检查文件存在

using json = nlohmann::json;

class CalibrationPublisher : public rclcpp::Node {
public:
    CalibrationPublisher() : Node("calibration_publisher") {
        // 初始化动态广播器
        tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);

        // [改进] 声明一个参数来获取配置文件路径，默认值设为空
        this->declare_parameter<std::string>("config_path", "");
        
        std::string config_file;
        this->get_parameter("config_path", config_file);

        // 如果参数为空，尝试使用硬编码的默认路径（作为备选）
        if (config_file.empty()) {
            // 请根据你的实际路径修改这里的默认值，或者运行节点时通过参数传入
            config_file = "src/sensor_data_preprocessor/config/final-extrinsic.json";
            RCLCPP_WARN(this->get_logger(), "No 'config_path' parameter provided. Trying default: %s", config_file.c_str());
        }

        // 加载配置
        if (!loadConfig(config_file)) {
            RCLCPP_ERROR(this->get_logger(), "❌ CRITICAL FAILURE: Could not load extrinsic config. TF will NOT be published.");
            // 这里的 return 不会终止节点，但 TF 不会发布
        } else {
            RCLCPP_INFO(this->get_logger(), "✅ Extrinsic config loaded successfully from: %s", config_file.c_str());
        }

        // 定时器：10Hz 更新 TF 时间戳
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(100), 
            std::bind(&CalibrationPublisher::timerCallback, this)
        );
    }

private:
    std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    rclcpp::TimerBase::SharedPtr timer_;
    std::vector<geometry_msgs::msg::TransformStamped> tf_msgs_;

    bool loadConfig(const std::string& filename) {
        // [改进] 先检查文件是否存在
        if (access(filename.c_str(), F_OK) == -1) {
            RCLCPP_ERROR(this->get_logger(), "File does not exist at path: %s", filename.c_str());
            return false;
        }

        std::ifstream f(filename);
        if (!f.is_open()) {
            RCLCPP_ERROR(this->get_logger(), "Exist but cannot open (permission?): %s", filename.c_str());
            return false;
        }

        json cfg;
        try {
            f >> cfg;
        } catch (json::parse_error& e) {
            RCLCPP_ERROR(this->get_logger(), "JSON syntax error in %s: %s", filename.c_str(), e.what());
            return false;
        }

        // 映射关系：JSON Key -> ROS Frame ID
        std::map<std::string, std::string> sensor_map = {
            {"CAM_FRONT_8M", "camera0"},
            {"CAM_FRONT_3M", "camera4"},
            {"CAM_LEFT_3M",  "camera5"},
            {"CAM_RIGHT_3M", "camera7"},
            {"CAM_BACK_3MH", "camera6"},

            //  {"LIDAR_FRONT", "lidar_front"},
            //  {"LIDAR_REAR",  "lidar_rear"}
        };

        bool loaded_any = false;
        for (const auto& [json_key, ros_frame_id] : sensor_map) {
            if (!cfg.contains(json_key)) {
                // 只有当必须的 Key 缺失时才警告
                RCLCPP_WARN(this->get_logger(), "Key '%s' missing in JSON, skipping frame %s.", json_key.c_str(), ros_frame_id.c_str());
                continue;
            }

            // 读取矩阵 (final-extrinsic 是二维数组)
            Eigen::Matrix4d mat;
            try {
                auto mat_data = cfg[json_key];
                for(int r=0; r<4; ++r) {
                    for(int c=0; c<4; ++c) {
                        mat(r, c) = mat_data[r][c];
                    }
                }
            } catch (std::exception& e) {
                RCLCPP_ERROR(this->get_logger(), "Matrix parse error for %s: %s", json_key.c_str(), e.what());
                continue;
            }

            // 提取平移和旋转
            // 这里的矩阵是 T_base_sensor (传感器在base下的位姿)，即 base_link -> sensor 的变换
            Eigen::Vector3d t_vec = mat.block<3, 1>(0, 3);
            Eigen::Matrix3d r_mat = mat.block<3, 3>(0, 0);
            Eigen::Quaterniond q(r_mat);
            q.normalize();

            geometry_msgs::msg::TransformStamped t;
            t.header.stamp = this->now(); 
            t.header.frame_id = "base_link";   // 父坐标系
            t.child_frame_id = ros_frame_id;   // 子坐标系
            
            t.transform.translation.x = t_vec.x();
            t.transform.translation.y = t_vec.y();
            t.transform.translation.z = t_vec.z();
            t.transform.rotation.x = q.x();
            t.transform.rotation.y = q.y();
            t.transform.rotation.z = q.z();
            t.transform.rotation.w = q.w();

            tf_msgs_.push_back(t);
            loaded_any = true;
        }
        
        if (!loaded_any) {
            RCLCPP_ERROR(this->get_logger(), "No valid transforms were loaded from the JSON!");
            return false;
        }

        // 初始发送
        tf_broadcaster_->sendTransform(tf_msgs_);
        return true;
    }

    void timerCallback() {
        if (tf_msgs_.empty()) return;

        rclcpp::Time current_time = this->now();
        for (auto& tf : tf_msgs_) {
            tf.header.stamp = current_time;
        }
        tf_broadcaster_->sendTransform(tf_msgs_);
    }
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<CalibrationPublisher>());
    rclcpp::shutdown();
    return 0;
}