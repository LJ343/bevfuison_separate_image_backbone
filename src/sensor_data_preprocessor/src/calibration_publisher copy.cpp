#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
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
        // 声明 use_sim_time 参数 (非常重要，用于和 Bag 时间同步)
        // this->declare_parameter("use_sim_time", false);

        tf_broadcaster_ = std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);

        // 加载配置
        if (!loadConfig("camera_config.json")) {
            RCLCPP_ERROR(this->get_logger(), "Failed to load camera_config.json");
        }

        // 设置定时器频率为 10Hz (100ms)
        // 这样 CameraInfo 的发布频率就会和 Image (10Hz) 保持一致
        // timer_ = this->create_wall_timer(
        //     std::chrono::milliseconds(100), 
        //     std::bind(&CalibrationPublisher::timerCallback, this)
        // );
    }

private:
    // struct CameraData {
    //     rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr pub;
    //     sensor_msgs::msg::CameraInfo msg;
    // };

    // std::vector<CameraData> cameras_;
    std::shared_ptr<tf2_ros::StaticTransformBroadcaster> tf_broadcaster_;
    // rclcpp::TimerBase::SharedPtr timer_;
    std::vector<geometry_msgs::msg::TransformStamped> tf_msgs_;

    bool loadConfig(const std::string& filename) {
        std::ifstream f(filename);
        if (!f.is_open()) {
            RCLCPP_ERROR(this->get_logger(), "Cannot open json file: %s", filename.c_str());
            return false;
        }
        json cfg;
        f >> cfg;

        // [关键修改 2] 定义相机 ID 映射
        // JSON Index 0 -> Camera 0
        // JSON Index 1 -> Camera 4
        // JSON Index 2 -> Camera 5
        // ... 以此类推
        std::vector<int> real_cam_ids = {0, 4, 5, 6, 7};

        int i = 0;
        for (const auto& cam : cfg) {
            // 防止 JSON 条目多于映射表
            if (i >= real_cam_ids.size()) break;

            int real_id = real_cam_ids[i];

            // 1. Frame ID (必须和 Bag 里的图片 Frame ID 一致)
            // Bag 里 image4 的 frame_id 是 "camera4"，所以这里必须拼成 "camera4"
            std::string frame_id = "camera" + std::to_string(real_id);
            
            // // 2. 话题名
            // std::string topic_name = "/camera/camera" + std::to_string(real_id) + "/camera_info";

            // auto pub = this->create_publisher<sensor_msgs::msg::CameraInfo>(topic_name, 10);
            
            // sensor_msgs::msg::CameraInfo msg;
            // msg.header.frame_id = frame_id;

            // // --- 内参处理 ---
            // int width = cam["width"];
            // int height = cam["height"];
            // double fx = cam["camera_internal"]["fx"];
            // double fy = cam["camera_internal"]["fy"];
            // double cx = cam["camera_internal"]["cx"];
            // double cy = cam["camera_internal"]["cy"];

            // // [逻辑] 只有 Camera 0 需要缩放 (4K -> 2K)
            // if (real_id == 0) {
            //     double scale_x = 1920.0 / 3840.0;
            //     double scale_y = 1536.0 / 2160.0;
            //     width = 1920; height = 1536;
            //     fx *= scale_x; fy *= scale_y;
            //     cx *= scale_x; cy *= scale_y;
            // }

            // msg.width = width;
            // msg.height = height;
            // msg.distortion_model = "plumb_bob";
            // msg.d = {0.0, 0.0, 0.0, 0.0, 0.0};
            // msg.k = {fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0};
            // msg.r = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
            // msg.p = {fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0};

            // cameras_.push_back({pub, msg});

            // --- TF 处理 ---
            std::vector<double> ext_vec = cam["camera_external"];
            Eigen::Matrix4d mat;
            for(int r=0; r<4; ++r) 
                for(int c=0; c<4; ++c) 
                    mat(r, c) = ext_vec[r*4 + c];

            // TF 计算
            Eigen::Matrix4d inv_mat = mat.inverse(); // Lidar -> Camera 转 Camera -> Lidar
            Eigen::Vector3d t_vec = inv_mat.block<3, 1>(0, 3);
            Eigen::Matrix3d r_mat = inv_mat.block<3, 3>(0, 0);
            Eigen::Quaterniond q(r_mat);

            geometry_msgs::msg::TransformStamped t;
            t.header.stamp = rclcpp::Time(0); // 静态 TF 时间戳为 0
            t.header.frame_id = "base_link"; // Lidar Frame
            t.child_frame_id = frame_id; // "camera4" 等
            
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

        tf_broadcaster_->sendTransform(tf_msgs_);
        return true;
    }

    // void timerCallback() {
    //     // [关键] 获取当前时间 (如果是 sim time，会自动获取 bag 时间)
    //     auto current_time = this->now();
    //     for (auto& cam : cameras_) {
    //         cam.msg.header.stamp = current_time;
    //         cam.pub->publish(cam.msg);
    //     }
    // }
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<CalibrationPublisher>());
    rclcpp::shutdown();
    return 0;
}