#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <nlohmann/json.hpp> 
#include <fstream>
#include <string>
#include <vector>

using json = nlohmann::json;

class SingleImageResizer : public rclcpp::Node {
public:
    SingleImageResizer() : Node("image_resizer_node") {
        // --- 参数声明 ---
        // 输入话题 (默认: /miivii_gmsl/image0)
        this->declare_parameter("input_topic", "/miivii_gmsl/image0");
        // 输出图像话题 (默认: /miivii_gmsl/image0/resized)
        this->declare_parameter("output_image_topic", "/miivii_gmsl/image0/resized");
        // 输出 Info 话题 (默认: /miivii_gmsl/camera_info0/resized)
        this->declare_parameter("output_info_topic", "/miivii_gmsl/camera_info0/resized");
        // 配置文件路径
        this->declare_parameter("config_path", "src/sensor_data_preprocessor/config/camera_config.json");
        
        // 目标分辨率 (Camera 0 缩放目标 1920x1536)
        this->declare_parameter("target_width", 1920);
        this->declare_parameter("target_height", 1536);

        // --- 获取参数 ---
        std::string input_topic = this->get_parameter("input_topic").as_string();
        std::string output_img_topic = this->get_parameter("output_image_topic").as_string();
        std::string output_info_topic = this->get_parameter("output_info_topic").as_string();
        std::string config_path = this->get_parameter("config_path").as_string();
        
        int target_w = this->get_parameter("target_width").as_int();
        int target_h = this->get_parameter("target_height").as_int();
        target_size_ = cv::Size(target_w, target_h);

        // --- 加载并计算内参 (Camera 0) ---
        if (!loadAndScaleConfig(config_path, target_w, target_h)) {
            RCLCPP_ERROR(this->get_logger(), "Failed to load/scale camera config for Camera 0!");
        }

        // --- 创建订阅者 ---
        // 使用 best_effort 以兼容 rosbag 播放
        sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            input_topic,
            rclcpp::SensorDataQoS().best_effort(), 
            std::bind(&SingleImageResizer::imageCallback, this, std::placeholders::_1)
        );

        // --- 创建发布者 ---
        pub_image_ = this->create_publisher<sensor_msgs::msg::Image>(
            output_img_topic,
            rclcpp::SensorDataQoS().reliable()
        );

        pub_info_ = this->create_publisher<sensor_msgs::msg::CameraInfo>(
            output_info_topic,
            rclcpp::SensorDataQoS().reliable()
        );

        RCLCPP_INFO(this->get_logger(), "Resizer Started: %s -> %s + %s [%dx%d]", 
            input_topic.c_str(), output_img_topic.c_str(), output_info_topic.c_str(), target_w, target_h);
    }

private:
    cv::Size target_size_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_image_;
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr pub_info_;
    sensor_msgs::msg::CameraInfo cached_info_msg_; 

    // 读取 JSON 并缩放内参
    bool loadAndScaleConfig(const std::string& filename, int target_w, int target_h) {
        std::ifstream f(filename);
        if (!f.is_open()) {
            RCLCPP_ERROR(this->get_logger(), "Cannot open json file: %s", filename.c_str());
            return false;
        }
        json cfg;
        f >> cfg;

        if (cfg.empty()) return false;
        
        // 按照 calibration_publisher 的逻辑，Camera 0 通常是 JSON 的第 0 个元素
        auto cam0 = cfg[0]; 

        // 原始分辨率
        double original_w = cam0["width"];
        double original_h = cam0["height"];

        // 原始内参
        double fx = cam0["camera_internal"]["fx"];
        double fy = cam0["camera_internal"]["fy"];
        double cx = cam0["camera_internal"]["cx"];
        double cy = cam0["camera_internal"]["cy"];

        // 计算缩放比例
        double scale_x = (double)target_w / original_w; 
        double scale_y = (double)target_h / original_h;

        // 应用缩放
        fx *= scale_x;
        fy *= scale_y;
        cx *= scale_x;
        cy *= scale_y;

        RCLCPP_INFO(this->get_logger(), "Cam0 Scaled: fx=%.2f fy=%.2f cx=%.2f cy=%.2f", fx, fy, cx, cy);

        // 填充 CameraInfo 静态数据
        cached_info_msg_.width = target_w;
        cached_info_msg_.height = target_h;
        cached_info_msg_.distortion_model = "plumb_bob";
        cached_info_msg_.d = {0.0, 0.0, 0.0, 0.0, 0.0}; // 已去畸变，D=0
        cached_info_msg_.k = {fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0};
        cached_info_msg_.r = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        cached_info_msg_.p = {fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0};

        return true;
    }

    void imageCallback(const sensor_msgs::msg::Image::SharedPtr msg) {
        cv_bridge::CvImagePtr cv_ptr;
        try {
            // 获取原始图像数据 (保持原 Encoding)
            cv_ptr = cv_bridge::toCvCopy(msg, msg->encoding);
        } catch (const cv_bridge::Exception& e) {
            RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
            return;
        }

        // [修改] 直接 Resize，不进行颜色空间转换
        // 无论输入是 bgr8 还是 rgb8，都保持原样处理
        cv::Mat resized_img;
        cv::resize(cv_ptr->image, resized_img, target_size_, 0, 0, cv::INTER_LINEAR);

        // 发布图像
        // [关键] 使用 msg->encoding 保持输出编码与输入一致 (例如 "bgr8")
        auto out_img_msg = cv_bridge::CvImage(msg->header, msg->encoding, resized_img).toImageMsg();
        pub_image_->publish(*out_img_msg);

        // 发布 CameraInfo (时间戳必须与 Image 对齐)
        sensor_msgs::msg::CameraInfo current_info = cached_info_msg_;
        current_info.header = msg->header;
        
        // 注意：Frame ID 会自动继承自 Image 消息
        // 如果 Image 的 frame_id 不是 "camera0"，但你需要它是 "camera0"，请取消下行注释
        // current_info.header.frame_id = "camera0";

        pub_info_->publish(current_info);
    }
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<SingleImageResizer>());
    rclcpp::shutdown();
    return 0;
}