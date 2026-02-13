#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp> 
#include <fstream>
#include <string>
#include <vector>
#include <map>

using json = nlohmann::json;

struct CameraConfigData {
    double fx, fy, cx, cy;
    int width, height;
};

class MultiImageResizer : public rclcpp::Node {
public:
    MultiImageResizer() : Node("multi_image_resizer_node") {
        // --- 参数声明 ---
        this->declare_parameter("config_path", "src/sensor_data_preprocessor/config/camera_config.json");
        this->declare_parameter("target_height", 384);
        this->declare_parameter("target_width", 704);

        std::string config_path = this->get_parameter("config_path").as_string();
        target_h_ = this->get_parameter("target_height").as_int();
        target_w_ = this->get_parameter("target_width").as_int();

        // 1. 加载所有相机的原始内参
        if (!loadConfigFile(config_path)) {
            RCLCPP_ERROR(this->get_logger(), "Failed to load camera config!");
            return;
        }

        // 2. 定义相机映射关系: Topic名 -> JSON中的索引
        // 根据你的 topic list 和 camera_config.json 推断的映射
        // 请务必根据实际情况确认 index 是否对应！
        std::vector<std::pair<std::string, int>> camera_map = {
            {"/miivii_gmsl/image0", 0}, // 假设 image0 对应 json[0] (3840x2160 or 1920x1536)
            {"/miivii_gmsl/image4", 1},
            {"/miivii_gmsl/image5", 2},
            {"/miivii_gmsl/image6", 3},
            {"/miivii_gmsl/image7", 4}
        };

        // 3. 初始化所有发布者和订阅者
        for (const auto& [topic, json_idx] : camera_map) {
            setupCamera(topic, json_idx);
        }

        RCLCPP_INFO(this->get_logger(), "🚀 Multi-Camera Resizer Initialized. Target: %dx%d", target_w_, target_h_);
    }

private:
    int target_w_, target_h_;
    std::vector<CameraConfigData> original_configs_;
    
    // 存储每个相机的处理句柄
    struct CameraHandler {
        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub;
        rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_image;
        rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr pub_info;
        sensor_msgs::msg::CameraInfo scaled_info;
    };
    std::vector<std::shared_ptr<CameraHandler>> handlers_;

    bool loadConfigFile(const std::string& filename) {
        std::ifstream f(filename);
        if (!f.is_open()) return false;
        json cfg;
        try {
            f >> cfg;
            for (const auto& item : cfg) {
                CameraConfigData c;
                c.width = item["width"];
                c.height = item["height"];
                c.fx = item["camera_internal"]["fx"];
                c.fy = item["camera_internal"]["fy"];
                c.cx = item["camera_internal"]["cx"];
                c.cy = item["camera_internal"]["cy"];
                original_configs_.push_back(c);
            }
        } catch (const std::exception& e) {
            RCLCPP_ERROR(this->get_logger(), "JSON Error: %s", e.what());
            return false;
        }
        return true;
    }

    void setupCamera(const std::string& input_topic, int json_idx) {
        if (json_idx < 0 || json_idx >= (int)original_configs_.size()) {
            RCLCPP_ERROR(this->get_logger(), "Invalid JSON index %d for topic %s", json_idx, input_topic.c_str());
            return;
        }

        auto handler = std::make_shared<CameraHandler>();
        
        // --- 预计算缩放后的 CameraInfo ---
        const auto& orig = original_configs_[json_idx];
        double scale_x = (double)target_w_ / orig.width;
        double scale_y = (double)target_h_ / orig.height;

        handler->scaled_info.width = target_w_;
        handler->scaled_info.height = target_h_;
        handler->scaled_info.distortion_model = "plumb_bob";
        handler->scaled_info.d = {0, 0, 0, 0, 0}; // 假设已去畸变
        
        // K Matrix
        double fx = orig.fx * scale_x;
        double fy = orig.fy * scale_y;
        double cx = orig.cx * scale_x;
        double cy = orig.cy * scale_y;
        
        handler->scaled_info.k = {fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0};
        handler->scaled_info.r = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        handler->scaled_info.p = {fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0};

        // --- 设置 Topic 名称 ---
        std::string output_image_topic = input_topic + "/resized"; // e.g. /miivii_gmsl/image0/resized
        // CameraInfo 名字通常要把 /imageX 换成 /camera_infoX
        std::string input_base = input_topic.substr(0, input_topic.find_last_of('/')); // /miivii_gmsl
        std::string cam_name = input_topic.substr(input_topic.find_last_of('/') + 1); // image0
        // 替换 image -> camera_info
        std::string info_name = cam_name;
        size_t pos = info_name.find("image");
        if (pos != std::string::npos) info_name.replace(pos, 5, "camera_info");
        
        std::string output_info_topic = input_base + "/" + info_name + "/resized";

        // --- 创建 Pub/Sub ---
        handler->pub_image = this->create_publisher<sensor_msgs::msg::Image>(
            output_image_topic, rclcpp::SensorDataQoS().reliable());
        
        handler->pub_info = this->create_publisher<sensor_msgs::msg::CameraInfo>(
            output_info_topic, rclcpp::SensorDataQoS().reliable());

        // 使用 Lambda 捕获 handler 指针
        handler->sub = this->create_subscription<sensor_msgs::msg::Image>(
            input_topic, rclcpp::SensorDataQoS().best_effort(),
            [this, handler](const sensor_msgs::msg::Image::SharedPtr msg) {
                this->processImage(msg, handler);
            });

        handlers_.push_back(handler);
        RCLCPP_INFO(this->get_logger(), "Map: %s -> %s (Scale: %.2f, %.2f)", 
            input_topic.c_str(), output_image_topic.c_str(), scale_x, scale_y);
    }

    void processImage(const sensor_msgs::msg::Image::SharedPtr msg, std::shared_ptr<CameraHandler> handler) {
        cv_bridge::CvImagePtr cv_ptr;
        try {
            cv_ptr = cv_bridge::toCvCopy(msg, msg->encoding);
        } catch (...) { return; }

        cv::Mat resized_img;
        // [核心原理] CPU 端双线性插值，等效于 CUDA 的 resize
        cv::resize(cv_ptr->image, resized_img, cv::Size(target_w_, target_h_), 0, 0, cv::INTER_LINEAR);

        auto out_msg = cv_bridge::CvImage(msg->header, msg->encoding, resized_img).toImageMsg();
        
        // 更新 Info 时间戳并发布
        handler->scaled_info.header = msg->header;
        
        handler->pub_image->publish(*out_msg);
        handler->pub_info->publish(handler->scaled_info);
    }
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MultiImageResizer>());
    rclcpp::shutdown();
    return 0;
}