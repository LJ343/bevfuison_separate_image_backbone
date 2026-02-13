#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
// [新增] 必须包含图像处理头文件
#include <opencv2/imgproc.hpp>

class SingleImageResizer : public rclcpp::Node {
public:
    SingleImageResizer() : Node("image_resizer_node") {
        // 参数声明
        this->declare_parameter("input_topic", "/miivii_gmsl/image0/undistorted");
        this->declare_parameter("output_topic", "/miivii_gmsl/image0/undistorted/resized");
        this->declare_parameter("target_width", 1920);
        this->declare_parameter("target_height", 1536);

        // 获取参数
        std::string input_topic = this->get_parameter("input_topic").as_string();
        std::string output_topic = this->get_parameter("output_topic").as_string();
        int target_w = this->get_parameter("target_width").as_int();
        int target_h = this->get_parameter("target_height").as_int();
        target_size_ = cv::Size(target_w, target_h);

        // 创建订阅者 (Best Effort 适配 Bag 播放)
        sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            input_topic,
            rclcpp::SensorDataQoS().best_effort(), 
            std::bind(&SingleImageResizer::imageCallback, this, std::placeholders::_1)
        );

        // 创建发布者
        pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            output_topic,
            rclcpp::SensorDataQoS().reliable()
        );

        RCLCPP_INFO(this->get_logger(), "Resizer Started: %s -> %s [%dx%d]", 
            input_topic.c_str(), output_topic.c_str(), target_w, target_h);
    }

private:
    void imageCallback(const sensor_msgs::msg::Image::SharedPtr msg) {
        cv_bridge::CvImagePtr cv_ptr;
        try {
            // 使用 toCvCopy 获得可修改的图像数据
            // 注意：这里先不管原始编码，等下统一处理
            cv_ptr = cv_bridge::toCvCopy(msg, msg->encoding);
        } catch (const cv_bridge::Exception& e) {
            RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
            return;
        }

        // [关键修改] 颜色空间转换: BGR -> RGB
        // BEVFusion 需要 RGB，但 Bag 里通常是 BGR (导致人脸发蓝)
        cv::Mat rgb_img;
        if (cv_ptr->image.channels() == 3) {
            // 假设原始数据是 BGR (OpenCV 默认)，转换为 RGB
            cv::cvtColor(cv_ptr->image, rgb_img, cv::COLOR_BGR2RGB);
        } else {
            rgb_img = cv_ptr->image;
        }

        // 执行 Resize (即使原图尺寸一样，跑一遍也无妨，保证输出统一)
        cv::Mat resized_img;
        cv::resize(rgb_img, resized_img, target_size_, 0, 0, cv::INTER_LINEAR);

        // 发布: 必须明确指定 encoding 为 "rgb8"
        auto out_msg = cv_bridge::CvImage(msg->header, "rgb8", resized_img).toImageMsg();
        pub_->publish(*out_msg);
    }

    cv::Size target_size_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<SingleImageResizer>());
    rclcpp::shutdown();
    return 0;
}