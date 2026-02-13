// Copyright 2025 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "autoware/bevfusion/bevfusion_trt.hpp"

#include "autoware/bevfusion/bevfusion_config.hpp"
#include "autoware/bevfusion/preprocess/point_type.hpp"
#include "autoware/bevfusion/preprocess/precomputed_features.hpp"
#include "autoware/bevfusion/preprocess/preprocess_kernel.hpp"
#include "autoware/bevfusion/ros_utils.hpp"

#include <autoware/cuda_utils/cuda_utils.hpp>
#include <autoware/point_types/memory.hpp>
#include <autoware/universe_utils/math/constants.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace autoware::bevfusion
{

BEVFusionTRT::BEVFusionTRT(
  const TrtBEVFusionConfig & trt_config, const DensificationParam & densification_param,
  const BEVFusionConfig & config)
: config_(config)
{
  vg_ptr_ = std::make_unique<VoxelGenerator>(densification_param, config_, stream_);

  stop_watch_ptr_ =
    std::make_unique<autoware::universe_utils::StopWatch<std::chrono::milliseconds>>();
  stop_watch_ptr_->tic("processing/inner");

  initPtr();
  initTrt(trt_config);

  // CHECK_CUDA_ERROR(cudaStreamCreate(&stream_));

  // // [新增] 初始化图像流和事件
  // CHECK_CUDA_ERROR(cudaStreamCreate(&stream_image_));
  // CHECK_CUDA_ERROR(cudaEventCreate(&image_backbone_done_event_));
  
  // [优化] 设置流优先级
  // 1. 获取当前设备的优先级范围
  int leastPriority, greatestPriority;
  cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority);
  // 注意：数值越小，优先级越高 (通常 greatestPriority 是一个负数或0，leastPriority 是正数)
  // 例如: greatest = -1 (High), least = 0 (Low)

  // 2. 创建高优先级流给 LiDAR (主流)
  // LiDAR 需要快速返回 Voxel 数量，CPU 此时在阻塞等待，所以必须最快！
  CHECK_CUDA_ERROR(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, greatestPriority));

  // 3. 创建低优先级流给 Image Backbone
  // Backbone 计算量大，且 CPU 不等待它（直到最后），所以可以稍微让路
  CHECK_CUDA_ERROR(cudaStreamCreateWithPriority(&stream_image_, cudaStreamNonBlocking, leastPriority));
  
  CHECK_CUDA_ERROR(cudaEventCreate(&image_backbone_done_event_));

  camera_streams_.resize(config_.num_cameras_);
  for (std::int64_t i = 0; i < config_.num_cameras_; i++) {
    CHECK_CUDA_ERROR(cudaStreamCreate(&camera_streams_[i]));
  }
}

BEVFusionTRT::~BEVFusionTRT()
{
  if (stream_) {
    cudaStreamSynchronize(stream_);
    cudaStreamDestroy(stream_);
  }

  // [新增] 清理图像流和事件
  if (stream_image_) {
    cudaStreamSynchronize(stream_image_);
    cudaStreamDestroy(stream_image_);
  }
  if (image_backbone_done_event_) {
    cudaEventDestroy(image_backbone_done_event_);
  }

  for (std::int64_t i = 0; i < config_.num_cameras_; i++) {
    if (camera_streams_[i]) {
      cudaStreamSynchronize(camera_streams_[i]);
      cudaStreamDestroy(camera_streams_[i]);
    }
  }
}

void BEVFusionTRT::initPtr()
{
  // point cloud to voxels
  voxel_features_size_ =
    config_.max_num_voxels_ * config_.max_points_per_voxel_ * config_.num_point_feature_size_;
  voxel_coords_size_ = 3 * config_.max_num_voxels_;

  // output of TRT -- input of post-process
  bbox_pred_size_ = config_.num_proposals_ * config_.num_box_values_;
  label_pred_output_d_ = autoware::cuda_utils::make_unique<std::int64_t[]>(config_.num_proposals_);
  bbox_pred_output_d_ = autoware::cuda_utils::make_unique<float[]>(bbox_pred_size_);
  score_output_d_ = autoware::cuda_utils::make_unique<float[]>(config_.num_proposals_);

  // lidar branch
  voxel_features_d_ = autoware::cuda_utils::make_unique<float[]>(voxel_features_size_);
  voxel_coords_d_ = autoware::cuda_utils::make_unique<std::int32_t[]>(voxel_coords_size_);
  num_points_per_voxel_d_ =
    autoware::cuda_utils::make_unique<std::int32_t[]>(config_.max_num_voxels_);
  points_d_ = autoware::cuda_utils::make_unique<float[]>(
    config_.cloud_capacity_ * config_.num_point_feature_size_);

  // pre computed tensors
  if (config_.sensor_fusion_) {
    lidar2image_d_ = autoware::cuda_utils::make_unique<float[]>(
      config_.num_cameras_ * BEVFusionConfig::kTransformMatrixDim *
      BEVFusionConfig::kTransformMatrixDim);
    std::int64_t num_geom_feats = config_.num_cameras_ * config_.features_height_ *
                                  config_.features_width_ * config_.num_depth_features_;
    geom_feats_d_ = autoware::cuda_utils::make_unique<std::int32_t[]>(
      BEVFusionConfig::kTransformMatrixDim * num_geom_feats);
    kept_d_ = autoware::cuda_utils::make_unique<std::uint8_t[]>(num_geom_feats);
    ranks_d_ = autoware::cuda_utils::make_unique<std::int64_t[]>(num_geom_feats);
    indices_d_ = autoware::cuda_utils::make_unique<std::int64_t[]>(num_geom_feats);

    // image branch
    roi_tensor_d_ = autoware::cuda_utils::make_unique<std::uint8_t[]>(
      config_.num_cameras_ * config_.roi_height_ * config_.roi_width_ *
      BEVFusionConfig::kNumRGBChannels);
    for (std::int64_t camera_id = 0; camera_id < config_.num_cameras_; camera_id++) {
      image_buffers_d_.emplace_back(
        autoware::cuda_utils::make_unique<std::uint8_t[]>(
          config_.raw_image_height_ * config_.raw_image_width_ * BEVFusionConfig::kNumRGBChannels));
    }
    camera_masks_d_ = autoware::cuda_utils::make_unique<float[]>(config_.num_cameras_);

    // buffers for fusion model with separate image backbone
    image_feats_d_ = autoware::cuda_utils::make_unique<float[]>(
      config_.num_cameras_ * config_.image_feature_channel_ * config_.features_height_ *
      config_.features_width_);
    img_aug_matrix_d_ = autoware::cuda_utils::make_unique<float[]>(
      config_.num_cameras_ * BEVFusionConfig::kTransformMatrixDim *
      BEVFusionConfig::kTransformMatrixDim);
  }

  pre_ptr_ = std::make_unique<PreprocessCuda>(config_, stream_, true);
  post_ptr_ = std::make_unique<PostprocessCuda>(config_, stream_);
}

void BEVFusionTRT::initTrt(const TrtBEVFusionConfig & trt_config)
{
  setupImageBackbone(trt_config);

  // Initialize main network
  std::vector<autoware::tensorrt_common::NetworkIO> network_io;

  // Lidar branch
  network_io.emplace_back(
    "voxels",
    nvinfer1::Dims{3, {-1, config_.max_points_per_voxel_, config_.num_point_feature_size_}});
  network_io.emplace_back("num_points_per_voxel", nvinfer1::Dims{1, {-1}});
  network_io.emplace_back("coors", nvinfer1::Dims{2, {-1, BEVFusionConfig::kNum3DCoords}});

  // Camera branch (only for fusion mode)
  addCameraNetworkIO(network_io);

  // Outputs
  network_io.emplace_back(
    "bbox_pred", nvinfer1::Dims{2, {config_.num_box_values_, config_.num_proposals_}});
  network_io.emplace_back("score", nvinfer1::Dims{1, {config_.num_proposals_}});
  network_io.emplace_back("label_pred", nvinfer1::Dims{1, {config_.num_proposals_}});

  std::vector<autoware::tensorrt_common::ProfileDims> profile_dims;

  // Lidar branch
  profile_dims.emplace_back(
    "voxels",
    nvinfer1::Dims{
      3, {config_.voxels_num_[0], config_.max_points_per_voxel_, config_.num_point_feature_size_}},
    nvinfer1::Dims{
      3, {config_.voxels_num_[1], config_.max_points_per_voxel_, config_.num_point_feature_size_}},
    nvinfer1::Dims{
      3, {config_.voxels_num_[2], config_.max_points_per_voxel_, config_.num_point_feature_size_}});

  profile_dims.emplace_back(
    "num_points_per_voxel", nvinfer1::Dims{1, {config_.voxels_num_[0]}},
    nvinfer1::Dims{1, {config_.voxels_num_[1]}}, nvinfer1::Dims{1, {config_.voxels_num_[2]}});

  profile_dims.emplace_back(
    "coors", nvinfer1::Dims{2, {config_.voxels_num_[0], BEVFusionConfig::kNum3DCoords}},
    nvinfer1::Dims{2, {config_.voxels_num_[1], BEVFusionConfig::kNum3DCoords}},
    nvinfer1::Dims{2, {config_.voxels_num_[2], BEVFusionConfig::kNum3DCoords}});

  // Camera branch (only for fusion mode)
  addCameraProfileDims(profile_dims);

  auto network_io_ptr =
    std::make_unique<std::vector<autoware::tensorrt_common::NetworkIO>>(network_io);
  auto profile_dims_ptr =
    std::make_unique<std::vector<autoware::tensorrt_common::ProfileDims>>(profile_dims);

  network_trt_ptr_ = std::make_unique<autoware::tensorrt_common::TrtCommon>(
    trt_config.common, std::make_shared<autoware::tensorrt_common::Profiler>(),
    std::vector<std::string>{config_.plugins_path_});

  if (!network_trt_ptr_->setup(std::move(profile_dims_ptr), std::move(network_io_ptr))) {
    throw std::runtime_error("Failed to setup TRT engine.");
  }

  network_trt_ptr_->setTensorAddress("voxels", voxel_features_d_.get());
  network_trt_ptr_->setTensorAddress("num_points_per_voxel", num_points_per_voxel_d_.get());
  network_trt_ptr_->setTensorAddress("coors", voxel_coords_d_.get());

  setSensorFusionTensorAddresses();

  network_trt_ptr_->setTensorAddress("label_pred", label_pred_output_d_.get());
  network_trt_ptr_->setTensorAddress("bbox_pred", bbox_pred_output_d_.get());
  network_trt_ptr_->setTensorAddress("score", score_output_d_.get());
}

void BEVFusionTRT::setupImageBackbone(const TrtBEVFusionConfig & trt_config)
{
  if (!config_.sensor_fusion_ || !trt_config.image_backbone.has_value()) {
    return;
  }

  std::vector<autoware::tensorrt_common::NetworkIO> image_backbone_io;
  image_backbone_io.emplace_back(
    "imgs", nvinfer1::Dims{
              4, {-1, BEVFusionConfig::kNumRGBChannels, config_.roi_height_, config_.roi_width_}});
  image_backbone_io.emplace_back(
    "image_feats",
    nvinfer1::Dims{
      4, {-1, config_.image_feature_channel_, config_.features_height_, config_.features_width_}});

  std::vector<autoware::tensorrt_common::ProfileDims> image_backbone_profiles;
  image_backbone_profiles.emplace_back(
    "imgs",
    nvinfer1::Dims{
      4, {1, BEVFusionConfig::kNumRGBChannels, config_.roi_height_, config_.roi_width_}},
    nvinfer1::Dims{
      4,
      {config_.num_cameras_, BEVFusionConfig::kNumRGBChannels, config_.roi_height_,
       config_.roi_width_}},
    nvinfer1::Dims{
      4,
      {config_.num_cameras_, BEVFusionConfig::kNumRGBChannels, config_.roi_height_,
       config_.roi_width_}});

  auto image_backbone_io_ptr =
    std::make_unique<std::vector<autoware::tensorrt_common::NetworkIO>>(image_backbone_io);
  auto image_backbone_profiles_ptr =
    std::make_unique<std::vector<autoware::tensorrt_common::ProfileDims>>(image_backbone_profiles);

  image_backbone_trt_ptr_ = std::make_unique<autoware::tensorrt_common::TrtCommon>(
    trt_config.image_backbone.value(), std::make_shared<autoware::tensorrt_common::Profiler>(),
    std::vector<std::string>{config_.plugins_path_});

  if (!image_backbone_trt_ptr_->setup(
        std::move(image_backbone_profiles_ptr), std::move(image_backbone_io_ptr))) {
    throw std::runtime_error("Failed to setup image backbone TRT engine.");
  }

  image_backbone_trt_ptr_->setTensorAddress("imgs", roi_tensor_d_.get());
  image_backbone_trt_ptr_->setTensorAddress("image_feats", image_feats_d_.get());
}

void BEVFusionTRT::addCameraNetworkIO(
  std::vector<autoware::tensorrt_common::NetworkIO> & network_io)
{
  if (!config_.sensor_fusion_) {
    return;
  }

  network_io.emplace_back("points", nvinfer1::Dims{2, {-1, config_.num_point_feature_size_}});
  network_io.emplace_back(
    "image_feats",
    nvinfer1::Dims{
      4, {-1, config_.image_feature_channel_, config_.features_height_, config_.features_width_}});
  network_io.emplace_back(
    "img_aug_matrix",
    nvinfer1::Dims{
      3, {-1, BEVFusionConfig::kTransformMatrixDim, BEVFusionConfig::kTransformMatrixDim}});
  network_io.emplace_back(
    "lidar2image",
    nvinfer1::Dims{
      3, {-1, BEVFusionConfig::kTransformMatrixDim, BEVFusionConfig::kTransformMatrixDim}});
  // [新增] 添加 camera_mask
  network_io.emplace_back("camera_mask", nvinfer1::Dims{1, {-1}});
  network_io.emplace_back(
    "geom_feats", nvinfer1::Dims{2, {-1, BEVFusionConfig::kTransformMatrixDim}});
  network_io.emplace_back("kept", nvinfer1::Dims{1, {-1}});
  network_io.emplace_back("ranks", nvinfer1::Dims{1, {-1}});
  network_io.emplace_back("indices", nvinfer1::Dims{1, {-1}});
}

void BEVFusionTRT::addCameraProfileDims(
  std::vector<autoware::tensorrt_common::ProfileDims> & profile_dims)
{
  if (!config_.sensor_fusion_) {
    return;
  }

  profile_dims.emplace_back(
    "points", nvinfer1::Dims{2, {config_.voxels_num_[0], config_.num_point_feature_size_}},
    nvinfer1::Dims{2, {config_.voxels_num_[1], config_.num_point_feature_size_}},
    nvinfer1::Dims{2, {config_.cloud_capacity_, config_.num_point_feature_size_}});

  // 【新增】添加 camera_mask 的维度范围
  // 这里的 1 和 config_.num_cameras_ 分别代表最小和最大相机数量
  profile_dims.emplace_back(
    "camera_mask",
    nvinfer1::Dims{1, {1}},                       // Min: 至少 1 个相机
    nvinfer1::Dims{1, {config_.num_cameras_}},    // Opt: 配置的相机数 (例如 5)
    nvinfer1::Dims{1, {config_.num_cameras_}}     // Max: 配置的相机数 (例如 5)
  );

  profile_dims.emplace_back(
    "image_feats",
    nvinfer1::Dims{
      4, {1, config_.image_feature_channel_, config_.features_height_, config_.features_width_}},
    nvinfer1::Dims{
      4,
      {config_.num_cameras_, config_.image_feature_channel_, config_.features_height_,
       config_.features_width_}},
    nvinfer1::Dims{
      4,
      {config_.num_cameras_, config_.image_feature_channel_, config_.features_height_,
       config_.features_width_}});

  profile_dims.emplace_back(
    "img_aug_matrix",
    nvinfer1::Dims{
      3, {1, BEVFusionConfig::kTransformMatrixDim, BEVFusionConfig::kTransformMatrixDim}},
    nvinfer1::Dims{
      3,
      {config_.num_cameras_, BEVFusionConfig::kTransformMatrixDim,
       BEVFusionConfig::kTransformMatrixDim}},
    nvinfer1::Dims{
      3,
      {config_.num_cameras_, BEVFusionConfig::kTransformMatrixDim,
       BEVFusionConfig::kTransformMatrixDim}});

  profile_dims.emplace_back(
    "lidar2image",
    nvinfer1::Dims{
      3, {1, BEVFusionConfig::kTransformMatrixDim, BEVFusionConfig::kTransformMatrixDim}},
    nvinfer1::Dims{
      3,
      {config_.num_cameras_, BEVFusionConfig::kTransformMatrixDim,
       BEVFusionConfig::kTransformMatrixDim}},
    nvinfer1::Dims{
      3,
      {config_.num_cameras_, BEVFusionConfig::kTransformMatrixDim,
       BEVFusionConfig::kTransformMatrixDim}});

  const std::int64_t num_geom_feats = config_.num_cameras_ * config_.features_height_ *
                                      config_.features_width_ * config_.num_depth_features_;

  profile_dims.emplace_back(
    "geom_feats", nvinfer1::Dims{2, {0, BEVFusionConfig::kTransformMatrixDim}},
    nvinfer1::Dims{2, {num_geom_feats, BEVFusionConfig::kTransformMatrixDim}},
    nvinfer1::Dims{2, {num_geom_feats, BEVFusionConfig::kTransformMatrixDim}});

  profile_dims.emplace_back(
    "kept", nvinfer1::Dims{1, {0}}, nvinfer1::Dims{1, {num_geom_feats}},
    nvinfer1::Dims{1, {num_geom_feats}});

  profile_dims.emplace_back(
    "ranks", nvinfer1::Dims{1, {0}}, nvinfer1::Dims{1, {num_geom_feats}},
    nvinfer1::Dims{1, {num_geom_feats}});

  profile_dims.emplace_back(
    "indices", nvinfer1::Dims{1, {0}}, nvinfer1::Dims{1, {num_geom_feats}},
    nvinfer1::Dims{1, {num_geom_feats}});
}

void BEVFusionTRT::setSensorFusionTensorAddresses()
{
  if (!config_.sensor_fusion_) {
    return;
  }
  // 【新增】绑定 camera_mask 的显存地址
  network_trt_ptr_->setTensorAddress("camera_mask", camera_masks_d_.get());
  
  network_trt_ptr_->setTensorAddress("points", points_d_.get());
  network_trt_ptr_->setTensorAddress("image_feats", image_feats_d_.get());
  network_trt_ptr_->setTensorAddress("img_aug_matrix", img_aug_matrix_d_.get());
  network_trt_ptr_->setTensorAddress("lidar2image", lidar2image_d_.get());
  network_trt_ptr_->setTensorAddress("geom_feats", geom_feats_d_.get());
  network_trt_ptr_->setTensorAddress("kept", kept_d_.get());
  network_trt_ptr_->setTensorAddress("ranks", ranks_d_.get());
  network_trt_ptr_->setTensorAddress("indices", indices_d_.get());
}


bool BEVFusionTRT::detect(
  const std::shared_ptr<const cuda_blackboard::CudaPointCloud2> & pc_msg_ptr,
  const std::vector<sensor_msgs::msg::Image::ConstSharedPtr> & image_msgs,
  const std::vector<float> & camera_masks, const tf2_ros::Buffer & tf_buffer,
  std::vector<Box3D> & det_boxes3d, std::unordered_map<std::string, double> & proc_timing,
  bool & is_num_voxels_within_range)
{
  // [Inner 计时起点] 重置内部计时器
  stop_watch_ptr_->toc("processing/inner", true);

  // 1. 图像 I/O 与 预处理 (Resize)
  if (config_.sensor_fusion_) {
    // 这里的耗时主要是 Host-to-Device 内存拷贝
    processImages(image_msgs, camera_masks);
    
    // [诊断强制同步] 等待图片拷贝和 Resize 完成
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream_image_));
  }
  // 记录：图像 I/O 时间
  double t_img_io = stop_watch_ptr_->toc("processing/inner", true);
  proc_timing.emplace("debug/processing_time/debug_img_io_ms", t_img_io);

  // 2. 图像 Backbone 推理
  if (config_.sensor_fusion_) {
    image_backbone_trt_ptr_->setInputShape(
      "imgs", nvinfer1::Dims{
                4,
                {config_.num_cameras_, BEVFusionConfig::kNumRGBChannels, config_.roi_height_,
                 config_.roi_width_}});
    if (!image_backbone_trt_ptr_->enqueueV3(stream_image_)) return false;
    
    // 记录事件供后续流同步使用
    CHECK_CUDA_ERROR(cudaEventRecord(image_backbone_done_event_, stream_image_));

    // [诊断强制同步] 等待 Backbone 跑完，测量纯推理时间
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream_image_));
  }
  // 记录：图像 Backbone 时间
  double t_img_infer = stop_watch_ptr_->toc("processing/inner", true);
  proc_timing.emplace("debug/processing_time/debug_img_backbone_ms", t_img_infer);

  // 3. 雷达预处理 (LiDAR Preprocess)
  if (!preProcess(pc_msg_ptr, tf_buffer, is_num_voxels_within_range)) {
    RCLCPP_ERROR(rclcpp::get_logger("bevfusion"), "Pre-process failed.");
    return false;
  }
  
  // [诊断强制同步] 确保雷达 Voxel 生成完毕 (如果你之前去掉了内部同步，这里需要加回来测量时间)
  CHECK_CUDA_ERROR(cudaStreamSynchronize(stream_)); 
  
  // 记录：雷达预处理时间
  double t_lidar_pre = stop_watch_ptr_->toc("processing/inner", true);
  proc_timing.emplace("debug/processing_time/debug_lidar_pre_ms", t_lidar_pre);

  // 为了兼容原来的话题，这里填一个总的 Preprocess
  proc_timing.emplace("debug/processing_time/preprocess_ms", t_img_io + t_lidar_pre);


  // 4. 主网络推理 (Main Body)
  if (config_.sensor_fusion_) {
    // 这里的 Wait 其实已经没用了，因为上面 sync 过了，但保留逻辑没问题
    CHECK_CUDA_ERROR(cudaStreamWaitEvent(stream_, image_backbone_done_event_, 0));
  }

  if (!inference()) {
    RCLCPP_ERROR(rclcpp::get_logger("bevfusion"), "Inference failed.");
    return false;
  }
  
  // inference() 内部或者这里必须有同步，才能测量纯推理时间
  CHECK_CUDA_ERROR(cudaStreamSynchronize(stream_));

  // 记录：主网络时间
  double t_main = stop_watch_ptr_->toc("processing/inner", true);
  proc_timing.emplace("debug/processing_time/inference_ms", t_main);

  // 5. 后处理 (Post-process)
  if (!postProcess(det_boxes3d)) return false;
  
  proc_timing.emplace(
    "debug/processing_time/postprocess_ms", stop_watch_ptr_->toc("processing/inner", true));

  return true;
}
// bool BEVFusionTRT::detect(
//   const std::shared_ptr<const cuda_blackboard::CudaPointCloud2> & pc_msg_ptr,
//   const std::vector<sensor_msgs::msg::Image::ConstSharedPtr> & image_msgs,
//   const std::vector<float> & camera_masks, const tf2_ros::Buffer & tf_buffer,
//   std::vector<Box3D> & det_boxes3d, std::unordered_map<std::string, double> & proc_timing,
//   bool & is_num_voxels_within_range)
// {
//   // [Inner 计时起点] 重置内部计时器
//   stop_watch_ptr_->toc("processing/inner", true);

//   // 1. 启动图像流水线 (在 stream_image_ 上异步运行)
//   // [异步启动] “异步调用”。CPU 只是把任务推给 GPU 的 stream_image_ 队列，耗时只有几微秒，CPU 立刻执行下一行代码。，GPU 在后台开始跑 Resize 和 Backbone
//   if (config_.sensor_fusion_) {
//     // 1.1 图像预处理 (H2D + Resize) - 异步
//     processImages(image_msgs, camera_masks);
//     // 1.2 Image Backbone 推理 - 异步
//     image_backbone_trt_ptr_->setInputShape(
//       "imgs", nvinfer1::Dims{
//                 4,
//                 {config_.num_cameras_, BEVFusionConfig::kNumRGBChannels, config_.roi_height_,
//                  config_.roi_width_}});
//     // 提交 Backbone 任务到 stream_image_
//     if (!image_backbone_trt_ptr_->enqueueV3(stream_image_)) {
//       return false;
//     }
//     // 1.3 记录事件：表示图像特征准备完毕
//     CHECK_CUDA_ERROR(cudaEventRecord(image_backbone_done_event_, stream_image_));
//   }

//   // 2. LiDAR 预处理 (Pre-process)(在主 stream_ 上运行)
//   // [同步点 1] preProcess (移除了 processImages)调用时去掉 image_msgs 和 camera_masks
//   // preProcess 最后会调用 cudaStreamSynchronize(stream_) 等待 Voxel 数量 因此，CPU 会在这里阻塞，直到 LiDAR 的 Voxel 生成完毕。
//   // [关键] 当 CPU 在 preProcess 里等待 stream_ 时，GPU 正在 stream_image_ 上疯狂跑 Image Backbone！
//   if (!preProcess(pc_msg_ptr, tf_buffer, is_num_voxels_within_range)) {
//     RCLCPP_ERROR(rclcpp::get_logger("bevfusion"), "Pre-process failed. Skipping detection.");
//     return false;
//   }
//   // [Pre-process 计时终点] a. 计算 (当前时间 - 起点 A) -> 存入 preprocess_ms
//   // b. 【关键】将 "processing/inner" 的计时起点重置为 当前时间 (节点 B)
//   // 包含：启动图像流的开销 + LiDAR Voxel 生成的时间 + CPU 等待 Voxel 结果的时间。
//   proc_timing.emplace(
//     "debug/processing_time/preprocess_ms", stop_watch_ptr_->toc("processing/inner", true));

//   // 3. 同步与融合 [同步点 2] 等待图像流完成
//   if (config_.sensor_fusion_) {
//     // 让主 stream_ 等待图像 stream_image_ 完成
//     // 这在 GPU 内部建立依赖，CPU 不会阻塞
//     CHECK_CUDA_ERROR(cudaStreamWaitEvent(stream_, image_backbone_done_event_, 0));
//   }

//   // 4. 主网络推理 
//   if (!inference()) {
//     RCLCPP_ERROR(rclcpp::get_logger("bevfusion"), "Inference failed. Skipping detection.");
//     return false;
//   }
//   // [Inference 计时终点] Main Body 推理时间 + (如果图像还没跑完)等待图像的时间
//   // 计算 (当前时间 - 节点 B) -> 存入 inference_ms  同时再次重置起点为 节点 C，供 postprocess 使用
//   proc_timing.emplace(
//     "debug/processing_time/inference_ms", stop_watch_ptr_->toc("processing/inner", true));

//   // 5. 后处理
//   if (!postProcess(det_boxes3d)) {
//     RCLCPP_ERROR(rclcpp::get_logger("bevfusion"), "Post-process failed. Skipping detection");
//     return false;
//   }
//   proc_timing.emplace(
//     "debug/processing_time/postprocess_ms", stop_watch_ptr_->toc("processing/inner", true));

//   return true;
// }
// bool BEVFusionTRT::detect(
//   const std::shared_ptr<const cuda_blackboard::CudaPointCloud2> & pc_msg_ptr,
//   const std::vector<sensor_msgs::msg::Image::ConstSharedPtr> & image_msgs,
//   const std::vector<float> & camera_masks, const tf2_ros::Buffer & tf_buffer,
//   std::vector<Box3D> & det_boxes3d, std::unordered_map<std::string, double> & proc_timing,
//   bool & is_num_voxels_within_range)
// {
//   // [Inner 计时起点]
//   stop_watch_ptr_->toc("processing/inner", true);

//   // 1. 图像 I/O 与 预处理 (仅传输 + Resize)
//   // 这里的操作主要是内存拷贝和轻量级 Resize，不会占满 GPU
//   if (config_.sensor_fusion_) {
//     processImages(image_msgs, camera_masks);
//     // 注意：这里暂时【不】提交 Backbone 任务！让 GPU 留给 LiDAR 用。
//   }

//   // 2. 雷达预处理 (LiDAR Preprocess) - 优先执行
//   // 此时 GPU 几乎空闲，LiDAR 任务将以物理极限速度 (2ms) 完成
//   if (!preProcess(pc_msg_ptr, tf_buffer, is_num_voxels_within_range)) {
//     RCLCPP_ERROR(rclcpp::get_logger("bevfusion"), "Pre-process failed. Skipping detection.");
//     return false;
//   }
  
//   // [Pre-process 计时]: 此时应该非常接近 LiDAR 的物理耗时 (2-3ms)
//   // 因为包含了 Image I/O (1ms) 和 LiDAR (2ms)，这里应该是 3-4ms 左右
//   proc_timing.emplace(
//     "debug/processing_time/preprocess_ms", stop_watch_ptr_->toc("processing/inner", true));


//   // 3. 图像 Backbone 推理 (延迟提交)
//   // 现在 CPU 已经拿到了 Voxel 数量，LiDAR 任务完成了。
//   // 我们再释放“怪兽”（Image Backbone），让它全速跑，不用担心阻塞谁。
//   if (config_.sensor_fusion_) {
//     image_backbone_trt_ptr_->setInputShape(
//       "imgs", nvinfer1::Dims{
//                 4,
//                 {config_.num_cameras_, BEVFusionConfig::kNumRGBChannels, config_.roi_height_,
//                  config_.roi_width_}});
    
//     // 提交任务到 GPU
//     if (!image_backbone_trt_ptr_->enqueueV3(stream_image_)) {
//       return false;
//     }
//     // 记录事件
//     CHECK_CUDA_ERROR(cudaEventRecord(image_backbone_done_event_, stream_image_));
//   }

//   // =================================================================
//   // 4. 同步与融合
//   // =================================================================
//   if (config_.sensor_fusion_) {
//     // 主流等待图像流完成
//     CHECK_CUDA_ERROR(cudaStreamWaitEvent(stream_, image_backbone_done_event_, 0));
//   }

//   // =================================================================
//   // 5. 主网络推理 (Main Body)
//   // =================================================================
//   if (!inference()) {
//     RCLCPP_ERROR(rclcpp::get_logger("bevfusion"), "Inference failed. Skipping detection.");
//     return false;
//   }
  
//   // [Inference 计时]: 这里将包含 Backbone (7ms) + MainBody (30ms) = ~37ms
//   proc_timing.emplace(
//     "debug/processing_time/inference_ms", stop_watch_ptr_->toc("processing/inner", true));

//   // 6. 后处理
//   if (!postProcess(det_boxes3d)) {
//     RCLCPP_ERROR(rclcpp::get_logger("bevfusion"), "Post-process failed. Skipping detection");
//     return false;
//   }
//   proc_timing.emplace(
//     "debug/processing_time/postprocess_ms", stop_watch_ptr_->toc("processing/inner", true));

//   return true;
// }
void BEVFusionTRT::setIntrinsicsExtrinsics(
  std::vector<sensor_msgs::msg::CameraInfo> & camera_info_vector,
  std::vector<Matrix4fRowM> & lidar2camera_vector)
{
  roi_start_y_vector_.clear();
  img_aug_matrices_.clear();

  for (std::int64_t i = 0; i < config_.num_cameras_; i++) {
    float fx = camera_info_vector[i].p[0];
    float fy = camera_info_vector[i].p[5];
    float cx = camera_info_vector[i].p[2];
    float cy = camera_info_vector[i].p[6];

    Matrix4fRowM camera2lidar_matrix = lidar2camera_vector[i].inverse();
    float r31 = camera2lidar_matrix(2, 0);
    float r32 = camera2lidar_matrix(2, 1);
    float r33 = camera2lidar_matrix(2, 2);

    float yl = cy + cx * (fy / fx) * (r31 / r32) - fy * (r33 / r32);
    float yr =
      cy + (cx - config_.raw_image_width_ + 1) * (fy / fx) * (r31 / r32) - fy * (r33 / r32);
    float yh = std::max(0.0f, std::min(yr, yl));
    float yh_resized = yh * config_.img_aug_scale_y_;
    int crop_h = static_cast<int>(
      std::min(yh_resized, static_cast<float>(config_.resized_height_ - config_.roi_height_)));

    Matrix4fRowM img_aug_matrix = Matrix4fRowM::Identity();
    img_aug_matrix(0, 0) = config_.img_aug_scale_x_;
    img_aug_matrix(1, 1) = config_.img_aug_scale_y_;
    img_aug_matrix(1, 3) = -static_cast<float>(crop_h);

    img_aug_matrices_.push_back(img_aug_matrix);
    roi_start_y_vector_.push_back(crop_h);
  }

  auto [lidar2images_flattened, geom_feats, kept, ranks, indices] =
    precomputeFeatures(lidar2camera_vector, img_aug_matrices_, camera_info_vector, config_);

  assert(
    static_cast<std::int64_t>(lidar2images_flattened.size()) ==
    config_.num_cameras_ * BEVFusionConfig::kTransformMatrixDim *
      BEVFusionConfig::kTransformMatrixDim);

  assert(
    static_cast<std::int64_t>(geom_feats.size()) <=
    config_.num_cameras_ * BEVFusionConfig::kTransformMatrixDim * config_.features_height_ *
      config_.features_width_ * config_.num_depth_features_);
  assert(
    static_cast<std::int64_t>(kept.size()) == config_.num_cameras_ * config_.features_height_ *
                                                config_.features_width_ *
                                                config_.num_depth_features_);
  assert(
    static_cast<std::int64_t>(ranks.size()) <= config_.num_cameras_ * config_.features_height_ *
                                                 config_.features_width_ *
                                                 config_.num_depth_features_);
  assert(
    static_cast<std::int64_t>(indices.size()) <= config_.num_cameras_ * config_.features_height_ *
                                                   config_.features_width_ *
                                                   config_.num_depth_features_);

  num_geom_feats_ = static_cast<std::int64_t>(geom_feats.size());
  num_kept_ = static_cast<std::int64_t>(kept.size());
  num_ranks_ = static_cast<std::int64_t>(ranks.size());
  num_indices_ = static_cast<std::int64_t>(indices.size());

  assert(num_geom_feats_ == BEVFusionConfig::kTransformMatrixDim * num_ranks_);
  assert(num_ranks_ == num_indices_);

  cudaMemcpy(
    lidar2image_d_.get(), lidar2images_flattened.data(),
    config_.num_cameras_ * BEVFusionConfig::kTransformMatrixDim *
      BEVFusionConfig::kTransformMatrixDim * sizeof(float),
    cudaMemcpyHostToDevice);
  cudaMemcpy(
    geom_feats_d_.get(), geom_feats.data(), num_geom_feats_ * sizeof(std::int32_t),
    cudaMemcpyHostToDevice);
  cudaMemcpy(kept_d_.get(), kept.data(), num_kept_ * sizeof(std::uint8_t), cudaMemcpyHostToDevice);
  cudaMemcpy(
    ranks_d_.get(), ranks.data(), num_ranks_ * sizeof(std::int64_t), cudaMemcpyHostToDevice);
  cudaMemcpy(
    indices_d_.get(), indices.data(), num_indices_ * sizeof(std::int64_t), cudaMemcpyHostToDevice);

  // Copy img_aug_matrix data for fusion model (fusion model always uses separate image backbone)
  // Each Matrix4fRowM is contiguous, copy each matrix directly to its position in device memory
  if (config_.sensor_fusion_) {
    const std::size_t matrix_size =
      BEVFusionConfig::kTransformMatrixDim * BEVFusionConfig::kTransformMatrixDim;

    for (std::int64_t i = 0; i < config_.num_cameras_; i++) {
      cudaMemcpy(
        img_aug_matrix_d_.get() + i * matrix_size, img_aug_matrices_[i].data(),
        matrix_size * sizeof(float), cudaMemcpyHostToDevice);
    }
  }
}

bool BEVFusionTRT::validatePointCloud(
  const std::shared_ptr<const cuda_blackboard::CudaPointCloud2> & pc_msg_ptr)
{
  // if (!autoware::point_types::is_data_layout_compatible_with_point_xyzirc(pc_msg_ptr->fields)) {
  //   RCLCPP_ERROR(rclcpp::get_logger("bevfusion"), "Invalid point type. Skipping detection.");
  //   return false;
  // }

  if (pc_msg_ptr->height * pc_msg_ptr->width == 0) {
    RCLCPP_ERROR(rclcpp::get_logger("bevfusion"), "Empty pointcloud. Skipping detection.");
    return false;
  }

  return true;
}

void BEVFusionTRT::clearDeviceMemory()
{
  using autoware::cuda_utils::clear_async;

  // TODO(knzo25): these should be able to be removed as they are filled by TensorRT
  clear_async(label_pred_output_d_.get(), config_.num_proposals_, stream_);
  clear_async(bbox_pred_output_d_.get(), bbox_pred_size_, stream_);
  clear_async(score_output_d_.get(), config_.num_proposals_, stream_);

  clear_async(voxel_features_d_.get(), voxel_features_size_, stream_);
  clear_async(voxel_coords_d_.get(), voxel_coords_size_, stream_);
  clear_async(num_points_per_voxel_d_.get(), config_.max_num_voxels_, stream_);
  clear_async(points_d_.get(), config_.cloud_capacity_ * config_.num_point_feature_size_, stream_);
  CHECK_CUDA_ERROR(cudaStreamSynchronize(stream_));
}

// void BEVFusionTRT::processImages(
//   const std::vector<sensor_msgs::msg::Image::ConstSharedPtr> & image_msgs,
//   const std::vector<float> & camera_masks)
// {
//   if (!config_.sensor_fusion_) {
//     return;
//   }

//   // TODO(knzo25): move this to each image callback
//   const int start_x =
//     std::max(0, static_cast<int>(config_.resized_width_) - static_cast<int>(config_.roi_width_)) /
//     2;

//   for (std::int64_t camera_id = 0; camera_id < config_.num_cameras_; camera_id++) {
//     const int start_y = roi_start_y_vector_[camera_id];
//     cudaMemcpyAsync(
//       image_buffers_d_[camera_id].get(), image_msgs[camera_id]->data.data(),
//       config_.raw_image_height_ * config_.raw_image_width_ * BEVFusionConfig::kNumRGBChannels,
//       cudaMemcpyHostToDevice, stream_);

//     pre_ptr_->resizeAndExtractRoi_launch(
//       image_buffers_d_[camera_id].get(),
//       &roi_tensor_d_
//         [camera_id * config_.roi_height_ * config_.roi_width_ * BEVFusionConfig::kNumRGBChannels],
//       config_.raw_image_height_, config_.raw_image_width_, config_.resized_height_,
//       config_.resized_width_, config_.roi_height_, config_.roi_width_, start_y, start_x,
//       camera_streams_[camera_id]);
//   }

//   for (std::int64_t i = 0; i < config_.num_cameras_; i++) {
//     cudaStreamSynchronize(camera_streams_[i]);
//   }

//   cudaMemcpyAsync(
//     camera_masks_d_.get(), camera_masks.data(), config_.num_cameras_ * sizeof(float),
//     cudaMemcpyHostToDevice, stream_);
// }
void BEVFusionTRT::processImages(
  const std::vector<sensor_msgs::msg::Image::ConstSharedPtr> & image_msgs,
  const std::vector<float> & camera_masks)
{
  if (!config_.sensor_fusion_) {
    return;
  }

  const int start_x =
    std::max(0, static_cast<int>(config_.resized_width_) - static_cast<int>(config_.roi_width_)) /
    2;

  for (std::int64_t camera_id = 0; camera_id < config_.num_cameras_; camera_id++) {
    const int start_y = roi_start_y_vector_[camera_id];
    
    // [修改 1] 使用 stream_image_ 进行拷贝
    cudaMemcpyAsync(
      image_buffers_d_[camera_id].get(), image_msgs[camera_id]->data.data(),
      config_.raw_image_height_ * config_.raw_image_width_ * BEVFusionConfig::kNumRGBChannels,
      cudaMemcpyHostToDevice, stream_image_); // <--- 改为 stream_image_

    // [修改 2] 使用 stream_image_ 进行 Kernel 计算
    // 这里不再使用 camera_streams_[i]，而是复用 stream_image_
    pre_ptr_->resizeAndExtractRoi_launch(
      image_buffers_d_[camera_id].get(),
      &roi_tensor_d_
        [camera_id * config_.roi_height_ * config_.roi_width_ * BEVFusionConfig::kNumRGBChannels],
      config_.raw_image_height_, config_.raw_image_width_, config_.resized_height_,
      config_.resized_width_, config_.roi_height_, config_.roi_width_, start_y, start_x,
      stream_image_); // <--- 改为 stream_image_
  }

  // [修改 3] 删除原本的 cudaStreamSynchronize 循环！不要在这里阻塞 CPU！

  // [修改 4] 使用 stream_image_ 拷贝 Mask
  cudaMemcpyAsync(
    camera_masks_d_.get(), camera_masks.data(), config_.num_cameras_ * sizeof(float),
    cudaMemcpyHostToDevice, stream_image_); // <--- 改为 stream_image_
}

std::int64_t BEVFusionTRT::processPointCloudVoxelization(
  std::size_t num_points, bool & is_num_voxels_within_range)
{
  auto num_voxels = static_cast<std::int64_t>(pre_ptr_->generateVoxels(
    points_d_.get(), num_points, voxel_features_d_.get(), voxel_coords_d_.get(),
    num_points_per_voxel_d_.get()));
  // pre_ptr_->generateVoxels(
  //   points_d_.get(), num_points, voxel_features_d_.get(), voxel_coords_d_.get(),
  //   num_points_per_voxel_d_.get());
    // [DEBUG] 打印出来！看看是不是 0
  // RCLCPP_INFO(rclcpp::get_logger("bevfusion"), "DEBUG: Real Voxels Generated: %lu", num_voxels);
  // [关键修改] 删除同步让 CPU 继续执行！
  //CHECK_CUDA_ERROR(cudaStreamSynchronize(stream_));

  if (num_voxels < config_.min_num_voxels_) {
    // RCLCPP_ERROR_STREAM(
    //   rclcpp::get_logger("bevfusion"), "Too few voxels ("
    //                                      << num_voxels << ") for the actual optimization profile ("
    //                                      << config_.min_num_voxels_ << ")");
    return -1;
  }

  // Check the actual number of pillars after inference to avoid unnecessary synchronization.
  if (num_voxels >= config_.max_num_voxels_) {
    // rclcpp::Clock clock{RCL_ROS_TIME};
    // RCLCPP_WARN_THROTTLE(
    //   rclcpp::get_logger("bevfusion"), clock, 1000,
    //   "The actual number of voxels (%lu) exceeds its maximum value (%zu). "
    //   "Please considering increasing it since it may limit the detection performance. Clipping for "
    //   "now.",
    //   num_voxels, config_.max_num_voxels_);
    is_num_voxels_within_range = false;
    num_voxels = config_.max_num_voxels_;
  }
  return num_voxels;
}

void BEVFusionTRT::configureTensorRTInputs(std::int64_t num_voxels, std::size_t num_points)
{
  network_trt_ptr_->setInputShape(
    "voxels", nvinfer1::Dims{
                3, {num_voxels, config_.max_points_per_voxel_, config_.num_point_feature_size_}});
  network_trt_ptr_->setInputShape("num_points_per_voxel", nvinfer1::Dims{1, {num_voxels}});
  network_trt_ptr_->setInputShape(
    "coors", nvinfer1::Dims{2, {num_voxels, BEVFusionConfig::kNum3DCoords}});

  if (!config_.sensor_fusion_) {
    return;
  }

  network_trt_ptr_->setInputShape(
    "points",
    nvinfer1::Dims{2, {static_cast<std::int64_t>(num_points), config_.num_point_feature_size_}});
  // 【新增】 设置 camera_mask 的运行时形状
  network_trt_ptr_->setInputShape(
    "camera_mask", 
    nvinfer1::Dims{1, {config_.num_cameras_}}); 

  // Separate image backbone: set image_feats and img_aug_matrix inputs
  network_trt_ptr_->setInputShape(
    "image_feats", nvinfer1::Dims{
                     4,
                     {config_.num_cameras_, config_.image_feature_channel_,
                      config_.features_height_, config_.features_width_}});
  network_trt_ptr_->setInputShape(
    "img_aug_matrix", nvinfer1::Dims{
                        3,
                        {config_.num_cameras_, BEVFusionConfig::kTransformMatrixDim,
                         BEVFusionConfig::kTransformMatrixDim}});
  network_trt_ptr_->setInputShape(
    "lidar2image", nvinfer1::Dims{
                     3,
                     {config_.num_cameras_, BEVFusionConfig::kTransformMatrixDim,
                      BEVFusionConfig::kTransformMatrixDim}});

  network_trt_ptr_->setInputShape(
    "geom_feats", nvinfer1::Dims{2, {num_ranks_, BEVFusionConfig::kTransformMatrixDim}});
  network_trt_ptr_->setInputShape("kept", nvinfer1::Dims{1, {num_kept_}});
  network_trt_ptr_->setInputShape("ranks", nvinfer1::Dims{1, {num_ranks_}});
  network_trt_ptr_->setInputShape("indices", nvinfer1::Dims{1, {num_indices_}});
}

// [修改后] 删除了参数列表中的 image_msgs 和 camera_masks
bool BEVFusionTRT::preProcess(
  const std::shared_ptr<const cuda_blackboard::CudaPointCloud2> & pc_msg_ptr,
  const tf2_ros::Buffer & tf_buffer,
  bool & is_num_voxels_within_range)
{
  is_num_voxels_within_range = true;

  if (!validatePointCloud(pc_msg_ptr)) {
    return false;
  }

  if (!vg_ptr_->enqueuePointCloud(pc_msg_ptr, tf_buffer)) {
    return false;
  }

  clearDeviceMemory();

  // [注意] processImages 调用已被移除，已经在 detect 中执行

  const auto num_points = vg_ptr_->generateSweepPoints(points_d_);
  if (num_points == 0) {
    RCLCPP_ERROR(
      rclcpp::get_logger("bevfusion"),
      "Empty sweep points (check the capacity of the buffer). Skipping detection.");
    return false;
  }
  // generateSweepPoints 只是排入队列，后面 Voxelization 会依赖它，都是同一个 stream_，GPU 会自动保证顺序。
  // CHECK_CUDA_ERROR(cudaStreamSynchronize(stream_));

  const std::int64_t num_voxels =
    processPointCloudVoxelization(num_points, is_num_voxels_within_range);
  if (num_voxels < 0) {
    return false;
  }

  configureTensorRTInputs(num_voxels, num_points);

  // Debug: Save ROI images after preprocessing
  if (config_.sensor_fusion_) {
    std::vector<uint8_t> roi_host_data(
      config_.roi_height_ * config_.roi_width_ * BEVFusionConfig::kNumRGBChannels);
    for (std::int64_t camera_id = 0; camera_id < config_.num_cameras_; camera_id++) {
      cudaMemcpy(
        roi_host_data.data(),
        &roi_tensor_d_
          [camera_id * config_.roi_height_ * config_.roi_width_ * BEVFusionConfig::kNumRGBChannels],
        config_.roi_height_ * config_.roi_width_ * BEVFusionConfig::kNumRGBChannels,
        cudaMemcpyDeviceToHost);
    }
  }

  return true;
} 
// bool BEVFusionTRT::preProcess(
//   const std::shared_ptr<const cuda_blackboard::CudaPointCloud2> & pc_msg_ptr,
//   const std::vector<sensor_msgs::msg::Image::ConstSharedPtr> & image_msgs,
//   const std::vector<float> & camera_masks, const tf2_ros::Buffer & tf_buffer,
//   bool & is_num_voxels_within_range)
// {
//   is_num_voxels_within_range = true;

//   if (!validatePointCloud(pc_msg_ptr)) {
//     return false;
//   }

//   if (!vg_ptr_->enqueuePointCloud(pc_msg_ptr, tf_buffer)) {
//     return false;
//   }

//   clearDeviceMemory();
//   // processImages(image_msgs, camera_masks);

//   const auto num_points = vg_ptr_->generateSweepPoints(points_d_);
//   if (num_points == 0) {
//     RCLCPP_ERROR(
//       rclcpp::get_logger("bevfusion"),
//       "Empty sweep points (check the capacity of the buffer). Skipping detection.");
//     return false;
//   }

//   CHECK_CUDA_ERROR(cudaStreamSynchronize(stream_));

//   const std::int64_t num_voxels =
//     processPointCloudVoxelization(num_points, is_num_voxels_within_range);
//   if (num_voxels < 0) {
//     return false;
//   }

//   configureTensorRTInputs(num_voxels, num_points);

//   // Debug: Save ROI images after preprocessing
//   if (config_.sensor_fusion_) {
//     std::vector<uint8_t> roi_host_data(
//       config_.roi_height_ * config_.roi_width_ * BEVFusionConfig::kNumRGBChannels);
//     for (std::int64_t camera_id = 0; camera_id < config_.num_cameras_; camera_id++) {
//       cudaMemcpy(
//         roi_host_data.data(),
//         &roi_tensor_d_
//           [camera_id * config_.roi_height_ * config_.roi_width_ * BEVFusionConfig::kNumRGBChannels],
//         config_.roi_height_ * config_.roi_width_ * BEVFusionConfig::kNumRGBChannels,
//         cudaMemcpyDeviceToHost);
//     }
//   }

//   return true;
// }

bool BEVFusionTRT::inference()
{
  // Fusion model: run image backbone first, then main network
  // if (config_.sensor_fusion_) {
  //   image_backbone_trt_ptr_->setInputShape(
  //     "imgs", nvinfer1::Dims{
  //               4,
  //               {config_.num_cameras_, BEVFusionConfig::kNumRGBChannels, config_.roi_height_,
  //                config_.roi_width_}});

  //   auto image_status = image_backbone_trt_ptr_->enqueueV3(stream_);
  //   CHECK_CUDA_ERROR(cudaStreamSynchronize(stream_));

  //   if (!image_status) {
  //     return false;
  //   }
  // }

  // Run main network
  auto status = network_trt_ptr_->enqueueV3(stream_);
  CHECK_CUDA_ERROR(cudaStreamSynchronize(stream_));

  if (!status) {
    return false;
  }

  return true;
}

bool BEVFusionTRT::postProcess(std::vector<Box3D> & det_boxes3d)
{
  CHECK_CUDA_ERROR(cudaStreamSynchronize(stream_));

  CHECK_CUDA_ERROR(post_ptr_->generateDetectedBoxes3D_launch(
    label_pred_output_d_.get(), bbox_pred_output_d_.get(), score_output_d_.get(), det_boxes3d,
    stream_));
  CHECK_CUDA_ERROR(cudaStreamSynchronize(stream_));
  return true;
}

}  //  namespace autoware::bevfusion
