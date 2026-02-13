import argparse
import sys
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import PointCloud2, PointField, Image
import math

# ================= 配置区域 =================
# 变换矩阵 (相对于 Middle/Top 雷达)
TRANSFORM_REAR = np.array([
    [-7.41500745e-01, 6.70779721e-01, -1.52038093e-02, -2.57341647e+00],
    [ 6.69872917e-01, 7.41402795e-01,  3.99039267e-02,  7.81595899e-01],
    [ 3.80388918e-02, 1.94041749e-02, -9.99087824e-01, -5.05278161e-04],
    [ 0.00000000e+00, 0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
])

TRANSFORM_FRONT = np.array([
    [ 0.67051924, -0.73920872,  0.06304384,  0.17979267],
    [-0.73935148, -0.67283266, -0.02560743, -0.764293  ],
    [ 0.06134718, -0.02944127, -0.99768215, -0.05193143],
    [ 0         ,  0         ,  0         ,  1         ]
])

TRANSFORM_MIDDLE = np.eye(4)

TOPICS_IMAGE = {
    '/miivii_gmsl/image0/undistorted', '/miivii_gmsl/image4/undistorted', '/miivii_gmsl/image5/undistorted',
    '/miivii_gmsl/image6/undistorted', '/miivii_gmsl/image7/undistorted'
}
TOPIC_LIDAR_FRONT = '/front/rslidar_points_unique'
TOPIC_LIDAR_BACK = '/back/rslidar_points_unique'
TOPIC_LIDAR_MIDDLE = '/middle_helios/rslidar_points_unique'
TOPIC_OUTPUT_MERGED = '/merged/rslidar_points_unique'

# ===========================================

def get_reader(path):
    storage_options = rosbag2_py.StorageOptions(uri=path, storage_id='mcap')
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format='cdr', output_serialization_format='cdr')
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)
    return reader

def get_writer(path):
    storage_options = rosbag2_py.StorageOptions(uri=path, storage_id='mcap')
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format='cdr', output_serialization_format='cdr')
    writer = rosbag2_py.SequentialWriter()
    writer.open(storage_options, converter_options)
    return writer

def read_points_from_msg(msg):
    # 1. 构造自定义的数据类型 (dtype)
    # 这告诉 numpy：每个点占用 point_step 字节
    # 其中 x 在 offset_x 处，y 在 offset_y 处...
    dtype_list = []
    
    # 解析字段偏移量
    offset_x = offset_y = offset_z = offset_i = None
    for f in msg.fields:
        if f.name == 'x': offset_x = f.offset
        elif f.name == 'y': offset_y = f.offset
        elif f.name == 'z': offset_z = f.offset
        elif f.name == 'intensity': offset_i = f.offset

    # 构造 numpy 的结构化类型字典
    # 'names': 字段名列表
    # 'formats': 类型列表 ('f4' 代表 float32)
    # 'offsets': 偏移量列表
    # 'itemsize': 单个点占用的总字节数 (point_step)
    
    names = []
    formats = []
    offsets = []
    
    if offset_x is not None:
        names.append('x')
        formats.append('f4')
        offsets.append(offset_x)
    
    if offset_y is not None:
        names.append('y')
        formats.append('f4')
        offsets.append(offset_y)
        
    if offset_z is not None:
        names.append('z')
        formats.append('f4')
        offsets.append(offset_z)
        
    if offset_i is not None:
        names.append('i')
        formats.append('f4')
        offsets.append(offset_i)

    # 构造 dtype
    new_dtype = np.dtype({
        'names': names,
        'formats': formats,
        'offsets': offsets,
        'itemsize': msg.point_step
    })

    # 2. 直接从 buffer 读取
    # np.frombuffer 会按照 new_dtype 定义的结构，自动跳过 padding
    cloud_arr = np.frombuffer(msg.data, dtype=new_dtype)

    # 3. 转换为标准 Nx4 数组
    # 初始化全 0 矩阵 (N, 4) -> x, y, z, intensity
    points = np.zeros((cloud_arr.shape[0], 4), dtype=np.float32)
    
    # 填充数据
    if 'x' in names: points[:, 0] = cloud_arr['x']
    if 'y' in names: points[:, 1] = cloud_arr['y']
    if 'z' in names: points[:, 2] = cloud_arr['z']
    if 'i' in names: points[:, 3] = cloud_arr['i']

    return points

def apply_transform(points, transform):
    if len(points) == 0: return points
    xyz = points[:, :3]
    intensity = points[:, 3:]
    ones = np.ones((xyz.shape[0], 1))
    xyz_hom = np.hstack([xyz, ones])
    xyz_trans = np.dot(xyz_hom, transform.T)
    return np.hstack([xyz_trans[:, :3], intensity])

def create_cloud_msg(points, header):
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = points.shape[0]
    msg.fields = [
        PointField(name='x', offset=0, datatype=7, count=1),
        PointField(name='y', offset=4, datatype=7, count=1),
        PointField(name='z', offset=8, datatype=7, count=1),
        PointField(name='intensity', offset=12, datatype=7, count=1)
    ]
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = 16 * points.shape[0]
    msg.is_dense = True
    msg.data = points.astype(np.float32).tobytes()
    return msg

def main(input_bag, output_bag):
    reader = get_reader(input_bag)
    writer = get_writer(output_bag)

    # 1. 注册话题
    topics = reader.get_all_topics_and_types()
    for t in topics:
        if t.name in TOPICS_IMAGE:
            writer.create_topic(t)
    
    # 创建合并后的雷达话题
    merged_topic_info = rosbag2_py.TopicMetadata(
        name=TOPIC_OUTPUT_MERGED, type='sensor_msgs/msg/PointCloud2', serialization_format='cdr')
    writer.create_topic(merged_topic_info)

    # 2. 缓冲池
    buf_front = []
    buf_back = []
    buf_middle = []
    
    print("开始处理 bag (这可能需要几分钟)...")
    count = 0

    while reader.has_next():
        (topic, data, t_record) = reader.read_next()
        
        # --- 图像直接透传 ---
        if topic in TOPICS_IMAGE:
            writer.write(topic, data, t_record)
        
        # --- 雷达先存入缓冲池 ---
        elif topic == TOPIC_LIDAR_FRONT:
            msg = deserialize_message(data, PointCloud2)
            buf_front.append(msg)
        elif topic == TOPIC_LIDAR_BACK:
            msg = deserialize_message(data, PointCloud2)
            buf_back.append(msg)
        elif topic == TOPIC_LIDAR_MIDDLE:
            msg_mid = deserialize_message(data, PointCloud2)
            # Middle 雷达作为主触发源
            t_mid = msg_mid.header.stamp.sec + msg_mid.header.stamp.nanosec * 1e-9
            
            # 寻找最近的 Front 和 Back (时间容差 0.1s)
            best_front = None
            best_back = None
            min_dt_front = 0.1
            min_dt_back = 0.1
            
            # 搜索 Front 缓存 (简单的线性搜索，因为缓存很小)
            # 清理过期的
            buf_front = [m for m in buf_front if (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9) > t_mid - 0.2]
            for m in buf_front:
                t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                dt = abs(t - t_mid)
                if dt < min_dt_front:
                    min_dt_front = dt
                    best_front = m
            
            # 搜索 Back 缓存
            buf_back = [m for m in buf_back if (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9) > t_mid - 0.2]
            for m in buf_back:
                t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                dt = abs(t - t_mid)
                if dt < min_dt_back:
                    min_dt_back = dt
                    best_back = m

            # 如果凑齐了 (或者只凑齐部分也可以合并，看需求，这里假设尽量凑齐)
            if best_front and best_back:
                # 1. 读取点
                pts_m = read_points_from_msg(msg_mid)
                pts_f = read_points_from_msg(best_front)
                pts_b = read_points_from_msg(best_back)
                
                # 2. 变换
                pts_m = apply_transform(pts_m, TRANSFORM_MIDDLE)
                pts_f = apply_transform(pts_f, TRANSFORM_FRONT)
                pts_b = apply_transform(pts_b, TRANSFORM_REAR)
                
                # 3. 合并
                merged_pts = np.vstack([pts_m, pts_f, pts_b])
                
                # 4. 生成新消息
                # 使用主雷达的时间戳，但保留原始录制时间 t_record 以保持播放顺序
                merged_msg = create_cloud_msg(merged_pts, msg_mid.header)
                # merged_msg.header.frame_id = "rslidar" # 如果需要改 frame_id
                
                writer.write(TOPIC_OUTPUT_MERGED, serialize_message(merged_msg), t_record)
                count += 1
                if count % 10 == 0:
                    print(f"已处理 {count} 帧合并点云...", end='\r')

    print(f"\n处理完成！共生成 {count} 帧合并点云。")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 point_meger.py <input_bag_path> <output_bag_path>")
    else:
        main(sys.argv[1], sys.argv[2])