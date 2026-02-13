#include <memory>
#include <iostream>
#include <map>
#include <ostream>
#include <vector>
#include <math.h>
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "pcl_conversions/pcl_conversions.h"
#include "pcl/point_cloud.h"
#include "pcl/point_types.h"
#include "rclcpp/time.hpp"
#include "CommonStruct.h"
//Synchronize topic header files
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
//Custom message topics
#include "perceptiont1_msg/msg/bev_perception.hpp"
#include "perceptiont1_msg/msg/point.hpp"
#include "pygridmap_msg/msg/polygon_list.hpp"
#include "autodrive_msgs/msg/gps_convert_enu.hpp"
//Function
#include "Plangradient.h"
#include "LidarClusterring.h"
#include "ReadInitFile.h"
#include "GridDetect.h"
#include <pcl/surface/concave_hull.h>
#include <pcl/filters/crop_hull.h>
#include <cstdlib>

using lidar_msg = sensor_msgs::msg::PointCloud2;
using percept1_msg = perceptiont1_msg::msg::BevPerception;
using gridmap_msg = pygridmap_msg::msg::PolygonList;
using gps_msg = autodrive_msgs::msg::GpsConvertEnu;


class PointRecvied : public rclcpp::Node {
public:
    PointRecvied()
        : Node("point_receiver_node") {
        system(Filbuild.c_str());
        this->declare_parameter<std::string>("file_path", "default_value");
        std::string fileName;
        this->get_parameter("file_path", fileName);
        //get param road file so---------------------------------------------------------------------------
        std::cout << fileName << "  : File path " << std::endl;
        ReadInitFile readInitFile(fileName);
        InitParam initParam = readInitFile.getParams();
        initParam1 = initParam;
        readInitFile.printInitParam();
        paramint();
        std::thread
                publish_data(std::bind(&PointRecvied::publish_resuit, this));
        publish_data.detach();
        std::thread
                Iamge_data(std::bind(&PointRecvied::publish_map_, this));
        Iamge_data.detach();
        //send data ----------------------------------------------------------------------------
        publisher_ = this->create_publisher<percept1_msg>(initParam1.topicname.sendtopicname, rclcpp::QoS{1});
        publisher_map = this->create_publisher<percept1_msg>(initParam1.topicname.sendmaptopic, rclcpp::QoS{1});

        //recvied data (道闸)----------------------------------------------------------------------------
        sub_map = this->create_subscription<gridmap_msg>(initParam1.topicname.recvied_map_name, 10,
                                                         [this](const gridmap_msg::SharedPtr msg) {
                                                             map_callback(msg);
                                                         });

        //recvied data (ROAD)----------------------------------------------------------------------------
        sub_map_road = this->create_subscription<gridmap_msg>(initParam1.topicname.recvied_map_road, 10,
                                                              [this](const gridmap_msg::SharedPtr msg) {
                                                                  map_road_callback(msg);
                                                              });

        std::string gps_name = "/localization/enu_pose";
        gpsinfo_sub.subscribe(this, gps_name);


        lidar_sub.reserve(initParam1.devicenum);
        for (int i = 0; i < initParam1.devicenum; ++i) {
            lidar_sub.push_back(std::make_shared<message_filters::Subscriber<lidar_msg> >(
                this, initParam1.topicname.lidartopic.at(i), rclcpp::SensorDataQoS().get_rmw_qos_profile()));
        }
        // //meassge fit ----------------------------------------------------------------------------------
        sync_ = std::make_shared<message_filters::Synchronizer<SyncPolicy> >(
            SyncPolicy(30), *lidar_sub.at(0), *lidar_sub.at(1), *lidar_sub.at(2), gpsinfo_sub);
        sync_->registerCallback(&PointRecvied::syncCallback, this);
    }

    ~PointRecvied() {
    }

private:
    void paramint() {
        out_flag = false;
        map_flag = false;
        map_flag_road = false;
        shows_flag = false;
        isopenCluster_flag = true;
        image_cloud.reset(new pcl::PointCloud<pcl::PointXYZ>);
        detectGridLength = 0.1;
        detectMinX = -50.f;
        detectMaxX = 50.f;
        detectMinY = -50.f;
        detectMaxY = 50.f;
        cloudImageWidth = round((detectMaxX - detectMinX) / detectGridLength);
        cloudImageHeight = round((detectMaxY - detectMinY) / detectGridLength);
    }

    void map_callback(const gridmap_msg::SharedPtr msg) {
        std::vector<Polygon> pylist;
        Polygonlist map_listt;
        auto msg_e = *msg;
        if (!msg_e.polygons.empty() && !map_flag) {
            map_list.infotimes = msg_e.header.stamp;
            for (int i = 0; i < (int) msg_e.polygons.size(); ++i) {
                auto info_pi = msg_e.polygons.at(i);
                Polygon pi;
                pi.id = info_pi.id;
                pi.Datatype = 0;
                pi.Datatype = info_pi.datatype;
                pi.length = info_pi.length;
                pi.width = info_pi.width;
                pi.heding = info_pi.gridheading;
                pi.pos_x = info_pi.centor_x;
                pi.pos_y = info_pi.centor_y;
                pi.heding_ecu = info_pi.centor_odom_heading;
                pi.pos_x_ecu = info_pi.centor_odom_x;
                pi.pos_y_ecu = info_pi.centor_odom_y;
                pi.points_number = info_pi.points_number;
                for (int j = 0; j < (int) info_pi.points.size(); ++j) {
                    pcl::PointXYZ corrpoints;
                    corrpoints.x = info_pi.points.at(j).x;
                    corrpoints.y = info_pi.points.at(j).y;
                    corrpoints.z = 0;
                    pi.points.push_back(corrpoints);
                }
                map_list.polygons.push_back(pi);
            }
            map_listt = map_list;
            std::cout << "barry  recvied sucessfull" << std::endl;
            map_flag = true;
        }
        DataSplitting_braay(map_listt, pylist);
        if (pylist.empty()) {
            isopenCluster_flag = true;
        } else {
            isopenCluster_flag = false;
        }
        usleep(1000 * 10);
    }

    void map_road_callback(const gridmap_msg::SharedPtr msg) {
        auto msg_e = *msg;
        if (!msg_e.polygons.empty() && !map_flag_road) {
            map_list_road.infotimes = msg_e.header.stamp;
            for (int i = 0; i < (int) msg_e.polygons.size(); ++i) {
                auto info_pi = msg_e.polygons.at(i);
                Polygon pi;
                pi.id = info_pi.id;
                pi.Datatype = info_pi.datatype;
                pi.length = info_pi.length;
                pi.width = info_pi.width;
                pi.heding = info_pi.gridheading;
                pi.pos_x = info_pi.centor_x;
                pi.pos_y = info_pi.centor_y;
                pi.heding_ecu = info_pi.centor_odom_heading;
                pi.pos_x_ecu = info_pi.centor_odom_x;
                pi.pos_y_ecu = info_pi.centor_odom_y;
                pi.points_number = info_pi.points_number;
                for (int j = 0; j < (int) info_pi.points.size(); ++j) {
                    pcl::PointXYZ corrpoints;
                    corrpoints.x = info_pi.points.at(j).x;
                    corrpoints.y = info_pi.points.at(j).y;
                    corrpoints.z = 0;
                    pi.points.push_back(corrpoints);
                }
                map_list_road.polygons.push_back(pi);
            }
            std::cout << "road recvied sucessfull" << std::endl;
            map_flag_road = true;
        }
        usleep(1000 * 10);
    }

private: //imu  ->  funstion
    double recvied_end1 = 0.f;
    double recvied_end2 = 0.f;
    FILE *gpsFile = fopen("gps_rot.txt", "a");
    std::string Filbuild = "mkdir ./pcd_data";
    int framecount = 0;
    float firstx, firsty, firstz;

    std::string intToString(int i, unsigned int zeroNum) {
        std::string si = std::to_string(i);
        int siSize = si.size();
        if (siSize < zeroNum) {
            for (int j = 0; j < zeroNum - siSize; ++j) {
                si = "0" + si;
            }
        }
        return si;
    }

    void syncCallback(
        const lidar_msg::ConstSharedPtr &cloud1,
        const lidar_msg::ConstSharedPtr &cloud2, const lidar_msg::ConstSharedPtr &cloud3,
        const gps_msg::ConstSharedPtr &gpsx) {
        recvied_end1 = cv::getTickCount();
        printf("syscontime :  %lf\n", (recvied_end1 - recvied_end2) / cv::getTickFrequency());
        std::vector<lidar_frame_info> lidar_recviedIfno;
        lidar_recviedIfno.resize(initParam1.devicenum);
        auto processLidar = [](const auto &cloud, auto &info) {
            pcl::PointCloud<pcl::PointXYZ>::Ptr temp_cloud(new pcl::PointCloud<pcl::PointXYZ>);
            pcl::fromROSMsg(*cloud, *temp_cloud);
            info.frametime = cloud->header.stamp;
            *info.lidarFrame_data = *temp_cloud;
        };
        std::vector<lidar_msg::ConstSharedPtr> clouds;
        clouds.reserve(initParam1.devicenum);
        clouds = {cloud1, cloud2, cloud3};
        for (size_t i = 0; i < clouds.size(); ++i) {
            processLidar(clouds[i], lidar_recviedIfno.at(i));
            if (i == 0 && framecount % 5 == 0 && initParam1.isOpenIMUCabrtion == 1) {
                double bevtime1 = cloud1->header.stamp.sec + cloud1->header.stamp.nanosec * 1e-9;
                printf("gps  header time :  %lf\n", bevtime1);
                gps_info aoi;
                aoi.pitch = gpsx->angle_pitch;
                aoi.roll = gpsx->angle_roll;
                std::cout << "aoi.pitch:"  << aoi.pitch  <<"      aoi.roll:"    << aoi.roll  <<std::endl;
                if (0 == framecount) {
                    firstx = gpsx->pos_east;
                    firsty = gpsx->pos_east;
                    firstz = gpsx->pos_east;
                }
                aoi.heading = gpsx->heading_enu;
                std::cout << "aoi.heading:"  << gpsx->heading_enu  <<std::endl;
                std::cout << "aoi.headingttt:"  << gpsx->angle_heading  <<std::endl;
                aoi.xtrans = gpsx->pos_east - firstx;
                aoi.ytrans = gpsx->pos_north - firsty;
                aoi.ztrans = gpsx->pos_up - firstz;
                fprintf(gpsFile, "%.2f %.2f %.2f %.2f %.2f %.2f\r\n", aoi.pitch, aoi.roll, aoi.heading, aoi.xtrans,
                        aoi.ytrans, aoi.ztrans);
                std::string tname = intToString(framecount, 4);
                pcl::io::savePCDFileBinary("pcd_data/" + tname + ".pcd", *lidar_recviedIfno.at(i).lidarFrame_data);
            }
            lidar_recviedIfno.at(i).g_speek_x = gpsx->vel_e;
            lidar_recviedIfno.at(i).g_speek_y = gpsx->vel_n;
        }
        framecount++;
        if (!out_flag) {
            lidar_out = lidar_recviedIfno;
            out_flag = true;
        }
        if (!shows_flag) {
            for (int i = 0; i < initParam1.devicenum; ++i) {
                *image_cloud += *lidar_recviedIfno.at(i).lidarFrame_data;
            }
            shows_flag = true;
        }
        double endrecvied_end2 = cv::getTickCount();
        printf("syscontime___project :  %lf\n", (endrecvied_end2 - recvied_end1) / cv::getTickFrequency());
        recvied_end2 = cv::getTickCount();
    }

    bool sync_packages(std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> &incloud,
                       builtin_interfaces::msg::Time &current_time, cv::Point2f &gpsresult) {
        if (false == out_flag) {
            return false;
        }
        incloud.resize(initParam1.devicenum);
        current_time = lidar_out.front().frametime;
        gpsresult.x = lidar_out.front().g_speek_x;
        gpsresult.y = lidar_out.front().g_speek_y;
        for (int i = 0; i < initParam1.devicenum; ++i) {
            incloud[i].reset(new pcl::PointCloud<pcl::PointXYZ>);
            *incloud[i] = *lidar_out[i].lidarFrame_data;
        }
        lidar_out.clear();
        out_flag = false;
        std::cout << " data return susessfull" << std::endl;
        return true;
    }

    std::vector<Point2D> convexHullGrahamScan(std::vector<Point2D> &points) {
        int n = points.size();
        if (n <= 3) {
            return points;
        }
        int min_index = 0;
        for (int i = 1; i < n; i++) {
            if (points[i] < points[min_index]) {
                min_index = i;
            }
        }
        std::swap(points[0], points[min_index]);
        Point2D pivot = points[0];
        std::sort(points.begin() + 1, points.end(),
                  [pivot](const Point2D &a, const Point2D &b) {
                      double orient = cross(pivot, a, b);
                      if (std::abs(orient) < 1e-9) {
                          return distanceSquared(pivot, a) < distanceSquared(pivot, b);
                      }
                      return orient > 0; //
                  });

        std::vector<Point2D> hull;
        hull.push_back(points[0]);
        hull.push_back(points[1]);
        hull.push_back(points[2]);

        for (int i = 3; i < n; i++) {
            while (hull.size() >= 2) {
                Point2D &p1 = hull[hull.size() - 2];
                Point2D &p2 = hull[hull.size() - 1];
                Point2D &p3 = points[i];

                if (cross(p1, p2, p3) <= 0) {
                    hull.pop_back();
                } else {
                    break;
                }
            }
            hull.push_back(points[i]);
        }
        return hull;
    }

    void publish_resuit() {
        cellgrid::CellGrid planet(initParam1.groundParams);
        lidarCluster_port lidarClusterPorts(initParam1.clusterParams);
        std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> incloud;
        builtin_interfaces::msg::Time current_time;
        mapgrid::mapdetect mapdetects_cluster(initParam1.mapParams);
        cv::Point2f gp_reult;
        long startTime;
        long endTime;
        while (rclcpp::ok()) {
            if (sync_packages(incloud, current_time, gp_reult)) {
                Polygonlist map_list_copy;
                if (map_flag_road) {
                    map_list_copy = map_list_road;
                    map_list_road = {};
                    map_flag_road = false;
                }
                std::vector<Cluster> clusterringClusters;
                std::vector<pcl::PointXYZ> clusterringCloud_1;
                std::vector<pcl::PointXYZ> clusterringCloud_2;
                std::vector<pcl::PointXYZ> clusterringCloud_voxel1;
                std::vector<pcl::PointXYZ> clusterringCloud_voxel2;
                double planestrattime = cv::getTickCount();
                for (int i = 0; i < initParam1.devicenum; ++i) {
                    auto lidar_data = incloud.at(i);
                    planet.tHmin = -0.8;
                    planet.tHmax = 1;
                    planet.hSeonsor = initParam1.groundParams.lidarSenor.at(i);
                    planet.stats = i;
                    std::vector<pcl::PointXYZ> seg_obj_1;
                    std::vector<pcl::PointXYZ> seg_obj_2;
                    planet.GroundSegmentationt(lidar_data, seg_obj_1, seg_obj_2); //1  < 6   2  >  6
                    clusterringCloud_1.insert(clusterringCloud_1.end(), seg_obj_1.begin(), seg_obj_1.end());
                    clusterringCloud_2.insert(clusterringCloud_2.end(), seg_obj_2.begin(), seg_obj_2.end());
                }
                incloud.clear();
                double planeendtime = cv::getTickCount();
                printf("plane time :  %lf\n", (planeendtime - planestrattime) / cv::getTickFrequency());

                double clustertimestart = cv::getTickCount();
                lidarClusterPorts.grid_x = 0.12f;
                lidarClusterPorts.grid_y = 0.12f;
                lidarClusterPorts.grid_z = 0.12f;
                lidarClusterPorts.CloudThinning(clusterringCloud_1, clusterringCloud_voxel1);
                lidarClusterPorts.grid_x = 0.25f;
                lidarClusterPorts.grid_y = 0.25f;
                lidarClusterPorts.grid_z = 0.25f;
                lidarClusterPorts.CloudThinning(clusterringCloud_2, clusterringCloud_voxel2);
                std::cout << "voexl grid finish" << std::endl;
                clusterringCloud_voxel1.insert(clusterringCloud_voxel1.end(), clusterringCloud_voxel2.begin(),
                                               clusterringCloud_voxel2.end());
                std::vector<pcl::PointXYZ> area_points_cluster; //seg_end cluster points
                if (!map_list_copy.polygons.empty()) {
                    for (int i = 0; i < (int) clusterringCloud_voxel1.size(); ++i) {
                        for (int j = 0; j < (int) map_list_copy.polygons.size(); j++) {
                            //std::cout <<"  : ROAD STATUS :" << j <<  "  :"   << map_list_copy.polygons.at(j).Datatype  << std::endl;
                            if (map_list_copy.polygons.at(j).length == -1 &&
                                (map_list_copy.polygons.at(j).Datatype == 1 ||
                                 map_list_copy.polygons.at(j).Datatype == 2 ||
                                 map_list_copy.polygons.at(j).Datatype == 3)) {
                                if (clusterringCloud_voxel1.at(i).z > 1.5) continue;
                                area_points_cluster.push_back(clusterringCloud_voxel1.at(i));
                            } else {
                                if (true == mapdetects_cluster.
                                    inRange_1(map_list_copy.polygons.at(j), clusterringCloud_voxel1.at(i))) {
                                    area_points_cluster.push_back(clusterringCloud_voxel1.at(i));
                                }
                            }
                        }
                    }
                    std::cout << "bounder sucessful" << std::endl;
                } else {
                    for (std::vector<pcl::PointXYZ>::iterator it = clusterringCloud_voxel1.begin();
                         it < clusterringCloud_voxel1.end();) {
                        if (it->y < -10 || it->y > 10) {
                            it = clusterringCloud_voxel1.erase(it);
                        } else {
                            it++;
                        }
                    }
                    area_points_cluster = clusterringCloud_voxel1;
                    std::cout << "  道路边界已经丢失: 采用车前聚类 ,待检测点云尺寸:" << area_points_cluster.size()
                            << std::endl;
                }
                if (false == isopenCluster_flag) {
                    for (std::vector<pcl::PointXYZ>::iterator it = clusterringCloud_voxel1.begin();
                         it < clusterringCloud_voxel1.end();) {
                        if (it->y < -0.45 || it->y > 0.45) {
                            it = clusterringCloud_voxel1.erase(it);
                        } else {
                            it++;
                        }
                    }
                    area_points_cluster = clusterringCloud_voxel1;
                    std::cout << "  检测道闸已经成功: 采用area_points_cluster聚类，关闭车道线内聚类效果 ,待检测点云尺寸:"
                            << area_points_cluster.size() << std::endl;
                }
                std::cout << area_points_cluster.size() << "  :最终待检测点云尺寸" << std::endl;
                lidarClusterPorts.LidarClusterring(area_points_cluster, clusterringClusters);
                std::cout << clusterringClusters.size() << "  :聚类单位" << std::endl;
                percept1_msg cluster_list;
                cluster_list.header.stamp = current_time;
                cluster_list.odom.pose.pose.position.x = gp_reult.x;
                cluster_list.odom.pose.pose.position.y = gp_reult.y;
                for (int i = 0; i < (int) clusterringClusters.size(); ++i) {
                    perceptiont1_msg::msg::Object pi;
                    auto cluster_index = clusterringClusters.at(i);
                    if (cluster_index.points_poly.size() > 4) {
                        std::vector<Point2D> cell = convexHullGrahamScan(cluster_index.points_poly);
                        clusterringClusters.at(i).points_poly.clear();
                        clusterringClusters.at(i).points_poly = cell;
                        for (int j = 0; j < cell.size(); ++j) {
                            perceptiont1_msg::msg::Point point;
                            point.x = cell[j].x;
                            point.y = cell[j].y;
                            pi.points.push_back(point);
                        }
                    }
                    pi.track_id = i;
                    pi.type = cluster_index.typeID;
                    pi.center.x = cluster_index.posX;
                    pi.center.y = cluster_index.posY;
                    pi.center.z = cluster_index.posZ;
                    pi.type_confidence = cluster_index.score;
                    pi.size.length = cluster_index.length;
                    pi.size.width = cluster_index.width;
                    pi.size.height = cluster_index.height;
                    pi.yaw = cluster_index.direct;
                    cluster_list.object_lists.objects.push_back(pi);
                }
                publisher_->publish(cluster_list);
                std::cout << "   数据发送成功   " << std::endl;
                if (1 == initParam1.viewer_cluster) {
                    //图像显示
                    std::vector<std::vector<cv::Point2f> > detech_box;
                    detech_box.resize(map_list_copy.polygons.size());
                    for (int i = 0; i < (int) map_list_copy.polygons.size(); i++) {
                        for (int j = 0; j < (int) map_list_copy.polygons.at(i).points.size(); j++) {
                            auto index = map_list_copy.polygons.at(i).points.at(j);
                            cv::Point2f pi = cv::Point2f(index.x, index.y);
                            detech_box.at(i).push_back(pi);
                        }
                    }
                    pcl::PointCloud<pcl::PointXYZ>::Ptr cloudOut(new pcl::PointCloud<pcl::PointXYZ>);
                    cloudOut->insert(cloudOut->end(), area_points_cluster.begin(), area_points_cluster.end());
                    cloud_imageviewer(cloudOut, detech_box, "clustes_A", clusterringClusters);
                }
                endTime = cv::getTickCount();
                std::cout << "project-------------time :" << (endTime - startTime) / cv::getTickFrequency() <<
                        std::endl;
                startTime = cv::getTickCount();
            } else {
                usleep(1000);
            }
        }
    }

    void publish_map_() {
        mapgrid::mapdetect mapdetects(initParam1.mapParams);
        while (rclcpp::ok()) {
            if (shows_flag) {
                pcl::PointCloud<pcl::PointXYZ>::Ptr mapImage(new pcl::PointCloud<pcl::PointXYZ>);
                *mapImage = *image_cloud;
                image_cloud->clear();
                shows_flag = false;
                std::vector<std::vector<cv::Point2f> > detech_box;
                if (map_flag) {
                    Polygonlist map_list_copy = map_list;
                    map_list = {};
                    map_flag = false;
                    double mapdetectstrattime = cv::getTickCount();
                    std::vector<std::vector<pcl::PointXYZ> > area_points_mi;
                    std::vector<Polygon> pylist;
                    DataSplitting(map_list_copy, detech_box, pylist);
                    area_points_mi = mapdetects.Rampdetect(mapImage, pylist);
                    double mapdetectendtime = cv::getTickCount();
                    printf("area_points_mi time :  %lf\n", (mapdetectendtime - mapdetectstrattime) / cv::getTickFrequency());
                    percept1_msg gridmap_list;
                    gridmap_list.header.stamp = map_list_copy.infotimes;;
                    for (int i = 0; i < (int) area_points_mi.size(); ++i) {
                        if (area_points_mi.at(i).size() > initParam1.mapParams.point_size) {
                            perceptiont1_msg::msg::Object pi;
                            auto map_index = map_list_copy.polygons.at(i);
                            pi.track_id = i;
                            pi.type = 0;
                            pi.center.z = 0;
                            pi.type_confidence = 1;
                            pi.size.length = map_index.length;
                            pi.size.width = map_index.width;
                            pi.size.height = 2.0;
                            pi.yaw_odom = map_index.heding_ecu;
                            pi.center_odom.x = map_index.pos_x_ecu;
                            pi.center_odom.y = map_index.pos_y_ecu;
                            gridmap_list.object_lists.objects.push_back(pi);
                        }
                    }
                    publisher_map->publish(gridmap_list);
                }
                if (1 == initParam1.viewer_barrier) {
                    std::vector<Cluster> result;
                    cloud_imageviewer(mapImage, detech_box, "barrier_B", result);
                }
            } else {
                usleep(1000);
            }
        }
        fclose(gpsFile);
    }

    std::string to_string_two_decimals(float speedobj) {
        char buffer[32];
        snprintf(buffer, sizeof(buffer), "%.2f", speedobj);
        return std::string(buffer);
    }

    void cloud_imageviewer(pcl::PointCloud<pcl::PointXYZ>::Ptr incloud,
                           std::vector<std::vector<cv::Point2f> > detech_box, std::string named,
                           std::vector<Cluster> result) {
        cv::Mat cloudImage;
        cloudImage = cv::Mat(cloudImageHeight, cloudImageWidth, CV_8UC3, cv::Scalar(0));
        pcl::PointXYZ vertex[4];
        vertex[0].x = 1.5;
        vertex[0].y = 1.0;
        vertex[1].x = 1.5;
        vertex[1].y = -0.9;
        vertex[2].x = -1.5;
        vertex[2].y = -0.9;
        vertex[3].x = -1.5;
        vertex[3].y = 1.0;
        cv::Point2f points[4] = {{0}};
        points[0].x = cvRound((vertex[0].x - detectMinX) * 1 / detectGridLength);
        points[0].y = cvRound((detectMaxY - vertex[0].y) * 1 / detectGridLength);
        points[1].x = cvRound((vertex[1].x - detectMinX) * 1 / detectGridLength);
        points[1].y = cvRound((detectMaxY - vertex[1].y) * 1 / detectGridLength);
        points[2].x = cvRound((vertex[2].x - detectMinX) * 1 / detectGridLength);
        points[2].y = cvRound((detectMaxY - vertex[2].y) * 1 / detectGridLength);
        points[3].x = cvRound((vertex[3].x - detectMinX) * 1 / detectGridLength);
        points[3].y = cvRound((detectMaxY - vertex[3].y) * 1 / detectGridLength);
        cv::line(cloudImage, points[0], points[1], cv::Scalar(255, 255, 0), 2);
        cv::line(cloudImage, points[1], points[2], cv::Scalar(255, 255, 0), 2);
        cv::line(cloudImage, points[2], points[3], cv::Scalar(255, 255, 0), 2);
        cv::line(cloudImage, points[3], points[0], cv::Scalar(255, 255, 0), 2);
        //------------------------------------draw road boundary-----------------------------------------
        for (int i = 0; i < (int) detech_box.size(); i++) {
            // true box
            int pointNumb = detech_box.at(i).size();
            auto top = detech_box.at(i);
            std::vector<cv::Point> points;
            points.resize(pointNumb);
            for (int j = 0; j < pointNumb; j++) {
                points[j].x = cvRound((top[j].x - detectMinX) * 1 / detectGridLength);
                points[j].y = cvRound((detectMaxY - top[j].y) * 1 / detectGridLength);
            }
            for (int j = 1; j < pointNumb; j++) {
                cv::line(cloudImage, points[j - 1], points[j], cv::Scalar(255, 255, 0), 2);
            }
        }
        //新增     --》
        for (int i = 0; i < (int) result.size(); i++) {
            auto ti = result.at(i);
            std::vector<cv::Point> points;
            cv::Point2f pointcentor;
            pointcentor.x = ti.posX;
            pointcentor.y = ti.posY;
            points.resize(ti.points_poly.size());
            for (int j = 0; j < points.size(); j++) {
                points[j].x = cvRound((ti.points_poly[j].x - detectMinX) * 1 / detectGridLength);
                points[j].y = cvRound((detectMaxY - ti.points_poly[j].y) * 1 / detectGridLength);
            }
            for (int j = 1; j < points.size(); j++) {
                cv::line(cloudImage, points[j - 1], points[j], cv::Scalar(255, 255, 0), 2);
            }
            cv::line(cloudImage, points[points.size() - 1], points[0], cv::Scalar(255, 255, 0), 2);
            std::string chInfo = to_string_two_decimals(pointcentor.x) + to_string_two_decimals(pointcentor.y);
            putText(cloudImage, chInfo.c_str(), cv::Point(points[0].x, points[0].y), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(255, 255, 255), 1);
        }
        /*for (int i = 0; i < (int) result.size(); i++) {
            auto ti = result.at(i);
            std::vector<cv::Point2f> boxbound;
            cv::Point2f p1, p2, p3, p4;
            p1.x = ti.posX - ti.length / 2;
            p1.y = ti.posY + ti.width / 2;
            boxbound.push_back(p1);
            p2.x = ti.posX + ti.length / 2;
            p2.y = ti.posY + ti.width / 2;
            boxbound.push_back(p2);
            p3.x = ti.posX + ti.length / 2;
            p3.y = ti.posY - ti.width / 2;
            boxbound.push_back(p3);
            p4.x = ti.posX - ti.length / 2;
            p4.y = ti.posY - ti.width / 2;
            boxbound.push_back(p4);
            std::vector<cv::Point> points;
            cv::Point2f pointcentor;
            pointcentor.x = ti.posX;
            pointcentor.y = ti.posY;
            points.resize(4);
            for (int j = 0; j < 4; j++) {
                cv::Point2f pi = rotatePoint(boxbound.at(j), pointcentor, ti.direct);
                points[j].x = cvRound((pi.x - detectMinX) * 1 / detectGridLength);
                points[j].y = cvRound((detectMaxY - pi.y) * 1 / detectGridLength);
            }

            for (int j = 1; j < 4; j++) {
                cv::line(cloudImage, points[j - 1], points[j], cv::Scalar(255, 255, 0), 2);
            }
            cv::line(cloudImage, points[3], points[0], cv::Scalar(255, 255, 0), 2);
            std::string chInfo = to_string_two_decimals(pointcentor.x) + to_string_two_decimals(pointcentor.y);

            putText(cloudImage, chInfo.c_str(), cv::Point(points[0].x, points[0].y), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(255, 255, 255), 1);
        }*/
        for (int i = 0; i < (int) incloud->points.size(); i++) {
            pcl::PointXYZ pointXYZRGB = incloud->points.at(i);
            if (pointXYZRGB.x < detectMinX || pointXYZRGB.x > detectMaxX || pointXYZRGB.y < detectMinY
                ||
                pointXYZRGB.y > detectMaxY)
                continue;
            int m = std::min((-pointXYZRGB.y + detectMaxY) / detectGridLength, cloudImage.rows - 1.f);
            int n = std::min((pointXYZRGB.x - detectMinX) / detectGridLength, cloudImage.cols - 1.f);
            cv::Vec3b tempRGB;
            tempRGB(0) = 255;
            tempRGB(1) = 255;
            tempRGB(2) = 255;
            cloudImage.at<cv::Vec3b>(m, n) = tempRGB;
        }
        imshow(named, cloudImage);
        cv::waitKey(1);
    }

    void DataSplitting(Polygonlist indata, std::vector<std::vector<cv::Point2f> > &detech_box,
                       std::vector<Polygon> &Parkinglist) {
        detech_box.resize(indata.polygons.size());
        for (int i = 0; i < (int) indata.polygons.size(); i++) {
            for (int j = 0; j < (int) indata.polygons.at(i).points.size(); j++) {
                auto index = indata.polygons.at(i).points.at(j);
                cv::Point2f pi = cv::Point2f(index.x, index.y);
                detech_box.at(i).push_back(pi);
            }
            //std::cout << indata.polygons.at(i).Datatype  <<"  :indata.polygons.at(i).Datatype"  << std::endl;
            if (indata.polygons.at(i).Datatype == 0) {
                Parkinglist.push_back(indata.polygons.at(i));
            }
        }
    }

    void DataSplitting_braay(Polygonlist indata, std::vector<Polygon> &Parkinglist) {
        for (int i = 0; i < (int) indata.polygons.size(); i++) {
            //std::cout << indata.polygons.at(i).Datatype << "  :indata.polygons.at(i).Datatype" << std::endl;
            if (indata.polygons.at(i).Datatype == 0) {
                Parkinglist.push_back(indata.polygons.at(i));
            }
        }
    }

    cv::Point2f rotatePoint(cv::Point2f p, cv::Point2f center, float angle) {
        float s = sin(angle + M_PI / 2);
        float c = cos(angle + M_PI / 2);
        p -= center;
        float xnew = p.x * c - p.y * s;
        float ynew = p.x * s + p.y * c;
        return cv::Point2f(xnew + center.x, ynew + center.y);
    }

private
:
    std::vector<std::shared_ptr<message_filters::Subscriber<lidar_msg> > >
    lidar_sub;
    rclcpp::Publisher<percept1_msg>::SharedPtr publisher_;
    rclcpp::Publisher<percept1_msg>::SharedPtr publisher_map; // to public map info
    rclcpp::Subscription<gridmap_msg>::SharedPtr sub_map; //  from map topic
    rclcpp::Subscription<gridmap_msg>::SharedPtr sub_map_road; //  from map topic road
    message_filters::Subscriber<gps_msg> gpsinfo_sub;
    typedef message_filters::sync_policies::ApproximateTime<lidar_msg, lidar_msg, lidar_msg, gps_msg> SyncPolicy;
    typedef message_filters::Synchronizer<SyncPolicy> Sync;
    std::shared_ptr<Sync> sync_;

private:
    std::vector<lidar_frame_info> lidar_out;
    std::vector<Cluster> lidarclusters_cluster;
    bool out_flag;
    bool map_flag;
    bool map_flag_road;
    bool isopenCluster_flag;
    bool shows_flag;
    pcl::PointCloud<pcl::PointXYZ>::Ptr image_cloud;
    Polygonlist map_list;
    Polygonlist map_list_road;
    InitParam initParam1;
    float cluster_stauts = 0;

private:
    float detectGridLength;
    float detectMinX;
    float detectMaxX;
    float detectMinY;
    float detectMaxY;
    int cloudImageWidth;
    int cloudImageHeight;
};

int main(int argc, char *argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<PointRecvied>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
