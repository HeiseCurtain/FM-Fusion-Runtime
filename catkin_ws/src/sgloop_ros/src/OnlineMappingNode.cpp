#include <iostream>
#include <memory>
#include <vector>
#include <string>
#include <chrono>

#include <ros/ros.h>
#include <cv_bridge/cv_bridge.h>

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <sensor_msgs/Image.h>
#include <std_msgs/String.h>
#include <nav_msgs/Odometry.h>

#include <open3d/Open3D.h>
#include <opencv2/opencv.hpp>
#include <jsoncpp/json/json.h>

#include "tools/Utility.h"
#include "tools/TicToc.h"
#include "mapping/SemanticMapping.h"
#include "Visualization.h"

using namespace message_filters;

class OnlineMappingSys
{
public:
    OnlineMappingSys(ros::NodeHandle& nh, ros::NodeHandle& nh_private) : viz(nh, nh_private), seq_id(0)
    {
        std::string config_file;
        nh_private.param("cfg_file", config_file, std::string("config.yaml"));
        nh_private.param("local_agent", LOCAL_AGENT, std::string("agentA"));
        nh_private.param("world_frame", world_frame, std::string("world"));
        nh_private.param("o3d_verbose_level", o3d_verbose_level, 2);
        nh_private.param("debug", debug, false);
        nh_private.param("print_timing", print_timing, true);

        global_config = fmfusion::utility::create_scene_graph_config(config_file, true);
        open3d::utility::SetVerbosityLevel((open3d::utility::VerbosityLevel)o3d_verbose_level);
        semantic_mapping = new fmfusion::SemanticMapping(global_config->mapping_cfg, global_config->instance_cfg);

        std::string rgb_topic, depth_topic, mask_topic, label_topic, odom_topic;
        nh_private.param("rgb_topic", rgb_topic, std::string("/sync/color/image_raw"));
        nh_private.param("depth_topic", depth_topic, std::string("/sync/depth/image_rect_raw"));
        nh_private.param("mask_topic", mask_topic, std::string("/sync/mask"));
        nh_private.param("label_topic", label_topic, std::string("/sync/label"));
        nh_private.param("odom_topic", odom_topic, std::string("/sync/odom"));

        int sub_queue_size, sync_queue_size;
        nh_private.param("sub_queue_size", sub_queue_size, 10);
        nh_private.param("sync_queue_size", sync_queue_size, 10);

        rgb_sub_.reset(new message_filters::Subscriber<sensor_msgs::Image>(nh, rgb_topic, sub_queue_size));
        depth_sub_.reset(new message_filters::Subscriber<sensor_msgs::Image>(nh, depth_topic, sub_queue_size));
        mask_sub_.reset(new message_filters::Subscriber<sensor_msgs::Image>(nh, mask_topic, sub_queue_size));
        odom_sub_.reset(new message_filters::Subscriber<nav_msgs::Odometry>(nh, odom_topic, sub_queue_size));
        label_sub_raw_ = nh.subscribe(label_topic, sub_queue_size, &OnlineMappingSys::labelCallback, this);         // 没有 header.stampamp 的 label topic 单独订阅

        sync_.reset(new Synchronizer(SyncPolicy(sync_queue_size), *rgb_sub_, *depth_sub_, *mask_sub_, *odom_sub_));
        sync_->registerCallback(boost::bind(&OnlineMappingSys::syncCallback, this, _1, _2, _3, _4));

        ROS_INFO("OnlineMappingNode initialized with:");
        ROS_INFO(" - local_agent:     %s", LOCAL_AGENT.c_str());
        ROS_INFO(" - world_frame:     %s", world_frame.c_str());
        ROS_INFO(" - rgb_topic:       %s", rgb_topic.c_str());
        ROS_INFO(" - depth_topic:     %s", depth_topic.c_str());
        ROS_INFO(" - mask_topic:      %s", mask_topic.c_str());
        ROS_INFO(" - label_topic:     %s", label_topic.c_str());
        ROS_INFO(" - odom_topic:      %s", odom_topic.c_str());
        ROS_INFO(" - sub_queue_size:  %d", sub_queue_size);
        ROS_INFO(" - sync_queue_size: %d", sync_queue_size);
        ROS_INFO(" - print_timing:    %s", print_timing ? "true" : "false");
    }

    void labelCallback(const std_msgs::StringConstPtr& label_msg)
    {
        latest_label_json_ = label_msg->data;
        has_latest_label_ = true;
    }

    double timeMs(const std::chrono::steady_clock::time_point& start,
                  const std::chrono::steady_clock::time_point& end)
    {
        return std::chrono::duration<double, std::milli>(end - start).count();
    }

    void syncCallback(const sensor_msgs::ImageConstPtr& rgb_msg,
                      const sensor_msgs::ImageConstPtr& depth_msg,
                      const sensor_msgs::ImageConstPtr& mask_msg,
                      const nav_msgs::OdometryConstPtr& odom_msg)
    {
        auto t_total_start = std::chrono::steady_clock::now();

        if(!odom_msg->header.frame_id.empty() && odom_msg->header.frame_id != world_frame) {
            ROS_WARN_THROTTLE(2.0, "Odom frame_id [%s] != world_frame [%s]", odom_msg->header.frame_id.c_str(), world_frame.c_str());
        }

        // 1. 从里程计里读取当前位姿
        auto t_pose_start = std::chrono::steady_clock::now();

        Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
        pose(0, 3) = odom_msg->pose.pose.position.x;
        pose(1, 3) = odom_msg->pose.pose.position.y;
        pose(2, 3) = odom_msg->pose.pose.position.z;

        Eigen::Quaterniond eq(
            odom_msg->pose.pose.orientation.w,
            odom_msg->pose.pose.orientation.x,
            odom_msg->pose.pose.orientation.y,
            odom_msg->pose.pose.orientation.z
        );
        pose.block<3,3>(0,0) = eq.toRotationMatrix();

        auto t_pose_end = std::chrono::steady_clock::now();

        // 2. 读取并转换 RGB、深度和 mask 图像
        auto t_image_start = std::chrono::steady_clock::now();

        cv::Mat color_cv;
        cv::Mat depth_cv;
        cv::Mat mask_cv;
        try {
            color_cv = cv_bridge::toCvShare(rgb_msg, "rgb8")->image;
            depth_cv = cv_bridge::toCvShare(depth_msg, depth_msg->encoding)->image;
            mask_cv = cv_bridge::toCvShare(mask_msg, "mono8")->image;
        } catch (cv_bridge::Exception& e) {
            ROS_ERROR("cv_bridge exception: %s", e.what());
            return;
        }

        open3d::geometry::Image o3d_color, o3d_depth;
        o3d_color.Prepare(color_cv.cols, color_cv.rows, 3, 1);
        memcpy(o3d_color.data_.data(), color_cv.data, o3d_color.data_.size());

        int depth_bytes = 2;
        if(depth_msg->encoding == "32FC1") depth_bytes = 4;
        o3d_depth.Prepare(depth_cv.cols, depth_cv.rows, 1, depth_bytes);
        memcpy(o3d_depth.data_.data(), depth_cv.data, o3d_depth.data_.size());

        auto rgbd = open3d::geometry::RGBDImage::CreateFromColorAndDepth(
            o3d_color,
            o3d_depth,
            global_config->mapping_cfg.depth_scale,
            global_config->mapping_cfg.depth_max,
            false
        );

        auto t_image_end = std::chrono::steady_clock::now();

        // 3. 解析当前帧的实例检测结果
        auto t_label_start = std::chrono::steady_clock::now();

        std::vector<fmfusion::DetectionPtr> detections;
        int raw_detection_num = 0;
        int removed_detection_num = 0;

        if(!has_latest_label_) {
            ROS_WARN_THROTTLE(2.0, "No label JSON received yet on sync label topic, skipping this frame");
            return;
        }

        Json::Value root;
        Json::Reader reader;
        if(reader.parse(latest_label_json_, root)) {
            int img_width = rgb_msg->width;
            int img_height = rgb_msg->height;
            int MAX_BOX_AREA = global_config->mapping_cfg.max_box_area_ratio * (img_width * img_height);

            // 从 JSON 中提取检测结果，并根据 mask 面积和 bounding box 面积过滤掉不符合要求的检测结果
            auto detection_fs = std::make_shared<fmfusion::DetectionFile>(
                global_config->mapping_cfg.min_det_masks,
                MAX_BOX_AREA
            );
            detection_fs->ConvertFromJsonValue(root);


            // 统计原始检测数量，并过滤掉不符合要求的检测结果
            int K = detection_fs->detections.size();
            raw_detection_num = K;

            std::vector<int> to_remove_detections;

            for(int idx = 1; idx <= K; ++idx) {
                cv::Mat mask = (mask_cv == idx);
                detection_fs->detections[idx - 1]->instances_idxs_ = mask;

                int mask_area = cv::countNonZero(mask);
                int box_area = detection_fs->detections[idx - 1]->get_box_area();

                if(mask_area < global_config->mapping_cfg.min_det_masks || box_area > MAX_BOX_AREA) {
                    to_remove_detections.push_back(idx - 1);
                }
            }

            // 删除不符合要求的内容
            removed_detection_num = (int)to_remove_detections.size();

            for(int i = (int)to_remove_detections.size() - 1; i >= 0; --i) {
                detection_fs->detections.erase(detection_fs->detections.begin() + to_remove_detections[i]);
            }

            detections = detection_fs->detections;
        } else {
            ROS_WARN("Failed to parse label JSON");
        }

        auto t_label_end = std::chrono::steady_clock::now();

        // 4. 将当前帧融合进语义地图
        auto t_integrate_start = std::chrono::steady_clock::now();

        semantic_mapping->integrate(seq_id, rgbd, pose, detections);

        auto t_integrate_end = std::chrono::steady_clock::now();

        // 5. 发布轨迹、点云和实例可视化结果
        auto t_visualize_start = std::chrono::steady_clock::now();

        Visualization::render_camera_pose(pose, viz.camera_pose, world_frame, seq_id);
        Visualization::render_path(pose, viz.path_msg, viz.path, world_frame, seq_id);

        if(viz.pred_image.getNumSubscribers() > 0) {
            Visualization::render_rgb_detections(o3d_color, detections, viz.pred_image, world_frame);
        }

        // auto global_pcd = semantic_mapping->export_global_pcd(true, 0.15);
        // auto centroids = semantic_mapping->export_instance_centroids(0, debug);
        // auto annotations = semantic_mapping->export_instance_annotations(0);
        // Visualization::render_semantic_map(global_pcd, centroids, annotations, viz, world_frame);
        if(seq_id % 5 == 0) 
        {
            // 每隔几帧刷新一次全局语义地图，降低可视化开销。
            auto global_pcd = semantic_mapping->export_global_pcd(true, 0.12);          // 边长小于 12cm 的体素会被过滤掉，减少点云数量
            auto centroids = semantic_mapping->export_instance_centroids(0, debug);
            auto annotations = semantic_mapping->export_instance_annotations(0);
            Visualization::render_semantic_map(global_pcd, centroids, annotations, viz, world_frame);
        }

        auto t_visualize_end = std::chrono::steady_clock::now();
        auto t_total_end = std::chrono::steady_clock::now();

        if(print_timing) {
            ROS_INFO(
                "[OnlineMapping Timing] seq=%d | pose %.2f ms | image %.2f ms | label %.2f ms | integrate %.2f ms | visualize %.2f ms | total %.2f ms | raw_det %d | removed %d | used %lu",
                seq_id,
                timeMs(t_pose_start, t_pose_end),
                timeMs(t_image_start, t_image_end),
                timeMs(t_label_start, t_label_end),
                timeMs(t_integrate_start, t_integrate_end),
                timeMs(t_visualize_start, t_visualize_end),
                timeMs(t_total_start, t_total_end),
                raw_detection_num,
                removed_detection_num,
                detections.size()
            );
        }

        seq_id++;
    }

private:
    fmfusion::Config* global_config;
    fmfusion::SemanticMapping* semantic_mapping;
    Visualization::Visualizer viz;

    typedef message_filters::sync_policies::ApproximateTime<sensor_msgs::Image, sensor_msgs::Image, sensor_msgs::Image, nav_msgs::Odometry> SyncPolicy;
    typedef message_filters::Synchronizer<SyncPolicy> Synchronizer;
    std::shared_ptr<Synchronizer> sync_;

    std::shared_ptr<message_filters::Subscriber<sensor_msgs::Image>> rgb_sub_;
    std::shared_ptr<message_filters::Subscriber<sensor_msgs::Image>> depth_sub_;
    std::shared_ptr<message_filters::Subscriber<sensor_msgs::Image>> mask_sub_;
    std::shared_ptr<message_filters::Subscriber<nav_msgs::Odometry>> odom_sub_;
    ros::Subscriber label_sub_raw_;

    std::string latest_label_json_;
    bool has_latest_label_ = false;

    std::string LOCAL_AGENT;
    std::string world_frame;
    int o3d_verbose_level;
    bool debug;
    bool print_timing;
    int seq_id;
};

int main(int argc, char** argv)
{
    ros::init(argc, argv, "OnlineMappingNode");
    ros::NodeHandle nh;
    ros::NodeHandle nh_private("~");

    OnlineMappingSys sys(nh, nh_private);

    ros::spin();
    return 0;
}