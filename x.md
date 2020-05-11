#########openpose.hpp
#pragma once
#ifndef PROJECT_BODY_KEYPOINTS_H
#define PROJECT_BODY_KEYPOINTS_H
#include <iostream>
#include <memory>
#include <opencv2/opencv.hpp>
#include"common_struct.h"

class Bodypoints {
public:
	Bodypoints(int gpu_id);
    int run_openpose(const cv::Mat& img);
    std::vector<std::vector<Posepoint>> get_body_points();
    std::vector<std::vector<Posepoint>> get_hand_points();

private:
    int fea_channels_;
    void* opWrapper;
    std::vector<std::vector<Posepoint>> body_pts;
    std::vector<std::vector<Posepoint>> hand_pts;

    void saveBodypoints(const std::shared_ptr<std::vector<float>>& datumsVoidPtr);
    void saveHandpoints(const std::shared_ptr<std::vector<float>>& datumsVoidPtr);
};


class Bodypoints_only {
public:
    Bodypoints_only(int gpu_id);
    int run_openpose(const cv::Mat& img);
    std::vector<std::vector<Posepoint>> get_body_points();

private:
    int fea_channels_;
    void* opWrapper;
    std::vector<std::vector<Posepoint>> body_pts;

    void saveBodypoints(const std::shared_ptr<std::vector<float>>& datumsVoidPtr);
};


#endif



#ifndef OPENPOSE_C
#define OPENPOSE_C

#include <algorithm>
#include <iosfwd>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <functional>
#include <caffe/caffe.hpp>
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include "common_struct.h"

struct BlobData{
    int count;
    float* list;
    int num;
    int channels;
    int height;
    int width;
    int capacity_count;		// * sizeof(float)
};

class OpenposeBdy {
public:
    explicit OpenposeBdy(int gpu_id);
    OpenposeBdy(const OpenposeBdy &)=delete;

    int inference(const cv::Mat& frame, int gpuid);
    void postprocess(std::vector<float>& poseKeypoints, std::vector<int>& keypointShape);
    void get_body_points(std::vector<float>& poseKeypoints, std::vector<int>& keypointShape, std::vector<std::vector<Posepoint>>& bpoints);

    void renderPoseKeypointsCpu(cv::Mat& frame, const std::vector<float>& poseKeypoints, std::vector<int>& keyshape, bool blendOriginalFrame = true);


private:
    BlobData* createBlob_local(int num, int channels, int height, int width);
    BlobData* createEmptyBlobData();
    void releaseBlob_local(BlobData** blob);

    void setGPU(int gpu_id);
    cv::Mat getImage(const cv::Mat& im, int mdlwidth = 656, int mdlheight = 368, float* scale = nullptr);
    void nms(BlobData* bottom_blob, BlobData* top_blob, float threshold);
    void connectBodyPartsCpu(std::vector<float>& poseKeypoints, std::vector<int>& keypointShape, int interMinAboveThreshold=9,
                             float interThreshold=0.05, int minSubsetCnt=3, float minSubsetScore=0.4, float scaleFactor=1);

    void renderKeypointsCpu(cv::Mat& frame, const std::vector<float>& keypoints, std::vector<int> keyshape, float thicknessCircleRatio, float thicknessLineRatioWRTCircle, float threshold=0.05);

    boost::shared_ptr<caffe::Net<float>> Net_;
    const unsigned int pose_max_people = 96;
    int mdlPoints;
    int mdlchannels;
    int mdlwidth;
    int mdlheight;
    float scale;
    BlobData* peaks;
    BlobData* heatmap;
};


#endif

##vAccb.hpp
/*
 * 上海建行落地场景
 */
#ifndef PROJECT_VACCB_H
#define PROJECT_VACCB_H
#include "common_struct.h"
#include "mtcnn.hpp"
#include "face_re_id.hpp"
#include "yolov3.h"
#include "darknet.h"
#include "openpose.hpp"
#include "openposeC.hpp"
#include "trackDaSiam.h"
#include "classify.hpp"

/*输出结果结构体*/
struct actionResult{
    cv::Mat debug_img;                  //调试图像
    int frame_num;                      //视频帧号

    bool fall_alarm = false;            //人员跌倒告警

    bool manager_out = false;           //柜员是否离开
    bool moneyleft = false;             //是否出现钱款
    bool sealleft = false;              //是否出现印章
    bool src_nonlock = false;           //电脑是否锁屏
    bool outofcounter_alarm = false;    //离柜告警

    bool hands_on_safe = false;         //是否在操作保险柜
    bool multi_people = false;          //是否多人状态
    bool back_to_back = false;          //是否背对背
    bool cashsupp_alarm = false;        //加钞告警

    bool playcellphone_alarm = false;   //玩手机告警

    std::vector<int> blkshoes;          //1代表黑鞋,0代表非黑鞋
    bool findlobbymanager = false;      //检测到大堂经理
    bool findshoes = false;             //检测到双脚
    bool shoes_alarm = false;           //非黑鞋报警

    bool manager_in = false;            //柜员状态
    bool customer_in = false;           //客户状态
    bool handsup = false;               //是否举手示意
    bool handrelay_alarm = false;       //双手接递告警

    std::vector<std::pair<int,int>> hand_dir;       //双手手指指向
};



/*模型初始化函数*/
void init_models(int ngpus, bool opnew=true);       //opnew默认为true,如果为false则使用原始的第三方库

/*模型推理函数*/
int get_yolo_result(const cv::Mat& img, std::vector<std::pair<cv::Rect, det_class>>& out, float thresh, int gpu_id);
int get_yolo_result_patch(const cv::Mat& img, cv::Rect& detect_loc, std::vector<std::pair<cv::Rect, det_class>>& out, float thresh, int gpu_id);
int get_classify_result(const cv::Mat& img, int gpu_id);
int get_fallclassify_result(const cv::Mat& img, int gpu_id);
int get_openpose_result(const cv::Mat& img, std::vector<std::vector<Posepoint>>& bpoints, std::vector<std::vector<Posepoint>>& hpoints, int gpu_id);
int get_openpose_result_bdyonly(const cv::Mat& img, std::vector<std::vector<Posepoint>>& bpoints, int gpu_id);
int get_openpose_result_patch(const cv::Mat& img, std::vector<std::vector<Posepoint>>& bpoints, std::vector<std::vector<Posepoint>>& hpoints, Locpoint& certain_loc, int gpu_id);
int get_openpose_result_bdyonly_patch(const cv::Mat& img, std::vector<std::vector<Posepoint>>& bpoints, Locpoint& certain_loc, int gpu_id);

/*中间层算法函数*/
/*人员跌倒*/
int fallDet(const cv::Mat& img, actionResult& actionResult, float thresh, int gpuid=0);
/*离柜安全,印章钱款显示器*/
int outofCounter(const cv::Mat& img, actionResult& actionResult, Locpoint& work_loc, float thresh, int gpuid=0);
/*双人加钞*/
int cashSuppSafety(const cv::Mat& img, actionResult& actionResult, Locpoint& safe_loc, float thresh, int gpuid=0);
/*玩手机检测*/
int playCellphone(const cv::Mat& img, actionResult& actionResult, Locpoint& customer_loc, Locpoint& work_loc, float thresh, int gpuid=0);
/*员工着装,黑鞋识别*/
int staffShoestype(const cv::Mat& img, actionResult& actionResult, float thresh, int gpuid=0);
/*举手示意*/
int managerHandsup(const cv::Mat& img,
                   actionResult& actionResult,
                   Locpoint& manager_pose_loc,
                   Locpoint& manager_loc,
                   Locpoint& customer_loc, float thresh, int gpuid=0);
/*双手接递*/
int managerHandRelay(const cv::Mat& img,
                     actionResult& actionResult,
                     Locpoint& manager_pose_loc,
                     Locpoint& manager_loc,
                     Locpoint& customer_loc,
                     PolyLocpoint& desk_loc, float thresh, int gpuid=0);
/*atm滞留时间*/
int atmStayTime(const cv::Mat& preframe, const cv::Mat& frame, Locpoint& stay_loc, Locpoint& door_loc, stayTimeResult& atm_result, float thresh_people, float thresh_door=0.3);

/*其他*/
int skeleton_draw(cv::Mat& img, std::vector<Posepoint>& bpoints);
void init_dasiamrpn(DAsiamTrackPtr* track_handle);
int show_track_result(std::string& video_path, const std::vector<trackFormat>& trackinfos);

#endif

//bdy_hnd
int get_openpose_result(const cv::Mat& img, std::vector<std::vector<Posepoint>>& bpoints,
                        std::vector<std::vector<Posepoint>>& hpoints, int gpu_id)
{
    if (!img.data) {
        printf("[ERROR] read image error in [get_openpose_result]!\n");
        return -1;
    }
    if(gpu_id==0) {
        printf("openpose run on gpu0.\n");
        body_pts->run_openpose(img);
        bpoints.clear();
        hpoints.clear();
        bpoints = body_pts->get_body_points();
        hpoints = body_pts->get_hand_points();
    }
    if(gpu_id==1) {
        printf("openpose run on gpu1.\n");
        body_pts2->run_openpose(img);
        bpoints.clear();
        hpoints.clear();
        bpoints = body_pts2->get_body_points();
        hpoints = body_pts2->get_hand_points();
    }
    printf("openpose run done.\n");
    return 0;
}

//bdy_only
int get_openpose_result_bdyonly(const cv::Mat& img, std::vector<std::vector<Posepoint>>& bpoints, int gpu_id)
{
    if (!img.data) {
        printf("[ERROR] read image error in [get_openpose_result_bdyonly]!\n");
        return -1;
    }
    std::vector<float> keypoints;
    std::vector<int> shape;
    if(gpu_id==0) {
        printf("openpose run on gpu0.\n");
        body_pts_only->inference(img, gpu_id);
        body_pts_only->postprocess(keypoints, shape);          //得到keypoints,shape
        body_pts_only->get_body_points(keypoints, shape, bpoints);
    }
    if(gpu_id==1) {
        printf("openpose run on gpu1.\n");
        body_pts_only2->inference(img, gpu_id);
        body_pts_only2->postprocess(keypoints, shape);
        body_pts_only2->get_body_points(keypoints, shape, bpoints);
    }
    printf("openpose run done.\n");
    return 0;
}

//GPU1
static Bodypoints* body_pts;
static OpenposeBdy* body_pts_only;
static yoloDetector* obj;
static Classify* cls;
static fallClassify* fallcls;
//static trackObj* tracker;



