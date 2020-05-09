
virtual Func() const=0
后面加个const 表明该函数不会改名成员函数的值！该函数可以被常量对象访问(const)。
注意 加了const 与不加const的函数是两个不同的函数！

virtual void print() const = 0;
（1）=0说明它是纯虚函数
（2）const表明不能修改其数据成员
 
自己记录一下：const   和   =0   没有关系，要分开理解   
  成员函数后面用   const   修饰，通俗的理解就是在这个函数内不能修改类的成员变量，除非那个成员变量是   mutable   的   
    
  =0表示这个成员函数是纯虚函数，也就是它可以没有定义，只有接口，由它的继承类具体定义它的行为，当然，你也可以给它定义缺省的函数体   
  一个类里如果包含   ＝0   的纯虚函数，那么

/*
 * 1.运行openpose得到关键点
 * 2.遍历结果,判断跌倒状态,检测到有人跌倒就返回
 */
int fallDet(const cv::Mat& img, actionResult& actionResult, float thresh, int gpuid)
{
    if (!img.data) {
        printf("[ERROR] read image error in [fallDet]!\n");
        return -1;
    }

    //debug
//    frameNum++;		//记录全局帧数
//    debugCnt = 0;	//debugCnt清0
    //debug

    actionResult.debug_img = img.clone();
    actionResult.fall_alarm = false;

    std::vector<std::vector<Posepoint>> bpoints;
    std::vector<std::vector<Posepoint>> hpoints;
    if(OPNEW){
        get_openpose_result_bdyonly(img, bpoints, gpuid);
    }else{
        get_openpose_result(img, bpoints, hpoints, gpuid);
    }
    if (bpoints.empty()) {
        printf("[INFO] no people detect!\n");
        return 0;
    }

    int personid = 0;
    for(auto &person : bpoints){
        personid++;
        //debug
        skeleton_draw(actionResult.debug_img, person);
        //debug
        cv::Mat img1 = img.clone();
        int res = falldownCheck(img1, person, actionResult, personid, gpuid);
//        int res = falldownCls(img, person, actionResult, personid, gpuid);       //直接分类
//        debugCnt++;
//        int res = falldownSampler(img, person, actionResult, personid, gpuid);   //制作训练样本
        if(res==1){
            actionResult.fall_alarm = true;
            printf("[ALARM] It seems like someone fall down!\n");
            cv::putText(actionResult.debug_img, "ALARM", cv::Point(actionResult.debug_img.cols-110, 30), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(34,34,178), 4);
            return 1;
        }
    }

    return 0;
}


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
/**************************画图************************/
int skeleton_draw(cv::Mat& img, std::vector<Posepoint>& bpoints)
{
    int line_width = 5;

    //头部
    if ( (bpoints[0].pt != cv::Point2f(0,0)) && (bpoints[1].pt != cv::Point2f(0,0)) )
        line(img, bpoints[0].pt, bpoints[1].pt, cv::Scalar(34, 34, 178), line_width);
    if ( (bpoints[0].pt != cv::Point2f(0,0)) && (bpoints[15].pt != cv::Point2f(0,0)) )
        line(img, bpoints[0].pt, bpoints[15].pt, cv::Scalar(21, 85, 186), line_width);
    if ( (bpoints[15].pt != cv::Point2f(0,0)) && (bpoints[17].pt != cv::Point2f(0,0)) )
        line(img, bpoints[15].pt, bpoints[17].pt, cv::Scalar(254, 50, 153), line_width);
    if ( (bpoints[0].pt != cv::Point2f(0,0)) && (bpoints[16].pt != cv::Point2f(0,0)) )
        line(img, bpoints[0].pt, bpoints[16].pt, cv::Scalar(226, 43, 128), line_width);
    if ( (bpoints[16].pt != cv::Point2f(0,0)) && (bpoints[18].pt != cv::Point2f(0,0)) )
        line(img, bpoints[16].pt, bpoints[18].pt, cv::Scalar(211, 0, 148), line_width);

    //躯干
    if ( (bpoints[1].pt != cv::Point2f(0,0)) && (bpoints[8].pt != cv::Point2f(0,0)) )
        line(img, bpoints[1].pt, bpoints[8].pt, cv::Scalar(42, 42, 165), line_width);

    //右臂
    if ( (bpoints[1].pt != cv::Point2f(0,0)) && (bpoints[2].pt != cv::Point2f(0,0)) )
        line(img, bpoints[1].pt, bpoints[2].pt, cv::Scalar(30, 105, 210), line_width);
    if ( (bpoints[2].pt != cv::Point2f(0,0)) && (bpoints[3].pt != cv::Point2f(0,0)) )
        line(img, bpoints[2].pt, bpoints[3].pt, cv::Scalar(12, 149, 205), line_width);
    if ( (bpoints[3].pt != cv::Point2f(0,0)) && (bpoints[4].pt != cv::Point2f(0,0)) )
        line(img, bpoints[3].pt, bpoints[4].pt, cv::Scalar(130, 221, 238), line_width);

    //左臂
    if ( (bpoints[1].pt != cv::Point2f(0,0)) && (bpoints[5].pt != cv::Point2f(0,0)) )
        line(img, bpoints[1].pt, bpoints[5].pt, cv::Scalar(144, 238, 144), line_width);
    if ( (bpoints[5].pt != cv::Point2f(0,0)) && (bpoints[6].pt != cv::Point2f(0,0)) )
        line(img, bpoints[5].pt, bpoints[6].pt, cv::Scalar(124, 205, 124), line_width);
    if ( (bpoints[6].pt != cv::Point2f(0,0)) && (bpoints[7].pt != cv::Point2f(0,0)) )
        line(img, bpoints[6].pt, bpoints[7].pt, cv::Scalar(102, 205, 0), line_width);

    //右腿
    if ( (bpoints[8].pt != cv::Point2f(0,0)) && (bpoints[9].pt != cv::Point2f(0,0)) )
        line(img, bpoints[8].pt, bpoints[9].pt, cv::Scalar(124, 205, 124), line_width);
    if ( (bpoints[9].pt != cv::Point2f(0,0)) && (bpoints[10].pt != cv::Point2f(0,0)) )
        line(img, bpoints[9].pt, bpoints[10].pt, cv::Scalar(0, 205, 102), line_width);
    if ( (bpoints[10].pt != cv::Point2f(0,0)) && (bpoints[11].pt != cv::Point2f(0,0)) )
        line(img, bpoints[10].pt, bpoints[11].pt, cv::Scalar(205, 205, 121), line_width);

    //左腿
    if ( (bpoints[8].pt != cv::Point2f(0,0)) && (bpoints[12].pt != cv::Point2f(0,0)) )
        line(img, bpoints[8].pt, bpoints[12].pt, cv::Scalar(255, 144, 30), line_width);
    if ( (bpoints[12].pt != cv::Point2f(0,0)) && (bpoints[13].pt != cv::Point2f(0,0)) )
        line(img, bpoints[12].pt, bpoints[13].pt, cv::Scalar(225, 105, 65), line_width);
    if ( (bpoints[13].pt != cv::Point2f(0,0)) && (bpoints[14].pt != cv::Point2f(0,0)) )
        line(img, bpoints[13].pt, bpoints[14].pt, cv::Scalar(205, 0, 0), line_width);

    //右脚
    if ( (bpoints[11].pt != cv::Point2f(0,0)) && (bpoints[24].pt != cv::Point2f(0,0)) )
        line(img, bpoints[11].pt, bpoints[24].pt, cv::Scalar(255, 245, 152), line_width);
    if ( (bpoints[11].pt != cv::Point2f(0,0)) && (bpoints[22].pt != cv::Point2f(0,0)) )
        line(img, bpoints[11].pt, bpoints[22].pt, cv::Scalar(255, 245, 152), line_width);
    if ( (bpoints[22].pt != cv::Point2f(0,0)) && (bpoints[23].pt != cv::Point2f(0,0)) )
        line(img, bpoints[22].pt, bpoints[23].pt, cv::Scalar(255, 245, 152), line_width);

    //左脚
    if ( (bpoints[14].pt != cv::Point2f(0,0)) && (bpoints[21].pt != cv::Point2f(0,0)) )
        line(img, bpoints[14].pt, bpoints[21].pt, cv::Scalar(238, 0, 0), line_width);
    if ( (bpoints[14].pt != cv::Point2f(0,0)) && (bpoints[19].pt != cv::Point2f(0,0)) )
        line(img, bpoints[14].pt, bpoints[19].pt, cv::Scalar(238, 0, 0), line_width);
    if ( (bpoints[19].pt != cv::Point2f(0,0)) && (bpoints[20].pt != cv::Point2f(0,0)) )
        line(img, bpoints[19].pt, bpoints[20].pt, cv::Scalar(238, 0, 0), line_width);

    return 0;
}

/*
 * 跌倒判断
 * 全身重心低于下半身重心
 * 脊柱与地面夹角<30
 *
 */
int falldownCheck(cv::Mat& img, std::vector<Posepoint>& bpts, actionResult& actionResult, int personid, int gpuid)
{
    std::vector<std::pair<int,cv::Point2f>> ptsPair;
    calPtsNum(bpts, ptsPair);
    //关键点太少直接返回
    if ((ptsPair[0].first<=8)||(ptsPair[1].first<=4)||(ptsPair[2].first<=4)){
        printf("[INFO] keypoints of person %d are too little!\n", personid);
        return 0;
    }

    //计算人体边界框
    cv::Rect brect;
    get_body_rect(bpts, brect);
    float ratio_hw = float(brect.height)/float((brect.width));
//    printf("ratio:%.2f\n",ratio_hw);src/ccbSH.cpp
    //忽略小目标
    if ((brect.width<32) || (brect.height<32)){
        printf("[INFO] the rectangle of object is too small, pass!\n");
        return 0;
    }
    //高宽比>3认为是正常行人,直接返回
    //这里可能会漏掉一些垂直图像方向跌倒的样本
    if (ratio_hw>3){
        printf("[INFO] ratio_hw>3, pass!\n");
        return 0;
    }

    //计算全身中心点与下半身重心点的y坐标距离
    float eps = 1e-5;
    float gapy = ptsPair[2].second.y - ptsPair[0].second.y;

    //计算脊柱与地面的角度[-90,90]
    cv::Point2f neck        = bpts[1].pt;
    cv::Point2f pelvis      = bpts[8].pt;
    float theta_spine = 100.0f;
    if ((pelvis!=cv::Point2f(0,0)) && (neck!=cv::Point2f(0,0))) {
        theta_spine = float(atanf((pelvis.y-neck.y)/fabsf(neck.x-pelvis.x+eps)) * 180/PI);
    }
    cv::Point2f lshoulder   = bpts[5].pt;
    cv::Point2f rshoulder   = bpts[2].pt;
    cv::Point2f lhip        = bpts[12].pt;
    cv::Point2f rhip        = bpts[9].pt;
    float theta_spine2 = 100.0f;
    if ( (lshoulder!=cv::Point2f(0,0)) && (rshoulder!=cv::Point2f(0,0) )
          && (lhip!=cv::Point2f(0,0)) && (rhip!=cv::Point2f(0,0)) ) {
        theta_spine2 = float(atanf((lhip.y+rhip.y-lshoulder.y-rshoulder.y)/fabsf(lshoulder.x+rshoulder.x-lhip.x-rhip.x+eps)) * 180/PI);
    }

    //修正人体框
    cv::Rect rect;
    rect.x = std::max(int(brect.x - brect.width*0.1), 0);
    rect.y = std::max(int(brect.y - brect.height*0.1), 0);
    rect.height = std::min(int(brect.height * 1.2), img.rows-rect.y);
    rect.width = std::min(int(brect.width * 1.2), img.cols-rect.x);
    //截取人体图像->分类
    cv::Mat patch = img(rect);
    getSquareImg(patch);

    //debug
    //    printf("[person %d] θspine:%.0f°, θspine2:%.0f°, gapy:%.0f\n", personid, theta_spine, theta_spine2, gapy);
//    printf("upper pts:%d,lower pts:%d\n",ptsPair[1].first,ptsPair[2].first);
    cv::rectangle(actionResult.debug_img, rect, cv::Scalar(0,255,0), 2);
    //debug


    /*跌倒判断*/
    //全身重心低于下半身重心,并且能看到一点肩膀,直接判为摔倒
    //这里可以挑选出一些明显的跌倒样本,但对于人站在摄像头下方的场景可能有误检,pose的误检也可能导致误检,比如一个人身上的点连到了另一个人身上
    if ((gapy<=0) && ((bpts[1].pt!=cv::Point2f(0,0))||(bpts[2].pt!=cv::Point2f(0,0))||(bpts[5].pt!=cv::Point2f(0,0)))){
        printf("[INFO] fullcentroid <= lowercentroid!\n");
        if ((brect.width>=32) && (brect.height>=32)){       //小目标不判断
            cv::rectangle(actionResult.debug_img, rect, cv::Scalar(0,0,255), 2);
            cv::circle(actionResult.debug_img, ptsPair[0].second, 2, CV_RGB(255,255,0), 6);
            cv::circle(actionResult.debug_img, ptsPair[2].second, 2, CV_RGB(255,255,255), 6);
            return 1;
        }
    }
    //高宽比<thresh(0.6),直接判为摔倒
    //这里可以挑选出一些明显的跌倒样本,但也可能有少量误检
    else if (ratio_hw<0.6){
        printf("[INFO] ratio_hw<0.6!\n");
        if ((brect.width>=32) && (brect.height>=32)){       //小目标不判断
            cv::rectangle(actionResult.debug_img, rect, cv::Scalar(0,0,255), 2);
            return 1;
        }
    }
    //脊柱与地面夹角<30
//    else if((theta_spine<30) || (theta_spine2<30)){
//        printf("[INFO] θspine < 30°!\n");
//        if ((brect.width>=32) && (brect.height>=32)){
//            cv::rectangle(actionResult.debug_img, brect, cv::Scalar(0,0,255), 2);
////            skeleton_draw(actionResult.debug_img, bpts);
//
//            //截取难分样本
//            cv::Mat patch = actionResult.debug_img(brect);
////            std::random_device rd;
////            std::string sv_dir = "/data_1/niuyin/work/clion2018/5ccb/ccblib2/results/1/";
////            std::string sv_name = sv_dir + std::to_string(rd()) + ".jpg";
////            cv::imwrite(sv_name,patch);
//            //截取难分样本
//            int clsid = get_fallclassify_result(patch, gpuid);
//            printf("cls:%d\n",clsid);
////            if(clsid){
////                printf("[ALARM] fall clsid=1!\n");
////                cv::putText(patch, std::to_string(clsid), cv::Point(patch.cols-30, 30), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(34,34,178), 2);
////                cv::imshow("fall",patch);
////                cv::waitKey(0);
////                return 1;
////            }
//        }
//    }
    //其他情况使用分类模型判断
    else{
//        cv::imshow("test",patch);
//        cv::waitKey(0);
        int clsid = get_fallclassify_result(patch, gpuid);
        if(clsid){
            cv::rectangle(actionResult.debug_img, rect, cv::Scalar(0,0,255), 2);
            cv::putText(actionResult.debug_img, "CLS=1", cv::Point(rect.x+5, rect.y+15), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(34,34,178), 2);
            printf("[INFO] fallcls=1!\n");
            return 1;
        }
    }
    return 0;
}

int get_body_rect(std::vector<Posepoint>& bpts, cv::Rect& brect) {
    int min_x = 100000, max_x = 0, min_y = 100000, max_y = 0;
    for(auto pt : bpts){
        if(pt.score > 0){
            if(min_x>pt.pt.x)
                min_x = int(pt.pt.x);
            if(min_y>pt.pt.y)
                min_y = int(pt.pt.y);
            if(max_x<pt.pt.x)
                max_x = int(pt.pt.x);
            if(max_y<pt.pt.y)
                max_y = int(pt.pt.y);
        }
    }
    if((max_x<=min_x) || (max_y<=min_y)){
        return -1;
    }
    brect.x = std::max(0,min_x);
    brect.y = std::max(0,min_y);
    brect.width = max_x-min_x;
    brect.height = max_y-min_y;
    return 0;
}
void getSquareImg(cv::Mat& patch){
    int new_w = 0;
    int new_h = 0;
    if (((float) 128 / patch.cols) < ((float) 128 / patch.rows)) {
        new_w = 128;
        new_h = (patch.rows * 128) / patch.cols;
    } else {
        new_h = 128;
        new_w = (patch.cols * 128) / patch.rows;
    }//把输入图片的长边变成128，等比例缩放
    cv::resize(patch, patch, cv::Size(new_w, new_h),CV_INTER_LINEAR);

    int top0 = int((128 - new_h) * 0.5f);
    int left0 = int((128 - new_w) * 0.5f);		//bug：如果输入图片的长或宽为奇数，将不是方形，影响回归框在原图上的映射精度
    int bottom0 = int((128 - new_h) * 0.5f);
    int right0 = int((128 - new_w) * 0.5f);
    if ((top0+new_h+bottom0-left0-new_w-right0)<0) bottom0=bottom0+1;
    if ((top0+new_h+bottom0-left0-new_w-right0)>0) right0=right0+1;
    cv::copyMakeBorder(patch, patch, top0, bottom0, left0, right0, cv::BORDER_CONSTANT, cv::Scalar(0.5f));
 }


