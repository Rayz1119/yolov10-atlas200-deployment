#include <acl/acl.h>
#include <opencv2/opencv.hpp>

#include <iostream>
#include <string>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <errno.h>

constexpr int kDeviceId = 0;
constexpr int kModelW = 640;
constexpr int kModelH = 640;
constexpr float kConfThresh = 0.25f;      // 置信度阈值，可提高至0.5减少误检
const char* kModelPath = "/root/cann-yolo26-atlas-main/best.om";
const int kCameraId = 0;
const std::string kRtspUrl = "rtsp://localhost:8554/detect_result";

// COCO 80 类名称（索引0为person）
const std::vector<std::string> kCocoClasses = {
    "person"
};

void CheckAcl(const std::string& msg, aclError ret) {
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(msg + " failed: " + std::to_string(ret));
    }
}

int main() {
    aclrtContext ctx = nullptr;
    aclrtStream stream = nullptr;
    uint32_t modelId = 0;
    aclmdlDesc* modelDesc = nullptr;
    aclmdlDataset* inputDataset = nullptr;
    aclmdlDataset* outputDataset = nullptr;
    void* inputDev = nullptr;
    void* outputDev = nullptr;
    void* outputHost = nullptr;
    cv::VideoCapture cap;
    FILE* ffmpegPipe = nullptr;

    try {
        // ---------- 1. ACL 初始化 ----------
        CheckAcl("aclInit", aclInit(nullptr));
        CheckAcl("aclrtSetDevice", aclrtSetDevice(kDeviceId));
        CheckAcl("aclrtCreateContext", aclrtCreateContext(&ctx, kDeviceId));
        CheckAcl("aclrtCreateStream", aclrtCreateStream(&stream));

        // ---------- 2. 加载模型 ----------
        CheckAcl("aclmdlLoadFromFile", aclmdlLoadFromFile(kModelPath, &modelId));
        modelDesc = aclmdlCreateDesc();
        CheckAcl("aclmdlGetDesc", aclmdlGetDesc(modelDesc, modelId));

        size_t inputSize = aclmdlGetInputSizeByIndex(modelDesc, 0);
        size_t outputSize = aclmdlGetOutputSizeByIndex(modelDesc, 0);
        CheckAcl("aclrtMalloc input", aclrtMalloc(&inputDev, inputSize, ACL_MEM_MALLOC_NORMAL_ONLY));
        CheckAcl("aclrtMalloc output", aclrtMalloc(&outputDev, outputSize, ACL_MEM_MALLOC_NORMAL_ONLY));
        CheckAcl("aclrtMallocHost", aclrtMallocHost(&outputHost, outputSize));

        inputDataset = aclmdlCreateDataset();
        outputDataset = aclmdlCreateDataset();
        aclmdlAddDatasetBuffer(inputDataset, aclCreateDataBuffer(inputDev, inputSize));
        aclmdlAddDatasetBuffer(outputDataset, aclCreateDataBuffer(outputDev, outputSize));

        // ---------- 3. 打开摄像头 ----------
        std::cout << "Opening camera " << kCameraId << " ..." << std::endl;
        cap.open(kCameraId, cv::CAP_V4L2);
        if (!cap.isOpened()) {
            throw std::runtime_error("Cannot open camera " + std::to_string(kCameraId));
        }
        cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
        // 可选：提高分辨率以获得更清晰的画面（需摄像头支持，且会增加编码和推理压力）
        // cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
        // cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
        // cap.set(cv::CAP_PROP_FPS, 25);

        int frameW = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        int frameH = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
        double fps = cap.get(cv::CAP_PROP_FPS);
        if (frameW <= 0 || frameH <= 0) {
            frameW = 640; frameH = 480;
            std::cout << "Using default resolution 640x480" << std::endl;
        }
        if (fps <= 0) fps = 30.0;
        std::cout << "Camera opened: " << frameW << "x" << frameH << " @ " << fps << " fps" << std::endl;

        // ---------- 4. 启动 ffmpeg 高画质低延迟推流 ----------
        std::string ffmpegCmd =
            "ffmpeg -y -f rawvideo -pix_fmt bgr24 "
            "-s " + std::to_string(frameW) + "x" + std::to_string(frameH) +
            " -r " + std::to_string(static_cast<int>(fps)) +
            " -i - -c:v libx264 -preset veryfast -tune zerolatency "
            "-crf 18 -b:v 4000k -maxrate 6000k -bufsize 8000k "
            "-g 2 -rc-lookahead 0 -flags +low_delay "
            "-x264-params \"no-deblock=0:bframes=0:ref=2\" "
            "-f rtsp " + kRtspUrl + " 2> /tmp/ffmpeg.log";
        std::cout << "FFmpeg command: " << ffmpegCmd << std::endl;
        ffmpegPipe = popen(ffmpegCmd.c_str(), "w");
        if (!ffmpegPipe) {
            std::cerr << "popen failed: " << strerror(errno) << std::endl;
        } else {
            std::cout << "RTSP stream started: " << kRtspUrl << std::endl;
            setvbuf(ffmpegPipe, nullptr, _IONBF, 0);
        }

        // ---------- 5. 预处理缓冲区 ----------
        cv::Mat frame, resized, rgb;
        std::vector<float> inputData(kModelW * kModelH * 3);

        int frameCount = 0;
        while (cap.read(frame)) {
            if (frame.empty()) continue;

            // ---- 预处理（CPU resize+颜色转换）----
            cv::resize(frame, resized, cv::Size(kModelW, kModelH));
            cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
            rgb.convertTo(rgb, CV_32FC3, 1.0 / 255.0);
            // 转为 NCHW 格式
            int idx = 0;
            for (int c = 0; c < 3; ++c)
                for (int h = 0; h < kModelH; ++h)
                    for (int w = 0; w < kModelW; ++w)
                        inputData[idx++] = rgb.at<cv::Vec3f>(h, w)[c];

            // ---- 异步拷贝到设备 + 异步推理 + 异步拷回主机 ----
            CheckAcl("memcpyH2D", aclrtMemcpyAsync(inputDev, inputSize, inputData.data(),
                                                   inputSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));
            CheckAcl("aclmdlExecute", aclmdlExecuteAsync(modelId, inputDataset, outputDataset, stream));
            CheckAcl("memcpyD2H", aclrtMemcpyAsync(outputHost, outputSize, outputDev,
                                                   outputSize, ACL_MEMCPY_DEVICE_TO_HOST, stream));
            CheckAcl("synchronize", aclrtSynchronizeStream(stream));

            // ---- 解析输出 [1,300,6] ---- 
            const float* out = reinterpret_cast<const float*>(outputHost);
            int numAnchors = 300;
            std::vector<cv::Rect> boxes;
            std::vector<float> confidences;
            std::vector<int> classIds;

            for (int i = 0; i < numAnchors; ++i) {
                const float* p = out + i * 6;
                float conf = p[4];
                if (conf < kConfThresh) continue;
                int cls = static_cast<int>(p[5]);

                // 可选：只检测 person (class_id 通常为 0)
                // if (cls != 0) continue;

                // 模型坐标（0~640）映射到原始图像尺寸
                float x1 = p[0] / kModelW * frameW;
                float y1 = p[1] / kModelH * frameH;
                float x2 = p[2] / kModelW * frameW;
                float y2 = p[3] / kModelH * frameH;
                x1 = std::max(0.0f, std::min(x1, (float)frameW));
                y1 = std::max(0.0f, std::min(y1, (float)frameH));
                x2 = std::max(0.0f, std::min(x2, (float)frameW));
                y2 = std::max(0.0f, std::min(y2, (float)frameH));
                if (x2 <= x1 || y2 <= y1) continue;

                boxes.emplace_back(static_cast<int>(x1), static_cast<int>(y1),
                                   static_cast<int>(x2 - x1), static_cast<int>(y2 - y1));
                confidences.push_back(conf);
                classIds.push_back(cls);
            }

            // NMS
            std::vector<int> keep;
            cv::dnn::NMSBoxes(boxes, confidences, kConfThresh, 0.45f, keep);

            // ---- 绘制检测框（使用类别名称）----
            for (int idx : keep) {
                int clsId = classIds[idx];
                std::string label;
                if (clsId >= 0 && clsId < (int)kCocoClasses.size())
                    label = kCocoClasses[clsId];
                else
                    label = std::to_string(clsId);
                label += ":" + std::to_string(confidences[idx]).substr(0,4);

                cv::rectangle(frame, boxes[idx], cv::Scalar(0, 255, 0), 2);
                cv::putText(frame, label, cv::Point(boxes[idx].x, boxes[idx].y - 5),
                            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
            }

            // ---- 推流到 RTSP（写入管道）----
            if (ffmpegPipe) {
                size_t toWrite = frame.total() * frame.elemSize();
                size_t written = fwrite(frame.data, 1, toWrite, ffmpegPipe);
                if (written != toWrite) {
                    std::cerr << "fwrite error (wrote " << written << " of " << toWrite << ")" << std::endl;
                    pclose(ffmpegPipe);
                    ffmpegPipe = nullptr;
                } else {
                    fflush(ffmpegPipe);
                }
            }

            // 每30帧打印一次统计
            if (frameCount % 30 == 0) {
                std::cout << "Frame " << frameCount << ", detections: " << keep.size() << std::endl;
            }
            ++frameCount;
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
    }

    // ---------- 清理资源 ----------
    if (ffmpegPipe) pclose(ffmpegPipe);
    if (cap.isOpened()) cap.release();
    if (outputHost) aclrtFreeHost(outputHost);
    if (outputDev) aclrtFree(outputDev);
    if (inputDev) aclrtFree(inputDev);
    if (inputDataset) aclmdlDestroyDataset(inputDataset);
    if (outputDataset) aclmdlDestroyDataset(outputDataset);
    if (modelDesc) aclmdlDestroyDesc(modelDesc);
    if (modelId != 0) aclmdlUnload(modelId);
    if (stream) aclrtDestroyStream(stream);
    if (ctx) aclrtDestroyContext(ctx);
    aclrtResetDevice(kDeviceId);
    aclFinalize();
    std::cout << "Program finished." << std::endl;
    return 0;
}