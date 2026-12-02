#include "ai_bmt_gui_caller.h"
#include "ai_bmt_interface.h"
#include "coreml_runner.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <memory>
#include <stdexcept>
#include <utility>

class ImageClassification_Interface_Implementation : public AI_BMT_Interface
{
public:
    explicit ImageClassification_Interface_Implementation(int maxBatchSize = 1) : maxBatchSize_(maxBatchSize)
    {
        if (maxBatchSize < 1)
            throw std::invalid_argument("Batch size must be positive");
    }

    InterfaceType getInterfaceType() override { return InterfaceType::ImageClassification; }
    PowerDeviceType getPowerDeviceType() override { return PowerDeviceType::AppleSoC; }

    void initialize(std::string modelPath) override
    {
        model_ = std::make_unique<CoreMLRunner>(modelPath, maxBatchSize_);
    }

    Optional_Data getOptionalData() override
    {
        Optional_Data data;
        data.cpu_type = "Apple M4"; // e.g., Intel i7-9750HF
        data.accelerator_type = "CoreML CPU+ANE (API batch max=" + std::to_string(maxBatchSize_) + ", tensor batch=1)";
        data.cpu_core_count = "10";           // e.g., 16
        data.cpu_ram_capacity = "24GB";       // e.g., 32GB
        data.cooling = "Passive";             // e.g., Air, Liquid, Passive
        data.operating_system = "macOS 15.5"; // e.g., Ubuntu 20.04.5 LTS
        return data;
    }

    VariantType preprocessVisionData(const std::string &imagePath) override
    {
        cv::Mat image = cv::imread(imagePath, cv::IMREAD_COLOR);
        if (image.empty())
            throw std::runtime_error("Cannot read image: " + imagePath);
        if (image.rows != 224 || image.cols != 224)
            throw std::runtime_error("Classification requires a prepared 224x224 image");
        cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
        image.convertTo(image, CV_32F, 1.0 / 255.0);

        std::vector<cv::Mat> channels;
        cv::split(image, channels);
        const float mean[]{0.485f, 0.456f, 0.406f};
        const float stddev[]{0.229f, 0.224f, 0.225f};
        std::vector<float> input;
        input.reserve(3 * 224 * 224);
        for (int channel = 0; channel < 3; ++channel)
            for (int row = 0; row < image.rows; ++row)
            {
                const float *values = channels[channel].ptr<float>(row);
                for (int column = 0; column < image.cols; ++column)
                    input.push_back((values[column] - mean[channel]) / stddev[channel]);
            }
        return input;
    }

    std::vector<BMTVisionResult> inferVision(const std::vector<VariantType> &data) override
    {
        if (!model_)
            throw std::runtime_error("Call initialize() before inference");
        std::vector<BMTVisionResult> results(data.size());
        if (data.size() == 1)
        {
            results[0].classProbabilities = model_->infer(std::get<std::vector<float>>(data[0]));
            return results;
        }
        std::vector<const std::vector<float> *> inputs;
        inputs.reserve(data.size());
        for (const auto &item : data)
            inputs.push_back(&std::get<std::vector<float>>(item));
        auto outputs = model_->inferBatch(inputs);
        for (std::size_t index = 0; index < outputs.size(); ++index)
            results[index].classProbabilities = std::move(outputs[index]);
        return results;
    }

private:
    int maxBatchSize_;
    std::unique_ptr<CoreMLRunner> model_;
};

class ObjectDetection_Interface_Implementation : public AI_BMT_Interface
{
public:
    explicit ObjectDetection_Interface_Implementation(int maxBatchSize = 1) : maxBatchSize_(maxBatchSize)
    {
        if (maxBatchSize < 1)
            throw std::invalid_argument("Batch size must be positive");
    }

    InterfaceType getInterfaceType() override { return InterfaceType::ObjectDetection; }
    PowerDeviceType getPowerDeviceType() override { return PowerDeviceType::AppleSoC; }

    void initialize(std::string modelPath) override
    {
        model_ = std::make_unique<CoreMLRunner>(modelPath, maxBatchSize_);
    }

    Optional_Data getOptionalData() override
    {
        Optional_Data data;
        data.cpu_type = "Apple M4"; // e.g., Intel i7-9750HF
        data.accelerator_type = "CoreML CPU+ANE (API batch max=" + std::to_string(maxBatchSize_) + ", tensor batch=1)";
        data.cpu_core_count = "10";           // e.g., 16
        data.cpu_ram_capacity = "24GB";       // e.g., 32GB
        data.cooling = "Passive";             // e.g., Air, Liquid, Passive
        data.operating_system = "macOS 15.5"; // e.g., Ubuntu 20.04.5 LTS
        return data;
    }

    VariantType preprocessVisionData(const std::string &imagePath) override
    {
        cv::Mat image = cv::imread(imagePath, cv::IMREAD_COLOR);
        if (image.empty())
            throw std::runtime_error("Cannot read image: " + imagePath);
        if (image.rows != 640 || image.cols != 640)
            throw std::runtime_error("Object detection requires a prepared 640x640 image");
        cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
        image.convertTo(image, CV_32F, 1.0 / 255.0);

        std::vector<cv::Mat> channels;
        cv::split(image, channels);
        std::vector<float> input;
        input.reserve(3 * 640 * 640);
        for (const auto &channel : channels)
            for (int row = 0; row < image.rows; ++row)
            {
                const float *values = channel.ptr<float>(row);
                input.insert(input.end(), values, values + image.cols);
            }
        return input;
    }

    std::vector<BMTVisionResult> inferVision(const std::vector<VariantType> &data) override
    {
        if (!model_)
            throw std::runtime_error("Call initialize() before inference");
        std::vector<BMTVisionResult> results(data.size());
        if (data.size() == 1)
        {
            results[0].objectDetectionResult = model_->infer(std::get<std::vector<float>>(data[0]));
            return results;
        }
        std::vector<const std::vector<float> *> inputs;
        inputs.reserve(data.size());
        for (const auto &item : data)
            inputs.push_back(&std::get<std::vector<float>>(item));
        auto outputs = model_->inferBatch(inputs);
        for (std::size_t index = 0; index < outputs.size(); ++index)
            results[index].objectDetectionResult = std::move(outputs[index]);
        return results;
    }

private:
    int maxBatchSize_;
    std::unique_ptr<CoreMLRunner> model_;
};


// Classification
//-. Single-Stream O: (Batchsize : 1, Model : 67 models)
//-. Fixed-2 : O (Batchsize, 2: , Model : MobileNetV2, ResNet-50, and ResNet-101)
//-. Fixed-3 : O (Batchsize, 3: , Model : MobileNetV2, ResNet-50, and ResNet-101)
//-. Fixed-4 : O (Batchsize, 4: , Model : MobileNetV2, ResNet-50, and ResNet-101))
//-. Fixed-8 : O (Batchsize, 8: , Model : MobileNetV2, ResNet-50, and ResNet-101)
//-. Offline : O (Batchsize 16: , Model : 67 models)
//-. Offline : O (Batchsize 32: , Model : 67 models)
// Object Detection

// .mlpackage: Core ML 모델 패키지. 실행 전에 컴파일이 필요합니다.
// .mlmodelc: 컴파일된 모델 번들. 현재 프로그램에서 바로 로드합니다. (즉, .mlmodelc를 사용하면 됨.)
int main(int argc, char *argv[])
{

    // SingleStream: 1.
    // Fixed-N: N {2,3,4,8}.
    // Offline: 16, 32 (two configurations)
    int maxBatchSize = 32;
    cout << "AI-BMT GUI for CoreML (C++14) - maxBatchSize=" << maxBatchSize << endl;

    // Detection is outside the released Apple measurement scope.
    auto interface = std::make_shared<ImageClassification_Interface_Implementation>(maxBatchSize);
    return AI_BMT_GUI_CALLER::call_BMT_GUI_For_Single_Task(argc, argv, interface);
}

// Release copy prepared by the AI-MicroBMT authors. Source fingerprint and changes are described in deployment/source_manifest.csv and deployment/README.md.
