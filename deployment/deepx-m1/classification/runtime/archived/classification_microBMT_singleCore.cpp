#include "ai_bmt_gui_caller.h"
#include "ai_bmt_interface.h"
#include <filesystem>
#include <opencv2/opencv.hpp>
#include "dxrt/dxrt_api.h"
using namespace std;
using namespace cv;

class Classification_MicroBMT_Implementation_DXNN : public AI_BMT_Interface
{
    shared_ptr<dxrt::InferenceEngine> ie;
    int align_factor;
    int input_resolution;

public:
    Classification_MicroBMT_Implementation_DXNN(int input_resolution)
    {
      this->input_resolution = input_resolution;
      cout << "input_resolution:" << input_resolution << endl;
    }

    virtual InterfaceType getInterfaceType() override
    {
        return InterfaceType::ImageClassification;
    }

    virtual Optional_Data getOptionalData() override
    {
        Optional_Data data;
        data.cpu_type = "Rockchip RK3588";
        data.accelerator_type = "M1(NPU)";
        data.submitter = "DeepX(DX-COM:2.1.0, FW: 2.4.0, DXRT: 3.1.0, RT Drivet:1.8.0)";
        data.operating_system = "Ubuntu24.04 LTS"; // e.g., Ubuntu 20.04.5 LTS
        data.cooling = "input_resolution:" + to_string(input_resolution);
        return data;
    }

    virtual void initialize(string modelPath) override
    {
        cout << "Initialze() is called" << endl;
        ie = make_shared<dxrt::InferenceEngine>(modelPath);
    }

    virtual VariantType preprocessVisionData(const string &imagePath) override
    {
        cv::Mat input;
        input = cv::imread(imagePath, cv::IMREAD_COLOR);
        cv::cvtColor(input, input, cv::COLOR_BGR2RGB);
        cv::resize(input, input, cv::Size(input_resolution, input_resolution));
        vector<uint8_t> inputBuf(ie->GetInputSize(), 0);
        memcpy(&inputBuf[0], &input.data[0], ie->GetInputSize());
        return inputBuf;
    }

    virtual vector<BMTVisionResult> inferVision(const vector<VariantType> &data) override
    {
        vector<BMTVisionResult> queryResult;
        const int querySize = data.size();
        for (int i = 0; i < querySize; i++)
        {
            vector<uint8_t> inputBuf = get<vector<uint8_t>>(data[i]);
            BMTVisionResult result;
            auto outputs = ie->Run(inputBuf.data());
            float *output_data = (float *)outputs.front()->data();
            vector<float> output(output_data, output_data + 1000);
            result.classProbabilities = output;
            queryResult.push_back(result);
        }
        return queryResult;
    }
};
