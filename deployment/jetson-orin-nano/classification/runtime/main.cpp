#include "ai_bmt_gui_caller.h"
#include <cstdlib>
#include <memory>
#include <stdexcept>
#ifdef AI_BMT_ENABLE_TENSORRT
#include "selected_engine_classifier.hpp"
#endif
#ifdef AI_BMT_ENABLE_ONNXRUNTIME
#include "onnxruntime/cpu_classifier.hpp"
#endif


int main(int argc, char* argv[]) {






















    try {
        int inputResolution = 224;
        std::string precision = "INT8"; // FP32 or INT8

        const std::string backend = "tensorrt";
        std::shared_ptr<AI_BMT_Interface> interface;
        if (backend == "cpu") {
#ifdef AI_BMT_ENABLE_ONNXRUNTIME
            interface = std::make_shared<ai_bmt_cpu::OnnxRuntimeCpuClassifier>(inputResolution);
#else
            throw std::runtime_error("CPU backend was not built");
#endif
        } else if (backend == "tensorrt") {
#ifdef AI_BMT_ENABLE_TENSORRT
            interface = std::make_shared<SelectedEngineClassifier>(inputResolution, precision);
            std::cout << "precision : " << precision << std::endl;
#else
            throw std::runtime_error("TensorRT backend was not built");
#endif
        } else {
            throw std::runtime_error("backend must be cpu or tensorrt");
        }
        std::cout << "backend : " << backend << "; inputResolution : " << inputResolution << std::endl;
        return AI_BMT_GUI_CALLER::call_BMT_GUI_For_Single_Task(argc, argv, interface);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}

// Release copy prepared by the AI-MicroBMT authors. Source fingerprint and changes are described in deployment/source_manifest.csv and deployment/README.md.
