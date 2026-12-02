#pragma once

// AI-BMT classification adapter for the standard NVIDIA TensorRT 10/11 runtime.
// Runtime precision comes from the serialized engine, never from this adapter's label.
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "ai_bmt_interface.h"
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <NvInferVersion.h>
#include <cuda_runtime_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#if NV_TENSORRT_MAJOR < 10 || NV_TENSORRT_MAJOR > 11
#error "This adapter targets the standard TensorRT 10.x or 11.x API."
#endif

namespace ai_bmt_trt {

inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error("TensorRT adapter: " + message);
}

inline void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

inline std::size_t checkedProduct(std::size_t a, std::size_t b) {
    require(b == 0 || a <= std::numeric_limits<std::size_t>::max() / b,
            "buffer size overflow");
    return a * b;
}

inline int environmentInt(const char* name, int fallback, int minimum) {
    const char* value = std::getenv(name);
    if (!value) return fallback;
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(value, &end, 10);
    require(value[0] != '\0' && end != value && *end == '\0' && errno != ERANGE
                && parsed >= minimum && parsed <= std::numeric_limits<int>::max(),
            std::string("invalid integer setting ") + name);
    return static_cast<int>(parsed);
}

struct RuntimeOptions {
    int cudaDevice = 0;
    int maxBatch = 32;
    // Prepared inputs must contain finite values. Enable a defensive full scan
    // only for untrusted externally prepared vectors; uint8 preprocessing is finite.
    bool validateInputValues = false;

    static RuntimeOptions fromEnvironment() {
        RuntimeOptions options;
        options.cudaDevice = environmentInt("AI_BMT_CUDA_DEVICE", 0, 0);
        options.maxBatch = environmentInt("AI_BMT_MAX_BATCH", 32, 1);
        options.validateInputValues = environmentInt("AI_BMT_TRT_VALIDATE_INPUT_VALUES", 0, 0) != 0;
        return options;
    }
};

// Selection is thread-local in CUDA. Restore the caller's selected device on exit.
class DeviceGuard {
public:
    explicit DeviceGuard(int device) {
        checkCuda(cudaGetDevice(&previous_), "cudaGetDevice");
        changed_ = previous_ != device;
        if (changed_) checkCuda(cudaSetDevice(device), "cudaSetDevice");
    }
    ~DeviceGuard() noexcept { if (changed_) (void)cudaSetDevice(previous_); }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
private:
    int previous_ = 0;
    bool changed_ = false;
};

class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity > Severity::kWARNING) return;
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            std::cerr << "[TensorRT] " << (message ? message : "") << '\n';
        } catch (...) {
            // The TensorRT logger contract forbids exceptions.
        }
    }
private:
    std::mutex mutex_;
};

inline Logger& processLogger() {
    static Logger logger;
    return logger;
}

inline void registerStandardPlugins() {
    static std::once_flag registered;
    std::call_once(registered, [] {
        require(initLibNvInferPlugins(&processLogger(), ""), "standard plugin registration failed");
    });
}

struct RuntimeState {
    explicit RuntimeState(int selectedDevice) : device(selectedDevice), logger(processLogger()) {}
    RuntimeState(const RuntimeState&) = delete;
    RuntimeState& operator=(const RuntimeState&) = delete;

    // Clean partially constructed states too. TensorRT contexts are released before
    // their engine/runtime; all queued work completes before buffers are freed.
    ~RuntimeState() noexcept {
        int previous = 0;
        const bool restore = cudaGetDevice(&previous) == cudaSuccess;
        (void)cudaSetDevice(device);
        if (stream) (void)cudaStreamSynchronize(stream);
        context.reset();
        engine.reset();
        runtime.reset();
        if (deviceInput) (void)cudaFree(deviceInput);
        if (deviceOutput) (void)cudaFree(deviceOutput);
        if (hostInput) (void)cudaFreeHost(hostInput);
        if (hostOutput) (void)cudaFreeHost(hostOutput);
        if (stream) (void)cudaStreamDestroy(stream);
        if (restore) (void)cudaSetDevice(previous);
    }

    int device;
    Logger& logger; // Process logger outlives registered plugins and runtime states.
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;
    float* hostInput = nullptr;
    float* hostOutput = nullptr;
    void* deviceInput = nullptr;
    void* deviceOutput = nullptr;
    std::string inputName;
    std::string outputName;
    std::string deviceName;
    int runtimeVersion = 0;
    int batchCapacity = 1;
    int lastBatch = 0;
    bool dynamicBatch = false;
    bool failed = false;
};

class SelectedEngineClassifier final : public AI_BMT_Interface {
public:
    SelectedEngineClassifier(int inputResolution, std::string precision)
        : resolution_(inputResolution), expectedPrecision_(std::move(precision)),
          options_(RuntimeOptions::fromEnvironment()) {
        // Construct the process logger before this adapter completes construction,
        // including when the adapter itself has static storage duration.
        (void)processLogger();
        require(resolution_ > 0, "resolution must be positive");
        require(!expectedPrecision_.empty(), "precision must not be empty");
        require(options_.cudaDevice >= 0 && options_.maxBatch > 0, "invalid runtime options");
        imageElements_ = checkedProduct(3, checkedProduct(
            static_cast<std::size_t>(resolution_), static_cast<std::size_t>(resolution_)));
        (void)checkedProduct(imageElements_, sizeof(float));
    }

    SelectedEngineClassifier(const SelectedEngineClassifier&) = delete;
    SelectedEngineClassifier& operator=(const SelectedEngineClassifier&) = delete;

    InterfaceType getInterfaceType() override { return InterfaceType::ImageClassification; }
    PowerDeviceType getPowerDeviceType() override { return PowerDeviceType::JetsonSoC; }
    int inPowerMeasureInterval_MS() override { return 100; }

    void initialize(std::string modelPath) override {
        std::lock_guard<std::mutex> lock(mutex_);
        // A failed replacement must not leave the previous model usable by mistake.
        state_.reset();
        DeviceGuard device(options_.cudaDevice);
        auto next = std::make_unique<RuntimeState>(options_.cudaDevice);
        const auto serialized = readEngine(modelPath);
        registerStandardPlugins();
        next->runtime.reset(nvinfer1::createInferRuntime(next->logger));
        require(next->runtime != nullptr, "createInferRuntime failed");
        next->engine.reset(next->runtime->deserializeCudaEngine(serialized.data(), serialized.size()));
        require(next->engine != nullptr,
                "engine deserialization failed; rebuild for the installed TensorRT and target GPU");
        inspectEngine(*next);
        checkCuda(cudaStreamCreateWithFlags(&next->stream, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags");
        next->context.reset(next->engine->createExecutionContext());
        require(next->context != nullptr, "createExecutionContext failed");
        require(next->context->setOptimizationProfileAsync(0, next->stream),
                "profile 0 selection failed");
        checkCuda(cudaStreamSynchronize(next->stream), "profile synchronization");

        const std::size_t inputBytes = checkedProduct(
            checkedProduct(static_cast<std::size_t>(next->batchCapacity), imageElements_), sizeof(float));
        const std::size_t outputBytes = checkedProduct(
            checkedProduct(static_cast<std::size_t>(next->batchCapacity), classCount_), sizeof(float));
        checkCuda(cudaMallocHost(reinterpret_cast<void**>(&next->hostInput), inputBytes), "cudaMallocHost input");
        checkCuda(cudaMallocHost(reinterpret_cast<void**>(&next->hostOutput), outputBytes), "cudaMallocHost output");
        checkCuda(cudaMalloc(&next->deviceInput, inputBytes), "cudaMalloc input");
        checkCuda(cudaMalloc(&next->deviceOutput, outputBytes), "cudaMalloc output");
        require(next->context->setTensorAddress(next->inputName.c_str(), next->deviceInput),
                "input tensor address rejected");
        require(next->context->setTensorAddress(next->outputName.c_str(), next->deviceOutput),
                "output tensor address rejected");
        setBatch(*next, 1);
        // Validate the maximum shape before accepting the engine.
        setBatch(*next, next->batchCapacity);
        setBatch(*next, 1);
        cudaDeviceProp properties{};
        checkCuda(cudaGetDeviceProperties(&properties, options_.cudaDevice), "cudaGetDeviceProperties");
        next->deviceName = properties.name;
        checkCuda(cudaRuntimeGetVersion(&next->runtimeVersion), "cudaRuntimeGetVersion");
        std::clog << "[TensorRT adapter] " << next->deviceName
                  << "; device=" << options_.cudaDevice << "; max_batch=" << next->batchCapacity
                  << "; one stream/context; expected engine=" << expectedPrecision_ << '\n'
                  << "[TensorRT adapter] Precision must be verified against "
                  << "the engine build settings; the constructor label does not change engine precision.\n";
        state_ = std::move(next);
    }

    Optional_Data getOptionalData() override {
        std::lock_guard<std::mutex> lock(mutex_);
        Optional_Data data{};
        std::ostringstream summary;
        summary << "TensorRT " << NV_TENSORRT_MAJOR << '.' << NV_TENSORRT_MINOR << '.'
                << NV_TENSORRT_PATCH << "; expected engine=" << expectedPrecision_
                << "; precision=user supplied (not inferred from engine)"
                << "; CUDA device=" << options_.cudaDevice
                << "; maxBatch=" << (state_ ? state_->batchCapacity : options_.maxBatch)
                << "; streams=1"
                << "; validate_input_values=" << options_.validateInputValues
                << "; input=" << resolution_ << 'x' << resolution_;
        if (state_) summary << "; CUDA runtime=" << state_->runtimeVersion;
        data.submitter = summary.str();
        // Preserve the deployment metadata read by the GUI before initialize.
        data.cpu_type = "NVIDIA Jetson Orin Nano (6-core ARM64)";
        data.accelerator_type = "NVIDIA Jetson Orin Nano (Ampere GPU)";
        data.operating_system = "Ubuntu 22.04.5 LTS";
        return data;
    }

    VariantType preprocessVisionData(const std::string& imagePath) override {
        cv::Mat image = cv::imread(imagePath, cv::IMREAD_COLOR);
        if (resolution_ != 224) 
            cv::resize(image, image, cv::Size(resolution_, resolution_));
        cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
        cv::Mat normalized;
        image.convertTo(normalized, CV_32FC3, 1.0 / 255.0);
        constexpr float means[3] = {0.485F, 0.456F, 0.406F};
        constexpr float deviations[3] = {0.229F, 0.224F, 0.225F};
        const std::size_t plane = imageElements_ / 3;
        std::vector<float> output(imageElements_);
        for (int row = 0; row < resolution_; ++row) {
            const cv::Vec3f* pixels = normalized.ptr<cv::Vec3f>(row);
            for (int col = 0; col < resolution_; ++col) {
                const std::size_t position = static_cast<std::size_t>(row) * resolution_ + col;
                for (std::size_t channel = 0; channel < 3; ++channel)
                    output[channel * plane + position] =
                        (pixels[col][static_cast<int>(channel)] - means[channel]) / deviations[channel];
            }
        }
        return output;
    }

    std::vector<BMTVisionResult> inferVision(const std::vector<VariantType>& data) override {
        std::lock_guard<std::mutex> lock(mutex_);

        require(state_ != nullptr, "initialize must succeed before inference");
        require(!state_->failed, "previous GPU inference failed; discard this benchmark execution");
        // Check type/size for the entire query before GPU work. Finite values are
        // checked in the packed buffer before each chunk is transferred.
        for (std::size_t index = 0; index < data.size(); ++index) {
            const auto* values = std::get_if<std::vector<float>>(&data[index]);
            // Build error strings only on failure: doing this eagerly allocated
            // two strings per valid image in the previous implementation.
            if (values == nullptr || values->size() != imageElements_)
                throw std::runtime_error("invalid float32 CHW input at index " + std::to_string(index));
        }

        if (data.empty()) return {};
        DeviceGuard device(options_.cudaDevice);

        RuntimeState& state = *state_;
        std::vector<BMTVisionResult> results(data.size());

        try {
            for (std::size_t first = 0; first < data.size();) {
                const int batch = static_cast<int>(std::min(
                    static_cast<std::size_t>(state.batchCapacity), data.size() - first));

                setBatch(state, batch);

                for (int index = 0; index < batch; ++index) {
                    const auto& values = std::get<std::vector<float>>(data[first + index]);
                    std::memcpy(state.hostInput + static_cast<std::size_t>(index) * imageElements_,
                                values.data(), imageElements_ * sizeof(float));
                }

                if (options_.validateInputValues) require(std::all_of(state.hostInput,
                                    state.hostInput + static_cast<std::size_t>(batch) * imageElements_,
                                    [](float value) { return std::isfinite(value); }),
                        "non-finite packed input");

                checkCuda(cudaMemcpyAsync(state.deviceInput, state.hostInput,
                          static_cast<std::size_t>(batch) * imageElements_ * sizeof(float),
                          cudaMemcpyHostToDevice, state.stream), "H2D copy");

                require(state.context->enqueueV3(state.stream), "enqueueV3 failed");

                checkCuda(cudaMemcpyAsync(state.hostOutput, state.deviceOutput,
                          static_cast<std::size_t>(batch) * classCount_ * sizeof(float),
                          cudaMemcpyDeviceToHost, state.stream), "D2H copy");

                // Includes all engine work and both transfers in the HAL call.
                checkCuda(cudaStreamSynchronize(state.stream), "inference synchronization");

                require(std::all_of(state.hostOutput,
                                    state.hostOutput + static_cast<std::size_t>(batch) * classCount_,
                                    [](float value) { return std::isfinite(value); }),
                        "non-finite classification output");
                for (int index = 0; index < batch; ++index) {
                    const float* scores = state.hostOutput + static_cast<std::size_t>(index) * classCount_;
                    results[first + index].classProbabilities.assign(scores, scores + classCount_);
                }

                first += static_cast<std::size_t>(batch);
            }
        } catch (...) {
            // Do not allow reuse after an enqueue/copy/synchronization failure.
            state.failed = true;
            (void)cudaStreamSynchronize(state.stream);
            throw;
        }
        return results;
    }

private:
    static std::vector<char> readEngine(const std::string& path) {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        require(input.is_open(), "cannot open serialized engine: " + path);
        const std::streampos end = input.tellg();
        require(end > std::streampos(0), "empty or unreadable serialized engine: " + path);
        const auto size = static_cast<std::uintmax_t>(static_cast<std::streamoff>(end));
        require(size <= std::numeric_limits<std::size_t>::max()
                    && size <= static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max()),
                "serialized engine is too large");
        std::vector<char> bytes(static_cast<std::size_t>(size));
        input.seekg(0);
        require(static_cast<bool>(input.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))),
                "incomplete engine read: " + path);
        return bytes;
    }

    void inspectEngine(RuntimeState& state) const {
        const auto& engine = *state.engine;
        require(engine.getNbIOTensors() == 2, "exactly one input and one output are required");
        for (int index = 0; index < engine.getNbIOTensors(); ++index) {
            const char* name = engine.getIOTensorName(index);
            require(name != nullptr && name[0] != '\0', "invalid I/O tensor name");
            require(engine.getTensorDataType(name) == nvinfer1::DataType::kFLOAT,
                    std::string("external I/O must be float32: ") + name);
            require(engine.getTensorLocation(name) == nvinfer1::TensorLocation::kDEVICE,
                    std::string("external I/O must reside on the CUDA device: ") + name);
            require(engine.getTensorFormat(name) == nvinfer1::TensorFormat::kLINEAR,
                    std::string("external I/O must have linear layout: ") + name);
            const auto mode = engine.getTensorIOMode(name);
            if (mode == nvinfer1::TensorIOMode::kINPUT) {
                require(state.inputName.empty(), "multiple inputs are unsupported");
                state.inputName = name;
            } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
                require(state.outputName.empty(), "multiple outputs are unsupported");
                state.outputName = name;
            } else {
                throw std::runtime_error("TensorRT adapter: invalid I/O mode");
            }
        }
        require(!state.inputName.empty() && !state.outputName.empty(), "missing classification I/O");
        const auto input = engine.getTensorShape(state.inputName.c_str());
        const auto output = engine.getTensorShape(state.outputName.c_str());
        require(input.nbDims == 4 && input.d[1] == 3 && input.d[2] == resolution_
                    && input.d[3] == resolution_ && (input.d[0] == -1 || input.d[0] == 1),
                "expected input [N,3,resolution,resolution], dynamic N or fixed N=1");
        require(output.nbDims == 2 && output.d[1] == static_cast<std::int64_t>(classCount_)
                    && (output.d[0] == -1 || output.d[0] == 1),
                "expected classification output [N,1000]");
        require(engine.getNbOptimizationProfiles() >= 1, "engine has no optimization profile");
        state.dynamicBatch = input.d[0] == -1;
        if (state.dynamicBatch) {
            const auto minimum = engine.getProfileShape(
                state.inputName.c_str(), 0, nvinfer1::OptProfileSelector::kMIN);
            const auto maximum = engine.getProfileShape(
                state.inputName.c_str(), 0, nvinfer1::OptProfileSelector::kMAX);
            require(minimum.nbDims == 4 && maximum.nbDims == 4 && minimum.d[0] == 1
                        && maximum.d[0] >= 1 && maximum.d[0] <= std::numeric_limits<int>::max(),
                    "profile 0 must support batch 1 through a positive maximum");
            for (int dimension = 1; dimension < 4; ++dimension)
                require(minimum.d[dimension] == input.d[dimension]
                            && maximum.d[dimension] == input.d[dimension],
                        "only the batch dimension may vary");
            state.batchCapacity = std::min(options_.maxBatch, static_cast<int>(maximum.d[0]));
        } else {
            state.batchCapacity = 1;
        }
    }

    void setBatch(RuntimeState& state, int batch) const {
        if (state.lastBatch == batch) return;
        require(batch >= 1 && batch <= state.batchCapacity, "batch exceeds allocated capacity");
        if (state.dynamicBatch) {
            nvinfer1::Dims shape{};
            shape.nbDims = 4;
            shape.d[0] = batch;
            shape.d[1] = 3;
            shape.d[2] = resolution_;
            shape.d[3] = resolution_;
            require(state.context->setInputShape(state.inputName.c_str(), shape),
                    "input shape rejected by profile 0");
        }
        const auto shape = state.context->getTensorShape(state.outputName.c_str());
        require(shape.nbDims == 2 && shape.d[0] == batch
                    && shape.d[1] == static_cast<std::int64_t>(classCount_),
                "resolved output shape must be [batch,1000]");
        state.lastBatch = batch;
    }

    static constexpr std::size_t classCount_ = 1000;
    const int resolution_;
    const std::string expectedPrecision_;
    const RuntimeOptions options_;
    std::size_t imageElements_ = 0;
    std::mutex mutex_;
    std::unique_ptr<RuntimeState> state_;
};

} // namespace ai_bmt_trt

using SelectedEngineClassifier = ai_bmt_trt::SelectedEngineClassifier;
