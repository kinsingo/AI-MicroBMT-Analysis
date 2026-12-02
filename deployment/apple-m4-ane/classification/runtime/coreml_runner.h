#ifndef COREML_RUNNER_H
#define COREML_RUNNER_H

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

// FP32 tensor I/O; model-internal quantization is validated by the converter.
// Core ML may execute operations on either the CPU or the Neural Engine.
class CoreMLRunner
{
public:
    explicit CoreMLRunner(const std::string &compiledModelPath, std::size_t batchSize = 1);
    ~CoreMLRunner();
    CoreMLRunner(const CoreMLRunner &) = delete;
    CoreMLRunner &operator=(const CoreMLRunner &) = delete;

    std::vector<float> infer(const std::vector<float> &input);
    // Batch API requests over batch=1 tensors; pointers avoid copying input vectors.
    std::vector<std::vector<float>> inferBatch(const std::vector<const std::vector<float> *> &inputs);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif
