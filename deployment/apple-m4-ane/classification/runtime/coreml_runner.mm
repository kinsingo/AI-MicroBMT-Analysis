#include "coreml_runner.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace
{
std::string utf8(NSString *value)
{
    return value ? std::string(value.UTF8String) : std::string();
}

NSString *nsString(const std::string &value)
{
    NSString *result = [[NSString alloc] initWithBytes:value.data()
                                             length:value.size()
                                           encoding:NSUTF8StringEncoding];
    if (!result)
        throw std::runtime_error("Invalid UTF-8 in model path or tensor name");
    return result;
}

std::runtime_error coreError(const std::string &context, NSError *error)
{
    return std::runtime_error(context + ": " + utf8(error.localizedDescription) +
                              " (" + utf8(error.domain) + ":" +
                              std::to_string(error.code) + ")");
}

std::vector<int64_t> dimensions(NSArray<NSNumber *> *values)
{
    std::vector<int64_t> result;
    for (NSNumber *value in values)
        result.push_back(value.longLongValue);
    return result;
}

std::size_t elementCount(const std::vector<int64_t> &shape)
{
    if (shape.empty())
        throw std::runtime_error("Core ML tensor shape must be nonempty");
    std::size_t count = 1;
    for (auto dimension : shape)
    {
        if (dimension <= 0 || static_cast<uint64_t>(dimension) >
                                  std::numeric_limits<std::size_t>::max() / count)
            throw std::runtime_error("Core ML tensor has an invalid or overflowing shape");
        count *= static_cast<std::size_t>(dimension);
    }
    return count;
}

struct CoreMLTensorInfo
{
    std::vector<int64_t> shape;
    std::size_t elements = 0;
};

CoreMLTensorInfo tensorInfo(NSString *name, MLFeatureDescription *description)
{
    if (description.type != MLFeatureTypeMultiArray || !description.multiArrayConstraint)
        throw std::runtime_error("Feature '" + utf8(name) + "' must be a tensor");
    if (description.multiArrayConstraint.dataType != MLMultiArrayDataTypeFloat32)
        throw std::runtime_error("Feature '" + utf8(name) + "' must use FP32 external I/O");
    CoreMLTensorInfo result;
    result.shape = dimensions(description.multiArrayConstraint.shape);
    result.elements = elementCount(result.shape);
    return result;
}

// Validate physical addressing independently from logical tensor flattening.
std::vector<std::size_t> checkedStrides(const std::vector<int64_t> &shape,
                                      NSArray<NSNumber *> *arrayStrides,
                                      NSInteger byteSize)
{
    if (arrayStrides.count != shape.size() || byteSize < 0)
        throw std::runtime_error("Core ML tensor has invalid strides or buffer size");
    std::vector<std::size_t> strides;
    std::size_t finalOffset = 0;
    for (std::size_t dimension = 0; dimension < shape.size(); ++dimension)
    {
        const int64_t stride = arrayStrides[dimension].longLongValue;
        const auto extent = static_cast<std::size_t>(shape[dimension] - 1);
        if (stride < 0 || (extent && static_cast<uint64_t>(stride) >
                                        (std::numeric_limits<std::size_t>::max() - finalOffset) / extent))
            throw std::runtime_error("Core ML tensor has invalid or overflowing strides");
        strides.push_back(static_cast<std::size_t>(stride));
        finalOffset += extent * static_cast<std::size_t>(stride);
    }
    if (finalOffset >= static_cast<std::size_t>(byteSize) / sizeof(float))
        throw std::runtime_error("Core ML tensor strides exceed its buffer");
    return strides;
}

bool isContiguous(const std::vector<int64_t> &shape,
                  const std::vector<std::size_t> &strides)
{
    std::size_t expected = 1;
    for (std::size_t dimension = shape.size(); dimension-- > 0;)
    {
        if (shape[dimension] != 1 && strides[dimension] != expected)
            return false;
        expected *= static_cast<std::size_t>(shape[dimension]);
    }
    return true;
}

template <typename Copier>
void forEachOffset(const std::vector<int64_t> &shape,
                   const std::vector<std::size_t> &strides,
                   std::size_t count, Copier copy)
{
    std::vector<std::size_t> coordinates(shape.size(), 0);
    std::size_t offset = 0;
    for (std::size_t logical = 0; logical < count; ++logical)
    {
        copy(logical, offset);
        for (std::size_t dimension = shape.size(); dimension-- > 0;)
        {
            if (++coordinates[dimension] < static_cast<std::size_t>(shape[dimension]))
            {
                offset += strides[dimension];
                break;
            }
            coordinates[dimension] = 0;
            offset -= static_cast<std::size_t>(shape[dimension] - 1) * strides[dimension];
        }
    }
}

void copyInput(const std::vector<float> &input, MLMultiArray *array, const CoreMLTensorInfo &info)
{
    const float *source = input.data();
    [array getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray<NSNumber *> *strides) {
        const auto physicalStrides = checkedStrides(info.shape, strides, size);
        float *destination = static_cast<float *>(bytes);
        if (isContiguous(info.shape, physicalStrides))
            std::memcpy(destination, source, info.elements * sizeof(float));
        else
            forEachOffset(info.shape, physicalStrides, info.elements,
                          [=](std::size_t logical, std::size_t physical) { destination[physical] = source[logical]; });
    }];
}

std::vector<float> copyOutput(id<MLFeatureProvider> result, NSString *name, const CoreMLTensorInfo &info)
{
    MLMultiArray *array = [result featureValueForName:name].multiArrayValue;
    if (!array || array.dataType != MLMultiArrayDataTypeFloat32 || dimensions(array.shape) != info.shape)
        throw std::runtime_error("Core ML returned a tensor with unexpected FP32 shape");
    std::vector<float> values(info.elements);
    float *destination = values.data();
    [array getBytesWithHandler:^(const void *bytes, NSInteger size) {
        const auto strides = checkedStrides(info.shape, array.strides, size);
        const float *source = static_cast<const float *>(bytes);
        if (isContiguous(info.shape, strides))
            std::memcpy(destination, source, info.elements * sizeof(float));
        else
            forEachOffset(info.shape, strides, info.elements,
                          [=](std::size_t logical, std::size_t physical) { destination[logical] = source[physical]; });
    }];
    return values;
}

MLDictionaryFeatureProvider *inputFeatures(MLMultiArray *array, NSString *name)
{
    NSError *error = nil;
    auto features = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{name: [MLFeatureValue featureValueWithMultiArray:array]} error:&error];
    if (!features)
        throw coreError("Failed preparing Core ML features", error);
    return features;
}

} // namespace

struct CoreMLRunner::Impl
{
    MLModel *__strong model = nil;
    MLMultiArray *__strong inputArray = nil;
    MLDictionaryFeatureProvider *__strong singleFeatures = nil;
    NSMutableArray<MLMultiArray *> *__strong batchInputs = nil;
    NSMutableArray<MLDictionaryFeatureProvider *> *__strong batchFeatures = nil;
    NSMutableDictionary<NSNumber *, MLArrayBatchProvider *> *__strong batchProviders = nil;
    NSString *__strong inputName = nil;
    NSString *__strong outputName = nil;
    CoreMLTensorInfo inputInfo;
    CoreMLTensorInfo outputInfo;
    std::size_t batchSize = 1;
    std::mutex inferenceMutex;

    std::vector<float> predictOne(const std::vector<float> &input)
    {
        copyInput(input, inputArray, inputInfo);
        NSError *error = nil;
        id<MLFeatureProvider> result = [model predictionFromFeatures:singleFeatures error:&error];
        if (!result)
            throw coreError("Core ML inference failed", error);
        return copyOutput(result, outputName, outputInfo);
    }

    MLArrayBatchProvider *prepareBatch(std::size_t count)
    {
        while (batchInputs.count < count)
        {
            NSError *error = nil;
            auto array = [[MLMultiArray alloc] initWithShape:inputArray.shape
                                                  dataType:MLMultiArrayDataTypeFloat32 error:&error];
            if (!array)
                throw coreError("Failed allocating Core ML batch input", error);
            auto features = inputFeatures(array, inputName);
            [batchInputs addObject:array];
            [batchFeatures addObject:features];
        }
        NSNumber *key = @(count);
        MLArrayBatchProvider *batch = batchProviders[key];
        if (!batch)
        {
            batch = [[MLArrayBatchProvider alloc]
                initWithFeatureProviderArray:[batchFeatures subarrayWithRange:NSMakeRange(0, count)]];
            batchProviders[key] = batch;
        }
        return batch;
    }
};

CoreMLRunner::CoreMLRunner(const std::string &compiledModelPath, std::size_t batchSize)
    : impl_(std::make_unique<Impl>())
{
    if (batchSize == 0)
        throw std::invalid_argument("Batch size must be positive");
    impl_->batchSize = batchSize;
    @autoreleasepool
    {
        NSURL *url = [NSURL fileURLWithPath:nsString(compiledModelPath) isDirectory:YES];
        if (![url.pathExtension isEqualToString:@"mlmodelc"])
            throw std::runtime_error("Expected a compiled .mlmodelc model: " + compiledModelPath);
        MLModelConfiguration *configuration = [[MLModelConfiguration alloc] init];
        configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        NSError *error = nil;
        impl_->model = [MLModel modelWithContentsOfURL:url configuration:configuration error:&error];
        if (!impl_->model)
            throw coreError("Failed loading Core ML model " + compiledModelPath, error);
        auto description = impl_->model.modelDescription;
        if (description.inputDescriptionsByName.count != 1 || description.outputDescriptionsByName.count != 1)
            throw std::runtime_error("Expected one input tensor and one output tensor");
        if (description.stateDescriptionsByName.count)
            throw std::runtime_error("Stateful models are not supported by this vision runner");
        impl_->inputName = description.inputDescriptionsByName.allKeys.firstObject;
        impl_->outputName = description.outputDescriptionsByName.allKeys.firstObject;
        impl_->inputInfo = tensorInfo(impl_->inputName, description.inputDescriptionsByName[impl_->inputName]);
        impl_->outputInfo = tensorInfo(impl_->outputName, description.outputDescriptionsByName[impl_->outputName]);
        impl_->inputArray = [[MLMultiArray alloc]
            initWithShape:description.inputDescriptionsByName[impl_->inputName].multiArrayConstraint.shape
                 dataType:MLMultiArrayDataTypeFloat32 error:&error];
        if (!impl_->inputArray)
            throw coreError("Failed allocating Core ML input", error);
        impl_->singleFeatures = inputFeatures(impl_->inputArray, impl_->inputName);
        impl_->batchInputs = [NSMutableArray arrayWithObject:impl_->inputArray];
        impl_->batchFeatures = [NSMutableArray arrayWithObject:impl_->singleFeatures];
        impl_->batchProviders = [NSMutableDictionary dictionary];
    }
}

CoreMLRunner::~CoreMLRunner() = default;

std::vector<float> CoreMLRunner::infer(const std::vector<float> &input)
{
    if (input.size() != impl_->inputInfo.elements)
        throw std::runtime_error("Core ML input length does not match the model shape");
    std::lock_guard<std::mutex> lock(impl_->inferenceMutex);
    @autoreleasepool
    {
        return impl_->predictOne(input);
    }
}

std::vector<std::vector<float>> CoreMLRunner::inferBatch(
    const std::vector<const std::vector<float> *> &inputs)
{
    for (const auto *input : inputs)
        if (!input || input->size() != impl_->inputInfo.elements)
            throw std::invalid_argument("Core ML batch input is null or has the wrong length");
    if (inputs.empty())
        return {};
    std::vector<std::vector<float>> outputs;
    outputs.reserve(inputs.size());
    if (inputs.size() == 1)
    {
        outputs.push_back(infer(*inputs.front()));
        return outputs;
    }

    std::lock_guard<std::mutex> lock(impl_->inferenceMutex);
    for (std::size_t offset = 0; offset < inputs.size();)
    {
        @autoreleasepool
        {
            const auto count = std::min(impl_->batchSize, inputs.size() - offset);
            if (count == 1)
                outputs.push_back(impl_->predictOne(*inputs[offset]));
            else
            {
                MLArrayBatchProvider *batch = impl_->prepareBatch(count);
                for (std::size_t index = 0; index < count; ++index)
                    copyInput(*inputs[offset + index], impl_->batchInputs[index], impl_->inputInfo);
                NSError *error = nil;
                id<MLBatchProvider> result = [impl_->model predictionsFromBatch:batch error:&error];
                if (!result)
                    throw coreError("Core ML batch inference failed", error);
                if (result.count < 0 || static_cast<std::size_t>(result.count) != count)
                    throw std::runtime_error("Core ML returned an unexpected batch result count");
                for (std::size_t index = 0; index < count; ++index)
                    outputs.push_back(copyOutput([result featuresAtIndex:index], impl_->outputName, impl_->outputInfo));
            }
            offset += count;
        }
    }
    return outputs;
}
