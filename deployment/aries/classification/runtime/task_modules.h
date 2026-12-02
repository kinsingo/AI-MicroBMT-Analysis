#ifndef TASK_MODULES_H
#define TASK_MODULES_H

#include "ai_bmt_interface.h"
#include <memory>

std::shared_ptr<AI_BMT_Interface> createClassificationModule();
std::shared_ptr<AI_BMT_Interface> createObjectDetectionModule();
std::shared_ptr<AI_BMT_Interface> createClassificationModule_ONNX_RUNTIME_CPU();
std::shared_ptr<AI_BMT_Interface> createObjectDetectionModule_ONNX_RUNTIME_CPU();

#endif
