cmake_minimum_required(VERSION 3.18)
set(AI_BMT_SDK "" CACHE PATH "Root of the matching AI-BMT GUI SDK containing include/ and build/")
project(AI_BMT_GUI_Submitter_TensorRT VERSION 1.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(AI_BMT_ENABLE_TENSORRT "Build the TensorRT GPU backend" ON)
option(AI_BMT_ENABLE_ONNXRUNTIME "Build the ONNX Runtime CPU backend" OFF)
if(NOT AI_BMT_ENABLE_TENSORRT AND NOT AI_BMT_ENABLE_ONNXRUNTIME)
    message(FATAL_ERROR "Enable at least one inference backend")
endif()

# Use the JetPack TensorRT/CUDA runtime used to build the native Orin plans.
set(TENSORRT_INCLUDE_DIR "/usr/include/aarch64-linux-gnu" CACHE PATH "TensorRT headers")
set(TENSORRT_LIBRARY_DIR "/usr/lib/aarch64-linux-gnu" CACHE PATH "TensorRT runtime")
set(CUDAToolkit_ROOT "/usr/local/cuda" CACHE PATH "CUDA toolkit")
set(OpenCV_DIR "/usr/lib/cmake/opencv4" CACHE PATH "OpenCV SDK")
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(Threads REQUIRED)
if(AI_BMT_ENABLE_TENSORRT)
    find_package(CUDAToolkit REQUIRED)
    find_library(TENSORRT_NVINFER NAMES nvinfer libnvinfer.so.10 PATHS "${TENSORRT_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)
    find_library(TENSORRT_PLUGIN NAMES nvinfer_plugin libnvinfer_plugin.so.10 PATHS "${TENSORRT_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)
    if(NOT EXISTS "${TENSORRT_INCLUDE_DIR}/NvInfer.h")
        message(FATAL_ERROR "TensorRT headers missing: ${TENSORRT_INCLUDE_DIR}")
    endif()
endif()
set(GUI_LIBRARY "${AI_BMT_SDK}/build/libAI_BMT_GUI_Library.so")
if(NOT EXISTS "${GUI_LIBRARY}")
    message(FATAL_ERROR "Existing AI-BMT GUI SDK library is missing: ${GUI_LIBRARY}")
endif()

add_executable(AI_BMT_GUI_Submitter main.cpp)
target_include_directories(AI_BMT_GUI_Submitter PRIVATE
    "${AI_BMT_SDK}/include" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(AI_BMT_GUI_Submitter PRIVATE "${GUI_LIBRARY}" ${OpenCV_LIBS} Threads::Threads)
if(AI_BMT_ENABLE_TENSORRT)
    target_compile_definitions(AI_BMT_GUI_Submitter PRIVATE AI_BMT_ENABLE_TENSORRT)
    target_include_directories(AI_BMT_GUI_Submitter PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tensorrt" "${TENSORRT_INCLUDE_DIR}")
    target_link_libraries(AI_BMT_GUI_Submitter PRIVATE
        "${TENSORRT_NVINFER}" "${TENSORRT_PLUGIN}" CUDA::cudart)
else()
    # Keep the existing TensorRT executable when building CPU only.
    set_target_properties(AI_BMT_GUI_Submitter PROPERTIES OUTPUT_NAME AI_BMT_GUI_Submitter_CPU)
endif()
if(AI_BMT_ENABLE_ONNXRUNTIME)
    set(ONNXRUNTIME_ROOT "${AI_BMT_SDK}/third_party/onnxruntime" CACHE PATH "ONNX Runtime SDK")
    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
        PATHS "${ONNXRUNTIME_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
    find_library(ONNXRUNTIME_LIBRARY onnxruntime
        PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
    target_compile_definitions(AI_BMT_GUI_Submitter PRIVATE AI_BMT_ENABLE_ONNXRUNTIME)
    target_include_directories(AI_BMT_GUI_Submitter PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
    target_link_libraries(AI_BMT_GUI_Submitter PRIVATE "${ONNXRUNTIME_LIBRARY}")
    get_filename_component(ONNXRUNTIME_LIBRARY_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
endif()
target_link_options(AI_BMT_GUI_Submitter PRIVATE "-Wl,-rpath-link,${AI_BMT_SDK}/build/lib")
# The SDK has its own obsolete absolute RUNPATH. Make its Qt dependencies direct
# dependencies of this executable, so our bundled-Qt RPATH selects them first.
target_link_libraries(AI_BMT_GUI_Submitter PRIVATE "-Wl,--no-as-needed")
foreach(component Widgets Network Gui Core)
    set(qt_library "${AI_BMT_SDK}/build/lib/libQt6${component}.so.6")
    if(NOT EXISTS "${qt_library}")
        message(FATAL_ERROR "Bundled GUI Qt runtime is missing: ${qt_library}")
    endif()
    target_link_libraries(AI_BMT_GUI_Submitter PRIVATE "${qt_library}")
endforeach()
target_link_libraries(AI_BMT_GUI_Submitter PRIVATE "-Wl,--as-needed")

# The existing SDK ships Qt 6.7 in build/lib. RPATH must also resolve its
# transitive dependencies instead of accidentally loading system Qt 6.2.
target_link_options(AI_BMT_GUI_Submitter PRIVATE "-Wl,--disable-new-dtags")
if(NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
set_target_properties(AI_BMT_GUI_Submitter PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
    BUILD_RPATH "$ORIGIN;$ORIGIN/lib;${ONNXRUNTIME_LIBRARY_DIR};${AI_BMT_SDK}/build;${AI_BMT_SDK}/build/lib;${TENSORRT_LIBRARY_DIR};${CUDAToolkit_LIBRARY_DIR};/usr/local/lib"
    INSTALL_RPATH "$ORIGIN;$ORIGIN/lib;${ONNXRUNTIME_LIBRARY_DIR};${TENSORRT_LIBRARY_DIR};${CUDAToolkit_LIBRARY_DIR};/usr/local/lib")
