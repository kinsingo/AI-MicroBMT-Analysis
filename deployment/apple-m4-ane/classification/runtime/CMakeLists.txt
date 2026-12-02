cmake_minimum_required(VERSION 3.21)
set(AI_BMT_SDK "" CACHE PATH "Root of the matching AI-BMT GUI SDK containing include/ and build/")

# Build and run the GUI from the supplied build/ directory.
set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "Minimum supported macOS version")
set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Apple Silicon architecture")
project(AI_BMT_GUI_Submitter_App VERSION 0.2 LANGUAGES CXX OBJCXX)

if(NOT APPLE)
    message(FATAL_ERROR "This native Core ML executable requires macOS on Apple Silicon")
endif()
if(CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS "15.0")
    message(FATAL_ERROR "Core ML W8A8 requires deployment target macOS 15.0 or later")
endif()
if(NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
    message(FATAL_ERROR "Use CMAKE_OSX_ARCHITECTURES=arm64 with the supplied GUI library")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(OPENCV4 REQUIRED opencv4)
foreach(component core imgproc imgcodecs)
    find_library(OPENCV_${component}_LIBRARY NAMES opencv_${component}
        HINTS ${OPENCV4_LIBRARY_DIRS} REQUIRED)
    list(APPEND COREML_OPENCV_LIBRARIES "${OPENCV_${component}_LIBRARY}")
endforeach()
find_library(COREML_FRAMEWORK CoreML REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
set(AI_BMT_GUI_LIBRARY_DIR "${AI_BMT_SDK}/build/lib" CACHE PATH
    "Directory with the AI-BMT GUI dylib and Qt frameworks")
if(NOT EXISTS "${AI_BMT_GUI_LIBRARY_DIR}/libAI_BMT_GUI_Library.dylib")
    message(FATAL_ERROR "Missing ${AI_BMT_GUI_LIBRARY_DIR}/libAI_BMT_GUI_Library.dylib")
endif()

add_executable(AI_BMT_GUI_Submitter main.cpp coreml_runner.mm)
target_include_directories(AI_BMT_GUI_Submitter PRIVATE "${AI_BMT_SDK}/include")
target_include_directories(AI_BMT_GUI_Submitter SYSTEM PRIVATE ${OPENCV4_INCLUDE_DIRS})
target_compile_options(AI_BMT_GUI_Submitter PRIVATE
    -Wall -Wextra "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
target_link_libraries(AI_BMT_GUI_Submitter PRIVATE
    "${AI_BMT_GUI_LIBRARY_DIR}/libAI_BMT_GUI_Library.dylib"
    ${COREML_OPENCV_LIBRARIES} "${COREML_FRAMEWORK}" "${FOUNDATION_FRAMEWORK}")
set_target_properties(AI_BMT_GUI_Submitter PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "${AI_BMT_GUI_LIBRARY_DIR}"
    INSTALL_RPATH "@executable_path/lib;@executable_path/../lib;${AI_BMT_GUI_LIBRARY_DIR}"
    INSTALL_RPATH_USE_LINK_PATH TRUE
    MACOSX_RPATH TRUE)
message(STATUS "Native Core ML: CPU+ANE permitted, GPU excluded; no ONNX Runtime link")
