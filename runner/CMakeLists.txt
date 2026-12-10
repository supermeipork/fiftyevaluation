cmake_minimum_required(VERSION 3.16)
project(confusion_transpose_d_npu_runner CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(OPP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../code/build/packages/vendors/confusion_transpose_d_custom"
    CACHE PATH "Built ConfusionTransposeD operator package root")

find_path(OP_INCLUDE aclnn_confusion_transpose_d.h
    PATHS "${OPP_ROOT}/op_api/include"
    NO_DEFAULT_PATH REQUIRED)
find_library(OP_LIBRARY cust_opapi
    PATHS "${OPP_ROOT}/op_api/lib"
    NO_DEFAULT_PATH REQUIRED)

add_executable(npu_runner npu_runner.cpp)
target_include_directories(npu_runner PRIVATE
    "${OP_INCLUDE}"
    "$ENV{ASCEND_HOME_PATH}/include"
)
target_link_libraries(npu_runner PRIVATE
    "${OP_LIBRARY}"
    "$ENV{ASCEND_HOME_PATH}/lib64/libascendcl.so"
    "$ENV{ASCEND_HOME_PATH}/lib64/libnnopbase.so"
    "$ENV{ASCEND_HOME_PATH}/lib64/libopapi.so"
)
target_compile_options(npu_runner PRIVATE -O2)
