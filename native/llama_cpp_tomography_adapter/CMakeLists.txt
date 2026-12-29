cmake_minimum_required(VERSION 3.20)

project(ng_llama_tomography_adapter LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(LLAMA_CPP_ROOT "" CACHE PATH "Path to the pinned llama.cpp source checkout")
if(NOT LLAMA_CPP_ROOT)
  message(FATAL_ERROR "LLAMA_CPP_ROOT must name the pinned llama.cpp source checkout")
endif()

if(NOT TARGET llama)
  add_subdirectory("${LLAMA_CPP_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp")
endif()

add_executable(ng-llama-tomography-adapter main.cpp)
target_include_directories(
  ng-llama-tomography-adapter
  PRIVATE
    "${LLAMA_CPP_ROOT}/common"
    "${LLAMA_CPP_ROOT}/ggml/include"
    "${LLAMA_CPP_ROOT}/include"
)
target_link_libraries(ng-llama-tomography-adapter PRIVATE llama-common llama)
