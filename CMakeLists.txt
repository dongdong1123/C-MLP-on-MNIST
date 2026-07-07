cmake_minimum_required(VERSION 3.10)
project(FNN_MNIST CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 性能优化
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")

# OpenMP (可选, 仅用于 stb_image 已无大用, 此处保留开关)
find_package(OpenMP)

include_directories(${CMAKE_SOURCE_DIR}/include
                    ${CMAKE_SOURCE_DIR}/third_party)

add_executable(fnn
    src/main.cpp
    src/FNN.cpp
    src/DataLoader.cpp
)

if(OpenMP_FOUND)
    target_link_libraries(fnn PRIVATE OpenMP::OpenMP_CXX)
endif()

# 默认数据目录指向源码同级
target_compile_definitions(fnn PRIVATE)
