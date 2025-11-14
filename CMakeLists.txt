cmake_minimum_required(VERSION 3.10)
project(MNIST_Eigen LANGUAGES CXX)

# 设置C++标准
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 优化选项
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")

# 查找Eigen库
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
if(EIGEN3_FOUND)
    message(STATUS "Eigen3 found at: ${EIGEN3_INCLUDE_DIR}")
else()
    message(FATAL_ERROR "Eigen3 not found! Please install Eigen3 first.")
endif()

# 添加可执行文件
add_executable(mnist_eigen src/mnist_eigen.cpp)
add_executable(test_eigen test/test_eigen.cpp)
add_executable(linear_regression_eigen test/linear_regression_eigen.cpp)

# 链接Eigen库（Eigen是头文件库，这里主要是添加包含路径）
target_link_libraries(mnist_eigen PRIVATE Eigen3::Eigen)
target_link_libraries(test_eigen PRIVATE Eigen3::Eigen)
target_link_libraries(linear_regression_eigen PRIVATE Eigen3::Eigen)

# 设置数据集路径（可选，在代码中可通过宏定义访问）
target_compile_definitions(mnist_eigen PRIVATE 
    MNIST_DATA_PATH="${CMAKE_CURRENT_SOURCE_DIR}/data/"
)