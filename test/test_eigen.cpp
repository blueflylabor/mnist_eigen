#include <iostream>
#include <fstream>
#include <vector>
#include <Eigen/Dense>
#include <random>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <numeric>  // 补充iota函数需要的头文件
#include <cstdint>  // 用于固定大小整数类型

using namespace Eigen;
using namespace std;


int main(){
    cout << "Eigen 测试程序运行成功！" << endl;
    MatrixXd mat1(2,2);
    mat1 << 1, 2,
           3, 4;
    cout << "矩阵内容：" << endl << mat1 << endl;
    MatrixXd mat2(2,2);
    mat2 << 1, 2,
           3, 4;
    cout << "矩阵内容：" << endl << mat2 << endl;
    MatrixXd mat3 = mat1 * mat2;
    cout << "矩阵乘积：" << endl << mat3 << endl;

    Matrix3d Z = Matrix3d::Zero();      // 全零矩阵
    Matrix3d O = Matrix3d::Ones();      // 全1矩阵
    Matrix3d I = Matrix3d::Identity();  // 单位矩阵（对角线为1，其余为0）
    MatrixXd R = MatrixXd::Random(2, 3); // 随机矩阵（元素在[-1,1]之间）
    cout << "全零矩阵 Z:\n" << Z << endl;
    cout << "全1矩阵 O:\n" << O << endl;
    cout << "单位矩阵 I:\n" << I << endl;
    cout << "随机矩阵 R:\n" << R << endl;
    MatrixXd A(2, 2), B(2, 2), C(2, 2);
    A << 1, 2, 3, 4;
    B << 5, 6, 7, 8;

    C = A + B;  // 矩阵加法（对应元素相加）
    C = A - B;  // 矩阵减法
    C = A * 2;  // 标量乘法（所有元素乘2）
    C = A / 2;  // 标量除法
    cout << "矩阵加法 A + B:\n" << C << endl;
    cout << "矩阵减法 A - B:\n" << C << endl;
    cout << "标量乘法 A * 2:\n" << C << endl;
    cout << "标量除法 A / 2:\n" << C << endl;
    
        // 矩阵乘法（A的列数必须等于B的行数）
    MatrixXd D = A * B;  // 2x2 乘以 2x2 → 2x2

    // 矩阵与向量乘法（矩阵列数 = 向量维度）
    VectorXd v(2), w(2);
    v << 1, 2;
    w = A * v;  // 2x2 矩阵 × 2维列向量 → 2维列向量
    cout << "矩阵乘法 A * B:\n" << D << endl;
    cout << "矩阵与向量乘法 A * v:\n" << w << endl;
    return 0;
}