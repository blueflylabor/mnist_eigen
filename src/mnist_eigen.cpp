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

// 跨平台字节序转换（替换__builtin_bswap32，支持所有编译器）
uint32_t swap_endian(uint32_t val) {
    return ((val << 24) & 0xFF000000) |
           ((val <<  8) & 0x00FF0000) |
           ((val >>  8) & 0x0000FF00) |
           ((val >> 24) & 0x000000FF);
}

// 读取MNIST图像数据
vector<MatrixXd> read_mnist_images(const string& filename, int& num_images, int& rows, int& cols) {
    ifstream file(filename, ios::binary);
    if (!file.is_open()) {
        throw runtime_error("无法打开图像文件: " + filename);  // 补充具体文件名
    }

    uint32_t magic_number;  // 使用uint32_t确保类型大小一致
    file.read(reinterpret_cast<char*>(&magic_number), sizeof(magic_number));
    magic_number = swap_endian(magic_number);  // 使用跨平台转换函数

    uint32_t temp_num, temp_rows, temp_cols;
    file.read(reinterpret_cast<char*>(&temp_num), sizeof(temp_num));
    num_images = swap_endian(temp_num);

    file.read(reinterpret_cast<char*>(&temp_rows), sizeof(temp_rows));
    rows = swap_endian(temp_rows);

    file.read(reinterpret_cast<char*>(&temp_cols), sizeof(temp_cols));
    cols = swap_endian(temp_cols);

    vector<MatrixXd> images;
    images.reserve(num_images);

    int image_size = rows * cols;
    vector<unsigned char> buffer(image_size);

    for (int i = 0; i < num_images; ++i) {
        file.read(reinterpret_cast<char*>(buffer.data()), image_size);
        MatrixXd img(1, image_size);
        for (int j = 0; j < image_size; ++j) {
            img(0, j) = static_cast<double>(buffer[j]) / 255.0;  // 归一化到[0,1]
        }
        images.push_back(img);
    }

    return images;
}

// 读取MNIST标签数据
vector<MatrixXd> read_mnist_labels(const string& filename, int& num_labels) {
    ifstream file(filename, ios::binary);
    if (!file.is_open()) {
        throw runtime_error("无法打开标签文件: " + filename);  // 补充具体文件名
    }

    uint32_t magic_number;
    file.read(reinterpret_cast<char*>(&magic_number), sizeof(magic_number));
    magic_number = swap_endian(magic_number);

    uint32_t temp_num;
    file.read(reinterpret_cast<char*>(&temp_num), sizeof(temp_num));
    num_labels = swap_endian(temp_num);

    vector<MatrixXd> labels;
    labels.reserve(num_labels);

    for (int i = 0; i < num_labels; ++i) {
        unsigned char label;
        file.read(reinterpret_cast<char*>(&label), sizeof(label));
        MatrixXd one_hot(1, 10);  // MNIST有10个类别(0-9)
        one_hot.setZero();
        one_hot(0, static_cast<int>(label)) = 1.0;
        labels.push_back(one_hot);
    }

    return labels;
}

// Sigmoid激活函数
MatrixXd sigmoid(const MatrixXd& x) {
    return 1.0 / (1.0 + (-x).array().exp());
}

// Sigmoid导数
MatrixXd sigmoid_derivative(const MatrixXd& x) {
    MatrixXd s = sigmoid(x);
    return s.array() * (1.0 - s.array());
}

// Softmax激活函数
MatrixXd softmax(const MatrixXd& x) {
    MatrixXd exp_x = x.array().exp();
    return exp_x.array() / exp_x.rowwise().sum().replicate(1, x.cols()).array();
}

// 交叉熵损失
double cross_entropy_loss(const MatrixXd& y_pred, const MatrixXd& y_true) {
    const double epsilon = 1e-10;
    return -((y_true.array() * (y_pred.array() + epsilon).log()).sum()) / y_pred.rows();
}

class NeuralNetwork {
private:
    MatrixXd W1, b1, W2, b2;  // 权重和偏置
    double learning_rate;

public:
    NeuralNetwork(int input_size, int hidden_size, int output_size, double lr)
        : learning_rate(lr) {
        // 随机初始化权重和偏置
        random_device rd;
        mt19937 gen(rd());
        normal_distribution<double> dist(0.0, 0.01);

        W1 = MatrixXd::Zero(hidden_size, input_size);
        b1 = MatrixXd::Zero(hidden_size, 1);
        W2 = MatrixXd::Zero(output_size, hidden_size);
        b2 = MatrixXd::Zero(output_size, 1);

        // 填充随机值
        for (int i = 0; i < W1.rows(); ++i)
            for (int j = 0; j < W1.cols(); ++j)
                W1(i, j) = dist(gen);

        for (int i = 0; i < b1.rows(); ++i)
            b1(i, 0) = dist(gen);

        for (int i = 0; i < W2.rows(); ++i)
            for (int j = 0; j < W2.cols(); ++j)
                W2(i, j) = dist(gen);

        for (int i = 0; i < b2.rows(); ++i)
            b2(i, 0) = dist(gen);
    }

    // 前向传播
    void forward(const MatrixXd& X, MatrixXd& z1, MatrixXd& a1, MatrixXd& z2, MatrixXd& a2) {
        z1 = W1 * X.transpose() + b1.replicate(1, X.rows());
        a1 = sigmoid(z1);
        z2 = W2 * a1 + b2.replicate(1, X.rows());
        a2 = softmax(z2);
    }

    // 训练函数
    void train(const vector<MatrixXd>& X_train, const vector<MatrixXd>& y_train, 
               int epochs, int batch_size) {
        int num_samples = X_train.size();
        int num_batches = num_samples / batch_size;

        for (int epoch = 0; epoch < epochs; ++epoch) {
            double total_loss = 0.0;
            auto start_time = chrono::high_resolution_clock::now();

            // 随机打乱数据
            vector<int> indices(num_samples);
            iota(indices.begin(), indices.end(), 0);
            shuffle(indices.begin(), indices.end(), mt19937(random_device{}()));

            for (int batch = 0; batch < num_batches; ++batch) {
                // 构建批次数据
                MatrixXd X_batch(batch_size, X_train[0].cols());
                MatrixXd y_batch(batch_size, y_train[0].cols());

                for (int i = 0; i < batch_size; ++i) {
                    int idx = indices[batch * batch_size + i];
                    X_batch.row(i) = X_train[idx];
                    y_batch.row(i) = y_train[idx];
                }

                // 前向传播
                MatrixXd z1, a1, z2, a2;
                forward(X_batch, z1, a1, z2, a2);

                // 计算损失
                total_loss += cross_entropy_loss(a2.transpose(), y_batch);

                // 反向传播
                MatrixXd delta2 = a2 - y_batch.transpose();
                MatrixXd dW2 = (delta2 * a1.transpose()) / batch_size;
                MatrixXd db2 = delta2.rowwise().mean();

                MatrixXd delta1 = (W2.transpose() * delta2).array() * sigmoid_derivative(z1).array();
                MatrixXd dW1 = (delta1 * X_batch) / batch_size;
                MatrixXd db1 = delta1.rowwise().mean();

                // 更新权重和偏置
                W1 -= learning_rate * dW1;
                b1 -= learning_rate * db1;
                W2 -= learning_rate * dW2;
                b2 -= learning_rate * db2;
            }

            // 计算准确率
            double accuracy = evaluate(X_train, y_train);
            
            auto end_time = chrono::high_resolution_clock::now();
            chrono::duration<double> elapsed = end_time - start_time;

            cout << "Epoch " << (epoch + 1) << "/" << epochs 
                 << " - 损失: " << (total_loss / num_batches) 
                 << " - 准确率: " << accuracy * 100 << "% "
                 << " - 耗时: " << elapsed.count() << "s" << endl;
        }
    }

    // 评估函数
    double evaluate(const vector<MatrixXd>& X, const vector<MatrixXd>& y) {
        int correct = 0;
        int total = X.size();

        for (int i = 0; i < total; ++i) {
            MatrixXd z1, a1, z2, a2;
            forward(X[i], z1, a1, z2, a2);
            
            int pred;
            a2.transpose().row(0).maxCoeff(&pred);
            
            int true_label;
            y[i].row(0).maxCoeff(&true_label);
            
            if (pred == true_label) correct++;
        }

        return static_cast<double>(correct) / total;
    }

    // 预测单个样本
    int predict(const MatrixXd& x) {
        MatrixXd z1, a1, z2, a2;
        forward(x, z1, a1, z2, a2);
        
        int pred;
        a2.transpose().row(0).maxCoeff(&pred);
        return pred;
    }
};

int main() {
    try {
        // 设置中文字体支持（控制台）
        setlocale(LC_ALL, "");

        cout << "正在加载MNIST数据集..." << endl;

        // 读取数据（使用CMake定义的路径宏，适配项目结构）
        string data_path;
#ifdef MNIST_DATA_PATH
        data_path = MNIST_DATA_PATH;  // CMake传递的路径
#else
        data_path = "";  // 默认为当前目录
#endif

        // 读取训练数据
        int train_num, rows, cols;
        vector<MatrixXd> X_train = read_mnist_images(data_path + "train-images-idx3-ubyte", train_num, rows, cols);
        int train_labels_num;
        vector<MatrixXd> y_train = read_mnist_labels(data_path + "train-labels-idx1-ubyte", train_labels_num);

        // 读取测试数据
        int test_num;
        vector<MatrixXd> X_test = read_mnist_images(data_path + "t10k-images-idx3-ubyte", test_num, rows, cols);
        int test_labels_num;
        vector<MatrixXd> y_test = read_mnist_labels(data_path + "t10k-labels-idx1-ubyte", test_labels_num);

        cout << "加载完成! 训练集: " << train_num << "个样本, 测试集: " << test_num << "个样本" << endl;

        // 创建神经网络 (输入: 28*28=784, 隐藏层: 128, 输出: 10)
        NeuralNetwork nn(rows * cols, 128, 10, 0.1);

        // 训练网络
        cout << "开始训练..." << endl;
        nn.train(X_train, y_train, 10, 64);  // 10个epochs，批次大小64

        // 测试集评估
        cout << "测试集评估: " << endl;
        double test_accuracy = nn.evaluate(X_test, y_test);
        cout << "测试集准确率: " << test_accuracy * 100 << "%" << endl;

        // 随机测试5个样本
        cout << "\n随机测试5个样本: " << endl;
        random_device rd;
        mt19937 gen(rd());
        uniform_int_distribution<> dist(0, test_num - 1);
        
        for (int i = 0; i < 5; ++i) {
            int idx = dist(gen);
            int pred = nn.predict(X_test[idx]);
            int true_label;
            y_test[idx].row(0).maxCoeff(&true_label);
            cout << "样本 " << idx << ": 预测为 " << pred << ", 实际为 " << true_label 
                 << (pred == true_label ? " ✔️" : " ❌") << endl;
        }

    } catch (const exception& e) {
        cerr << "错误: " << e.what() << endl;
        return 1;
    }

    return 0;
}