#include <iostream>
#include <Eigen/Dense>
#include <random>
#include <chrono>

using namespace Eigen;
using namespace std;

// 生成人工数据集：y = Xw + b + 噪声
void generate_data(MatrixXd& X, VectorXd& y, VectorXd& w_true, double& b_true, 
                  int num_samples, int num_features, double noise_scale = 0.01) {
    // 随机生成真实权重和偏置
    random_device rd;
    mt19937 gen(rd());
    normal_distribution<double> dist_w(0.0, 0.01);  // 真实权重（小随机值）
    normal_distribution<double> dist_b(0.0, 0.01);  // 真实偏置

    w_true = VectorXd::Zero(num_features);
    for (int i = 0; i < num_features; ++i) {
        w_true(i) = dist_w(gen);
    }
    b_true = dist_b(gen);

    // 生成特征矩阵 X（每行一个样本）
    X = MatrixXd::Random(num_samples, num_features);  // 随机特征（[-1,1]）

    // 生成标签 y = Xw + b + 噪声
    y = X * w_true + VectorXd::Constant(num_samples, b_true);  // 无噪声标签
    normal_distribution<double> dist_noise(0.0, noise_scale);  // 高斯噪声
    for (int i = 0; i < num_samples; ++i) {
        y(i) += dist_noise(gen);
    }
}

// 线性回归模型：y = Xw + b
struct LinearRegression {
    VectorXd w;  // 权重
    double b;    // 偏置

    // 初始化模型参数
    LinearRegression(int num_features) {
        w = VectorXd::Zero(num_features);  // 权重初始化为0
        b = 0.0;                           // 偏置初始化为0
    }

    // 前向传播（预测）
    VectorXd forward(const MatrixXd& X) {
        return X * w + VectorXd::Constant(X.rows(), b);  // Xw + b
    }
};

// 均方误差损失
double mean_squared_error(const VectorXd& y_pred, const VectorXd& y_true) {
    return (y_pred - y_true).squaredNorm() / (2 * y_pred.size());  // 1/2 * 平均平方误差
}

int main() {
    // 1. 配置超参数
    int num_samples = 1000;    // 样本数
    int num_features = 2;      // 特征数
    double lr = 0.03;          // 学习率
    int epochs = 100;           // 训练轮数
    int batch_size = 10;       // 批次大小

    // 2. 生成数据集
    MatrixXd X(num_samples, num_features);
    VectorXd y(num_samples);
    VectorXd w_true(num_features);
    double b_true;
    generate_data(X, y, w_true, b_true, num_samples, num_features);
    cout << "真实权重: " << w_true.transpose() << endl;
    cout << "真实偏置: " << b_true << "\n" << endl;

    // 3. 初始化模型、优化器（这里用手动梯度下降）
    LinearRegression model(num_features);

    // 4. 训练模型
    auto start_time = chrono::high_resolution_clock::now();
    int num_batches = num_samples / batch_size;

    for (int epoch = 0; epoch < epochs; ++epoch) {
        // 打乱数据索引（模拟随机批次）
        vector<int> indices(num_samples);
        iota(indices.begin(), indices.end(), 0);
        shuffle(indices.begin(), indices.end(), mt19937(random_device{}()));

        double total_loss = 0.0;

        for (int batch = 0; batch < num_batches; ++batch) {
            // 提取当前批次数据
            MatrixXd X_batch(batch_size, num_features);
            VectorXd y_batch(batch_size);
            for (int i = 0; i < batch_size; ++i) {
                int idx = indices[batch * batch_size + i];
                X_batch.row(i) = X.row(idx);
                y_batch(i) = y(idx);
            }

            // 前向传播：计算预测值和损失
            VectorXd y_pred = model.forward(X_batch);
            double loss = mean_squared_error(y_pred, y_batch);
            total_loss += loss;

            // 反向传播：计算梯度
            VectorXd grad_y_pred = y_pred - y_batch;  // 损失对y_pred的梯度
            VectorXd grad_w = (X_batch.transpose() * grad_y_pred) / batch_size;  // 权重梯度
            double grad_b = grad_y_pred.mean();  // 偏置梯度（平均）

            // 参数更新（梯度下降）
            model.w -= lr * grad_w;
            model.b -= lr * grad_b;
        }

        // 输出当前轮次的平均损失
        double avg_loss = total_loss / num_batches;
        cout << "Epoch " << (epoch + 1) << "/" << epochs 
             << " - 平均损失: " << avg_loss << endl;
    }

    auto end_time = chrono::high_resolution_clock::now();
    chrono::duration<double> elapsed = end_time - start_time;

    // 5. 输出训练结果
    cout << "\n训练时间: " << elapsed.count() << "s" << endl;
    cout << "估计权重: " << model.w.transpose() << endl;
    cout << "估计偏置: " << model.b << endl;

    return 0;
}