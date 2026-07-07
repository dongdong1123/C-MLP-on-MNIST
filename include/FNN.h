#ifndef FNN_NETWORK_H
#define FNN_NETWORK_H

#include "Matrix.h"
#include "DataLoader.h"
#include <vector>
#include <string>
#include <cstddef>

namespace fnn {

// 激活函数类型
enum class Activation {
    ReLU,
    Sigmoid,
    Tanh,
    Softmax
};

struct LayerConfig {
    std::size_t size;       // 该层神经元数
    Activation  act;        // 激活函数
};

struct Metrics {
    float loss = 0.0f;
    float accuracy = 0.0f;
};

// 全连接前馈神经网络 (MLP)。
// 支持任意隐藏层, 输出层用 Softmax + 交叉熵。
class Network {
public:
    // layers[0] 为输入层 (size = inputSize, act 忽略),
    // 最后一个为输出层 (act 应为 Softmax)。
    Network(const std::vector<LayerConfig>& layers, unsigned seed = 42);

    // 前向: 返回每层的激活输出 (含输入层), a.front()=输入, a.back()=softmax输出
    std::vector<Matrix> forward(const Matrix& x) const;

    // 单样本概率向量 (1 x numClasses)
    Matrix predictProb(const std::vector<float>& x) const;

    // 预测类别
    int predict(const std::vector<float>& x) const;

    // 训练: 小批量 SGD + 动量。返回每个 epoch 的 {trainLoss, trainAcc}。
    std::vector<Metrics> train(const Dataset& train, const Dataset& val,
                               int epochs, std::size_t batchSize,
                               float lr, float momentum = 0.9f,
                               float lrDecay = 1.0f);

    // 在整个数据集上评估 (分批计算, 避免内存爆炸)
    Metrics evaluate(const Dataset& ds, std::size_t batchSize = 1000) const;

    bool save(const std::string& path) const;
    bool load(const std::string& path);

    const std::vector<LayerConfig>& layers() const { return layers_; }

private:
    std::vector<LayerConfig> layers_;
    // 权重 W[i] (in_{i} x out_{i}), 偏置 b[i] (1 x out_{i})
    std::vector<Matrix> W_, b_;
    // 动量
    std::vector<Matrix> vW_, vb_;

    static Matrix applyActivation(const Matrix& z, Activation act);
    static Matrix applyActivationDeriv(const Matrix& a, const Matrix& z, Activation act);
};

} // namespace fnn

#endif // FNN_NETWORK_H
