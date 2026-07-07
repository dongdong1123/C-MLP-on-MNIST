#include "FNN.h"

#include <random>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <chrono>
#include <numeric>

namespace fnn {

// Xavier/He 初始化
Network::Network(const std::vector<LayerConfig>& layers, unsigned seed)
    : layers_(layers) {
    if (layers.size() < 2)
        throw std::invalid_argument("Network: at least input + output layer");

    std::mt19937 rng(seed);
    W_.reserve(layers.size() - 1);
    b_.reserve(layers.size() - 1);
    vW_.reserve(layers.size() - 1);
    vb_.reserve(layers.size() - 1);

    for (std::size_t i = 1; i < layers.size(); ++i) {
        std::size_t in = layers[i - 1].size;
        std::size_t out = layers[i].size;
        // He init for ReLU, Xavier-like otherwise
        float scale = std::sqrt(2.0f / float(in));
        if (layers[i].act != Activation::ReLU)
            scale = std::sqrt(1.0f / float(in));
        std::normal_distribution<float> nd(0.0f, scale);

        Matrix w(in, out);
        for (auto& v : w.data()) v = nd(rng);
        Matrix b(1, out); // zero bias

        W_.push_back(std::move(w));
        b_.push_back(std::move(b));
        vW_.emplace_back(in, out);
        vb_.emplace_back(1, out);
    }
}

Matrix Network::applyActivation(const Matrix& z, Activation act) {
    switch (act) {
        case Activation::ReLU:
            return z.apply([](float v){ return v > 0.0f ? v : 0.0f; });
        case Activation::Sigmoid:
            return z.apply([](float v){
                if (v < -60.0f) return 1e-26f;
                if (v > 60.0f)  return 1.0f - 1e-26f;
                return 1.0f / (1.0f + std::exp(-v));
            });
        case Activation::Tanh:
            return z.apply([](float v){ return std::tanh(v); });
        case Activation::Softmax: {
            // 沿每行(row-wise)做 softmax
            Matrix r(z.rows(), z.cols());
            for (std::size_t i = 0; i < z.rows(); ++i) {
                float mx = -1e30f;
                for (std::size_t j = 0; j < z.cols(); ++j)
                    mx = std::max(mx, z(i, j));
                float sum = 0.0f;
                for (std::size_t j = 0; j < z.cols(); ++j) {
                    float e = std::exp(z(i, j) - mx);
                    r(i, j) = e;
                    sum += e;
                }
                float inv = 1.0f / sum;
                for (std::size_t j = 0; j < z.cols(); ++j) r(i, j) *= inv;
            }
            return r;
        }
    }
    return z;
}

// 基于激活值 a 与线性输出 z 求激活函数对 z 的导数 (逐元素)
Matrix Network::applyActivationDeriv(const Matrix& a, const Matrix& z, Activation act) {
    switch (act) {
        case Activation::ReLU:
            return z.apply([](float v){ return v > 0.0f ? 1.0f : 0.0f; });
        case Activation::Sigmoid:
            return a.apply([](float s){ return s * (1.0f - s); });
        case Activation::Tanh:
            return a.apply([](float t){ return 1.0f - t * t; });
        case Activation::Softmax:
            // 与交叉熵合并处理, 这里返回 1
            return Matrix::fromVector(std::vector<float>(a.size(), 1.0f),
                                      a.rows(), a.cols());
    }
    return a;
}

std::vector<Matrix> Network::forward(const Matrix& x) const {
    std::vector<Matrix> a;
    a.reserve(layers_.size());
    a.push_back(x); // 输入
    for (std::size_t i = 0; i < W_.size(); ++i) {
        Matrix z = Matrix::matmul(a.back(), W_[i]);     // (B x out)
        // 加偏置 (广播每行)
        for (std::size_t r = 0; r < z.rows(); ++r)
            for (std::size_t c = 0; c < z.cols(); ++c)
                z(r, c) += b_[i](0, c);
        a.push_back(applyActivation(z, layers_[i + 1].act));
    }
    return a;
}

Matrix Network::predictProb(const std::vector<float>& x) const {
    Matrix xin = Matrix::fromVector(x, 1, x.size());
    auto a = forward(xin);
    return a.back();
}

int Network::predict(const std::vector<float>& x) const {
    auto p = predictProb(x);
    int best = 0;
    float bv = p(0, 0);
    for (std::size_t j = 1; j < p.cols(); ++j)
        if (p(0, j) > bv) { bv = p(0, j); best = (int)j; }
    return best;
}

std::vector<Metrics> Network::train(const Dataset& train, const Dataset& val,
                                    int epochs, std::size_t batchSize,
                                    float lr, float momentum, float lrDecay) {
    std::vector<Metrics> history;
    history.reserve(epochs);

    const std::size_t n = train.samples.size();
    std::vector<std::size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(123);

    for (int ep = 0; ep < epochs; ++ep) {
        auto t0 = std::chrono::steady_clock::now();
        std::shuffle(idx.begin(), idx.end(), rng);

        float curLr = lr * std::pow(lrDecay, ep);
        double epochLoss = 0.0;
        std::size_t correct = 0;

        for (std::size_t start = 0; start < n; start += batchSize) {
            std::size_t end = std::min(start + batchSize, n);
            std::size_t B = end - start;

            // 构建 batch 输入 X (B x inputSize) 与 one-hot Y (B x numClasses)
            Matrix X(B, train.inputSize);
            Matrix Y(B, train.numClasses);
            for (std::size_t i = 0; i < B; ++i) {
                const auto& s = train.samples[idx[start + i]];
                for (std::size_t j = 0; j < train.inputSize; ++j)
                    X(i, j) = s.pixels[j];
                Y(i, s.label) = 1.0f;
            }

            // ---- 前向 ----
            auto activations = forward(X); // a[0..L]
            const Matrix& out = activations.back();

            // 统计 loss (交叉熵) 与准确率
            for (std::size_t i = 0; i < B; ++i) {
                int lab = train.samples[idx[start + i]].label;
                float p = std::max(out(i, lab), 1e-12f);
                epochLoss += -std::log(p);
                int pred = 0; float bv = out(i, 0);
                for (std::size_t j = 1; j < train.numClasses; ++j)
                    if (out(i, j) > bv) { bv = out(i, j); pred = (int)j; }
                if (pred == lab) ++correct;
            }

            // ---- 反向 ----
            // 输出层: softmax + cross-entropy => dL/dz = out - Y
            std::vector<Matrix> grads(W_.size()); // 对 z 的梯度
            grads.back() = out;
            grads.back() += Y * -1.0f; // out - Y
            // 缩放到 batch
            float invB = 1.0f / float(B);

            // 隐藏层
            for (int l = (int)W_.size() - 2; l >= 0; --l) {
                // da = grads[l+1] * W[l+1]^T
                Matrix da = Matrix::matmul(grads[l + 1], W_[l + 1].transpose());
                // dz = da * act'(z)   (利用 activations[l+1] 的激活值)
                Matrix dz = applyActivationDeriv(activations[l + 1], activations[l + 1], layers_[l + 1].act);
                for (std::size_t i = 0; i < dz.size(); ++i) dz.data()[i] *= da.data()[i];
                grads[l] = std::move(dz);
            }

            // 参数更新 + 动量
            for (std::size_t l = 0; l < W_.size(); ++l) {
                // dW = a[l]^T * grads[l]
                Matrix dW = Matrix::matmul(activations[l].transpose(), grads[l]);
                // db = sum over batch of grads[l]
                Matrix db(1, grads[l].cols());
                for (std::size_t r = 0; r < grads[l].rows(); ++r)
                    for (std::size_t c = 0; c < grads[l].cols(); ++c)
                        db(0, c) += grads[l](r, c);

                // v = momentum*v - lr * (1/B) * grad
                for (std::size_t i = 0; i < vW_[l].size(); ++i)
                    vW_[l].data()[i] = momentum * vW_[l].data()[i] - curLr * invB * dW.data()[i];
                for (std::size_t i = 0; i < vb_[l].size(); ++i)
                    vb_[l].data()[i] = momentum * vb_[l].data()[i] - curLr * invB * db.data()[i];

                for (std::size_t i = 0; i < W_[l].size(); ++i) W_[l].data()[i] += vW_[l].data()[i];
                for (std::size_t i = 0; i < b_[l].size(); ++i) b_[l].data()[i] += vb_[l].data()[i];
            }
        }

        Metrics m;
        m.loss = float(epochLoss / n);
        m.accuracy = float(correct) / float(n);

        Metrics vm = evaluate(val);
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();

        std::cout << "Epoch " << (ep + 1) << "/" << epochs
                  << "  lr=" << curLr
                  << "  train_loss=" << m.loss
                  << "  train_acc=" << m.accuracy
                  << "  val_loss=" << vm.loss
                  << "  val_acc=" << vm.accuracy
                  << "  (" << sec << "s)" << std::endl;
        history.push_back(m);
    }
    return history;
}

Metrics Network::evaluate(const Dataset& ds, std::size_t batchSize) const {
    Metrics m;
    const std::size_t n = ds.samples.size();
    if (n == 0) return m;
    double loss = 0.0;
    std::size_t correct = 0;
    for (std::size_t start = 0; start < n; start += batchSize) {
        std::size_t end = std::min(start + batchSize, n);
        std::size_t B = end - start;
        Matrix X(B, ds.inputSize);
        for (std::size_t i = 0; i < B; ++i) {
            const auto& s = ds.samples[start + i];
            for (std::size_t j = 0; j < ds.inputSize; ++j)
                X(i, j) = s.pixels[j];
        }
        auto a = forward(X);
        const Matrix& out = a.back();
        for (std::size_t i = 0; i < B; ++i) {
            int lab = ds.samples[start + i].label;
            float p = std::max(out(i, lab), 1e-12f);
            loss += -std::log(p);
            int pred = 0; float bv = out(i, 0);
            for (std::size_t j = 1; j < ds.numClasses; ++j)
                if (out(i, j) > bv) { bv = out(i, j); pred = (int)j; }
            if (pred == lab) ++correct;
        }
    }
    m.loss = float(loss / n);
    m.accuracy = float(correct) / float(n);
    return m;
}

bool Network::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    // header: numLayers
    std::size_t nl = layers_.size();
    f.write(reinterpret_cast<const char*>(&nl), sizeof(nl));
    for (const auto& lc : layers_) {
        f.write(reinterpret_cast<const char*>(&lc.size), sizeof(lc.size));
        int a = (int)lc.act; f.write(reinterpret_cast<const char*>(&a), sizeof(a));
    }
    for (std::size_t i = 0; i + 1 < layers_.size(); ++i) {
        const auto& w = W_[i]; const auto& b = b_[i];
        f.write(reinterpret_cast<const char*>(w.data().data()), w.size() * sizeof(float));
        f.write(reinterpret_cast<const char*>(b.data().data()), b.size() * sizeof(float));
    }
    return (bool)f;
}

bool Network::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::size_t nl = 0;
    f.read(reinterpret_cast<char*>(&nl), sizeof(nl));
    if (nl != layers_.size()) return false;
    for (std::size_t i = 0; i < nl; ++i) {
        std::size_t sz; int a;
        f.read(reinterpret_cast<char*>(&sz), sizeof(sz));
        f.read(reinterpret_cast<char*>(&a), sizeof(a));
        if (sz != layers_[i].size) return false;
        layers_[i].act = (Activation)a;
    }
    for (std::size_t i = 0; i + 1 < nl; ++i) {
        f.read(reinterpret_cast<char*>(W_[i].data().data()), W_[i].size() * sizeof(float));
        f.read(reinterpret_cast<char*>(b_[i].data().data()), b_[i].size() * sizeof(float));
    }
    return (bool)f;
}

} // namespace fnn
