#ifndef FNN_MATRIX_H
#define FNN_MATRIX_H

#include <vector>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <functional>

namespace fnn {

// 行主序二维矩阵。仅实现神经网络所需的最小运算子集。
class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols)
        : rows_(rows), cols_(cols), data_(rows * cols, 0.0f) {}

    static Matrix fromVector(std::vector<float> v, std::size_t rows, std::size_t cols) {
        if (v.size() != rows * cols)
            throw std::invalid_argument("fromVector: size mismatch");
        Matrix m(rows, cols);
        m.data_ = std::move(v);
        return m;
    }

    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }
    std::size_t size()  const { return data_.size(); }

    float  operator()(std::size_t i, std::size_t j) const { return data_[i * cols_ + j]; }
    float& operator()(std::size_t i, std::size_t j)       { return data_[i * cols_ + j]; }

    const std::vector<float>& data() const { return data_; }
          std::vector<float>& data()       { return data_; }

    void zero() { std::fill(data_.begin(), data_.end(), 0.0f); }

    // C = A(m,k) * B(k,n)
    static Matrix matmul(const Matrix& a, const Matrix& b) {
        if (a.cols_ != b.rows_)
            throw std::invalid_argument("matmul: dim mismatch " +
                std::to_string(a.rows_) + "x" + std::to_string(a.cols_) + " * " +
                std::to_string(b.rows_) + "x" + std::to_string(b.cols_));
        Matrix c(a.rows_, b.cols_);
        const float* A = a.data_.data();
        const float* B = b.data_.data();
        float*       C = c.data_.data();
        const std::size_t M = a.rows_, K = a.cols_, N = b.cols_;
        for (std::size_t i = 0; i < M; ++i) {
            const float* arow = A + i * K;
            float* crow = C + i * N;
            for (std::size_t k = 0; k < K; ++k) {
                const float aik = arow[k];
                const float* brow = B + k * N;
                for (std::size_t j = 0; j < N; ++j)
                    crow[j] += aik * brow[j];
            }
        }
        return c;
    }

    // 转置
    Matrix transpose() const {
        Matrix t(cols_, rows_);
        for (std::size_t i = 0; i < rows_; ++i)
            for (std::size_t j = 0; j < cols_; ++j)
                t(j, i) = (*this)(i, j);
        return t;
    }

    // 逐元素加(广播到同形状)
    Matrix operator+(const Matrix& o) const {
        Matrix r(*this);
        r += o;
        return r;
    }
    Matrix& operator+=(const Matrix& o) {
        if (rows_ != o.rows_ || cols_ != o.cols_)
            throw std::invalid_argument("operator+=: dim mismatch");
        for (std::size_t i = 0; i < data_.size(); ++i) data_[i] += o.data_[i];
        return *this;
    }

    // 标量运算
    Matrix operator*(float s) const {
        Matrix r(*this);
        for (auto& x : r.data_) x *= s;
        return r;
    }

    // 逐元素函数
    Matrix apply(std::function<float(float)> f) const {
        Matrix r(rows_, cols_);
        for (std::size_t i = 0; i < data_.size(); ++i) r.data_[i] = f(data_[i]);
        return r;
    }

private:
    std::size_t rows_ = 0, cols_ = 0;
    std::vector<float> data_;
};

} // namespace fnn

#endif // FNN_MATRIX_H
