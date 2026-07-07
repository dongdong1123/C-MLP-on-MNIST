#ifndef FNN_DATA_LOADER_H
#define FNN_DATA_LOADER_H

#include <string>
#include <vector>
#include <cstddef>

namespace fnn {

struct Sample {
    std::vector<float> pixels;  // 28*28=784, 归一化到 [0,1]
    int label = 0;              // 0..9
};

struct Dataset {
    std::vector<Sample> samples;
    std::size_t inputSize = 0;
    std::size_t numClasses = 10;
};

// 扫描 mnist_jpg 目录, 文件名格式: {training|test}_{idx}_{label}.jpg
Dataset loadMnist(const std::string& dir, const std::string& prefix,
                  std::size_t maxCount = 0);

} // namespace fnn

#endif // FNN_DATA_LOADER_H
