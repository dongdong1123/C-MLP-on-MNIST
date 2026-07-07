#include "FNN.h"
#include "DataLoader.h"

#include <iostream>
#include <string>
#include <sstream>
#include <cstdlib>

using namespace fnn;

static void usage(const char* prog) {
    std::cerr << "Usage: " << prog << " [options]\n"
              << "Options:\n"
              << "  --data <dir>       MNIST jpg 目录 (默认 ./mnist_jpg)\n"
              << "  --epochs <n>       训练轮数 (默认 15)\n"
              << "  --batch <n>        批大小 (默认 100)\n"
              << "  --lr <f>           学习率 (默认 0.05)\n"
              << "  --hidden <n1,n2,.> 隐藏层大小, 逗号分隔 (默认 128,64)\n"
              << "  --model <path>     模型保存/加载路径 (默认 ./fnn_model.bin)\n"
              << "  --load             仅加载模型并测试\n"
              << "  --help             显示帮助\n";
}

int main(int argc, char** argv) {
    std::string dataDir = "./mnist_jpg";
    std::string modelPath = "./fnn_model.bin";
    std::string hiddenStr = "128,64";
    int epochs = 15;
    int batch = 100;
    float lr = 0.05f;
    bool onlyLoad = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "--data")    dataDir = next();
        else if (a == "--epochs")  epochs = std::atoi(next().c_str());
        else if (a == "--batch")   batch = std::atoi(next().c_str());
        else if (a == "--lr")      lr = std::atof(next().c_str());
        else if (a == "--model")   modelPath = next();
        else if (a == "--hidden")  hiddenStr = next();
        else if (a == "--load")    onlyLoad = true;
        else if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        else { std::cerr << "未知参数: " << a << "\n"; usage(argv[0]); return 1; }
    }

    // 解析隐藏层
    std::vector<LayerConfig> layers;
    layers.push_back({784, Activation::ReLU}); // input (act ignored)
    {
        std::string s = hiddenStr;
        for (char& c : s) if (c == ',') c = ' ';
        std::stringstream ss(s);
        std::size_t n;
        while (ss >> n) layers.push_back({n, Activation::ReLU});
    }
    layers.push_back({10, Activation::Softmax}); // output

    std::cout << "==== 全连接神经网络 (MLP) - MNIST ====\n";
    std::cout << "网络结构: ";
    for (std::size_t i = 0; i < layers.size(); ++i) {
        std::cout << layers[i].size;
        if (i + 1 < layers.size()) std::cout << " -> ";
    }
    std::cout << "\nepochs=" << epochs << " batch=" << batch
              << " lr=" << lr << " data=" << dataDir << "\n\n";

    Network net(layers);

    if (onlyLoad) {
        if (!net.load(modelPath)) {
            std::cerr << "加载模型失败: " << modelPath << "\n";
            return 1;
        }
        std::cout << "已加载模型: " << modelPath << "\n";
    } else {
        std::cout << "[1/3] 加载训练数据...\n";
        Dataset train = loadMnist(dataDir, "training");
        std::cout << "[2/3] 加载测试数据...\n";
        Dataset test  = loadMnist(dataDir, "test");
        if (train.samples.empty() || test.samples.empty()) {
            std::cerr << "数据加载失败, 请检查 --data 路径\n";
            return 1;
        }

        std::cout << "\n[3/3] 开始训练...\n";
        net.train(train, test, epochs, (std::size_t)batch, lr, 0.9f, 0.95f);

        if (!net.save(modelPath))
            std::cerr << "警告: 模型保存失败\n";
        else
            std::cout << "模型已保存: " << modelPath << "\n";
    }

    // 最终测试
    std::cout << "\n==== 最终测试 ====\n";
    Dataset test = loadMnist(dataDir, "test");
    Metrics m = net.evaluate(test);
    std::cout << "测试集  loss=" << m.loss
              << "  accuracy=" << m.accuracy
              << "  (" << int(m.accuracy * 100) << "%)\n";
    return 0;
}
