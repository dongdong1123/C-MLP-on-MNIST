# FNN — C++ 全连接神经网络 (MLP) on MNIST

从零用 C++17 实现的全连接前馈神经网络 (多层感知机), 不依赖任何深度学习框架, 在 MNIST 上达到 **98.1%** 测试准确率。

## 特性

- 纯 C++ 实现: 矩阵运算、前向传播、反向传播、SGD+动量优化器
- 支持 ReLU / Sigmoid / Tanh / Softmax 激活函数
- 交叉熵损失 + Softmax 输出层
- 小批量 SGD + 动量 + 学习率衰减
- 模型二进制保存/加载
- 单头文件 `stb_image.h` 解码 JPEG, 无外部依赖

## 目录结构

```
FNN/
├── CMakeLists.txt
├── include/
│   ├── Matrix.h         # 行主序矩阵 + 基本运算
│   ├── FNN.h            # 神经网络类
│   └── DataLoader.h     # MNIST JPG 加载器
├── src/
│   ├── FNN.cpp
│   ├── DataLoader.cpp
│   └── main.cpp
├── third_party/
│   └── stb_image.h      # JPEG 解码 (public domain)
└── mnist_jpg/           # 数据集 (70000 张 28x28 灰度 jpg)
```

## 数据集

MNIST 的 JPG 版本, 文件名格式: `{training|test}_{index}_{label}.jpg`
- 60000 张训练 + 10000 张测试
- 28×28 灰度

## 编译

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

## 训练与测试

```bash
# 默认配置: 网络 784-128-64-10, 15 epoch, batch=100, lr=0.05
./build/fnn

# 自定义
./build/fnn --epochs 20 --batch 128 --lr 0.03 --hidden 256,128,64

# 仅加载已训练模型并测试
./build/fnn --load --model ./fnn_model.bin
```

### 命令行参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--data <dir>` | `./mnist_jpg` | 数据目录 |
| `--epochs <n>` | 15 | 训练轮数 |
| `--batch <n>` | 100 | 批大小 |
| `--lr <f>` | 0.05 | 初始学习率 |
| `--hidden <n1,n2,...>` | 128,64 | 隐藏层大小 |
| `--model <path>` | `./fnn_model.bin` | 模型路径 |
| `--load` | - | 跳过训练, 直接加载模型测试 |

## 结果

默认配置 (784-128-64-10, 15 epoch):

```
Epoch 15/15  train_loss=0.0021  train_acc=99.99%  val_acc=98.1%
测试集  loss=0.079  accuracy=98.11%  (98%)
```

单 epoch 约 0.8s (16 核 CPU, 60000 样本), 完整 15 epoch 约 12s。

## 实现要点

- **初始化**: He 初始化 (ReLU 层) / Xavier 初始化 (其他)
- **前向**: `z = aW + b`, 按层应用激活
- **反向**: 输出层 `dz = softmax - Y` (交叉熵与 softmax 合并), 隐藏层链式求导
- **优化**: 动量 `v = 0.9v - lr·grad/B`, 参数 `θ += v`, 学习率每 epoch 衰减 0.95
- **批处理**: 一次前向计算整个 batch, 矩阵化提升效率
