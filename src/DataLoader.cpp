#include "DataLoader.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#include "stb_image.h"

#include <filesystem>
#include <iostream>
#include <algorithm>
#include <cctype>

namespace fnn {

// 从文件名 "training_12345_7.jpg" 中解析出 label (最后一个数字段)
static int parseLabel(const std::string& stem) {
    // 取最后一个 '_' 之后的部分
    auto pos = stem.rfind('_');
    if (pos == std::string::npos) return -1;
    std::string s = stem.substr(pos + 1);
    if (s.empty()) return -1;
    for (char c : s) if (!std::isdigit((unsigned char)c)) return -1;
    return std::stoi(s);
}

Dataset loadMnist(const std::string& dir, const std::string& prefix,
                  std::size_t maxCount) {
    namespace fs = std::filesystem;
    Dataset ds;
    ds.inputSize = 28 * 28;
    ds.numClasses = 10;

    std::vector<fs::path> files;
    for (auto& e : fs::directory_iterator(dir)) {
        if (!e.is_regular_file()) continue;
        auto name = e.path().filename().string();
        if (name.rfind(prefix + "_", 0) != 0) continue;
        if (e.path().extension() != ".jpg") continue;
        files.push_back(e.path());
    }
    // 按 idx 排序, 保证可复现
    std::sort(files.begin(), files.end());

    if (maxCount > 0 && files.size() > maxCount) files.resize(maxCount);

    std::size_t loaded = 0, failed = 0;
    for (const auto& path : files) {
        int label = parseLabel(path.stem().string());
        if (label < 0 || label > 9) { ++failed; continue; }

        int w = 0, h = 0, c = 0;
        // force 1 channel (grayscale)
        unsigned char* img = stbi_load(path.c_str(), &w, &h, &c, 1);
        if (!img) { ++failed; continue; }

        if (w != 28 || h != 28) { stbi_image_free(img); ++failed; continue; }

        Sample s;
        s.label = label;
        s.pixels.resize(28 * 28);
        for (int i = 0; i < 28 * 28; ++i)
            s.pixels[i] = img[i] / 255.0f;
        stbi_image_free(img);

        ds.samples.push_back(std::move(s));
        ++loaded;
    }

    std::cout << "[DataLoader] " << prefix << ": loaded " << loaded
              << " samples" << (failed ? (", skipped " + std::to_string(failed)) : "")
              << " from " << dir << std::endl;
    return ds;
}

} // namespace fnn
