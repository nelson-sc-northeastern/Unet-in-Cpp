// Runs the trained U-Net on an input image and saves the predicted mask.
//
// Usage: ./infer <model.bin> <input_image> <output_dir> [imageSize]
#include "tensor.h"
#include "unet.h"
#include "data.h"

#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <model.bin> <input_image> <output_dir> [imageSize]\n";
        return 1;
    }
    std::string modelPath = argv[1];
    std::string imagePath = argv[2];
    std::string outDir = argv[3];
    int imageSize = argc > 4 ? std::atoi(argv[4]) : 64; // must match the size the model was trained at

    fs::create_directories(outDir);

    cv::Mat original = cv::imread(imagePath, cv::IMREAD_GRAYSCALE);
    if (original.empty()) {
        std::cerr << "Could not read image: " << imagePath << "\n";
        return 1;
    }

    cv::Mat resized;
    cv::resize(original, resized, cv::Size(imageSize, imageSize));

    std::mt19937 rng(0); // unused for inference, just needed to construct layers before load() overwrites weights
    UNet net(1, rng);
    net.load(modelPath);

    Tensor input = matToTensor(resized);
    Tensor pred = net.forward(input);

    cv::Mat predMat = tensorToMat(pred);
    cv::Mat predBinary;
    cv::threshold(predMat, predBinary, 127, 255, cv::THRESH_BINARY);

    // Resize the mask back up to the original image resolution.
    cv::Mat maskFullSize;
    cv::resize(predBinary, maskFullSize, original.size(), 0, 0, cv::INTER_NEAREST);

    // Build a colour overlay: original image with the predicted foreground
    // tinted red, for easy visual inspection.
    cv::Mat colorImg;
    cv::cvtColor(original, colorImg, cv::COLOR_GRAY2BGR);
    cv::Mat overlay = colorImg.clone();
    overlay.setTo(cv::Scalar(0, 0, 255), maskFullSize);
    cv::Mat blended;
    cv::addWeighted(colorImg, 0.5, overlay, 0.5, 0, blended);

    cv::imwrite(outDir + "/mask.png", maskFullSize);
    cv::imwrite(outDir + "/overlay.png", blended);

    std::cout << "Wrote " << outDir << "/mask.png and " << outDir << "/overlay.png\n";
    return 0;
}
