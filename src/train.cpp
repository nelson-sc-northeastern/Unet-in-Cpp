// Trains the from-scratch U-Net on a synthetic "segment the shapes" dataset.
//
// Usage: ./train [imageSize] [numTrain] [numVal] [epochs] [lr] [outDir]
// All arguments are optional; sensible defaults are used otherwise.
#include "tensor.h"
#include "layers.h"
#include "unet.h"
#include "loss.h"
#include "optimizer.h"
#include "data.h"

#include <opencv2/opencv.hpp>
#include <iostream>
#include <numeric>
#include <algorithm>
#include <filesystem>
#include <chrono>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    int imageSize = argc > 1 ? std::atoi(argv[1]) : 64;
    int numTrain  = argc > 2 ? std::atoi(argv[2]) : 60;
    int numVal    = argc > 3 ? std::atoi(argv[3]) : 12;
    int epochs    = argc > 4 ? std::atoi(argv[4]) : 25;
    float lr      = argc > 5 ? std::atof(argv[5]) : 1e-3f;
    std::string outDir = argc > 6 ? argv[6] : "output";

    fs::create_directories(outDir);
    fs::create_directories(outDir + "/samples");

    std::mt19937 rng(1234);

    std::cout << "Generating " << numTrain << " training and " << numVal
              << " validation synthetic images at " << imageSize << "x" << imageSize << "...\n";

    std::vector<SyntheticSample> trainSet, valSet;
    for (int i = 0; i < numTrain; ++i) trainSet.push_back(generateSyntheticSample(imageSize, rng));
    for (int i = 0; i < numVal; ++i)   valSet.push_back(generateSyntheticSample(imageSize, rng));

    // Save a few examples so the user can see what the network is learning from.
    for (int i = 0; i < std::min(5, numTrain); ++i) {
        cv::imwrite(outDir + "/samples/train_" + std::to_string(i) + "_image.png", trainSet[i].image);
        cv::imwrite(outDir + "/samples/train_" + std::to_string(i) + "_mask.png", trainSet[i].mask);
    }

    UNet net(1, rng);
    AdamOptimizer opt(lr);

    std::vector<int> order(numTrain);
    std::iota(order.begin(), order.end(), 0);

    std::cout << "Training for " << epochs << " epochs (lr=" << lr << ")...\n";
    auto t0 = std::chrono::steady_clock::now();

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), rng);
        float trainLossSum = 0.f;

        for (int idx : order) {
            Tensor input = matToTensor(trainSet[idx].image);
            Tensor target = matToTensor(trainSet[idx].mask);

            Tensor pred = net.forward(input);
            float loss = bceLoss(pred, target); // fills pred.grad
            trainLossSum += loss;

            Tensor gradOut(pred.C, pred.H, pred.W);
            gradOut.data = pred.grad;
            net.backward(gradOut);
            net.step(opt);
        }

        // Validation pass (no weight updates).
        float valLossSum = 0.f, diceSum = 0.f;
        for (auto& sample : valSet) {
            Tensor input = matToTensor(sample.image);
            Tensor target = matToTensor(sample.mask);
            Tensor pred = net.forward(input);
            valLossSum += bceLoss(pred, target);
            diceSum += diceScore(pred, target);
        }

        float trainLoss = trainLossSum / (float)numTrain;
        float valLoss = numVal ? valLossSum / (float)numVal : 0.f;
        float dice = numVal ? diceSum / (float)numVal : 0.f;

        std::cout << "epoch " << epoch << "/" << epochs
                  << "  train_bce=" << trainLoss
                  << "  val_bce=" << valLoss
                  << "  val_dice=" << dice << "\n";
    }

    auto t1 = std::chrono::steady_clock::now();
    std::cout << "Training took "
              << std::chrono::duration_cast<std::chrono::seconds>(t1 - t0).count()
              << "s\n";

    std::string modelPath = outDir + "/model.bin";
    net.save(modelPath);
    std::cout << "Saved weights to " << modelPath << "\n";

    // Dump a handful of validation predictions (image / ground-truth mask /
    // predicted mask) so training quality can be inspected visually.
    int numToShow = std::min(5, numVal);
    for (int i = 0; i < numToShow; ++i) {
        Tensor input = matToTensor(valSet[i].image);
        Tensor pred = net.forward(input);
        cv::Mat predMat = tensorToMat(pred);
        cv::Mat predBinary;
        cv::threshold(predMat, predBinary, 127, 255, cv::THRESH_BINARY);

        cv::imwrite(outDir + "/samples/val_" + std::to_string(i) + "_image.png", valSet[i].image);
        cv::imwrite(outDir + "/samples/val_" + std::to_string(i) + "_gt_mask.png", valSet[i].mask);
        cv::imwrite(outDir + "/samples/val_" + std::to_string(i) + "_pred_mask.png", predBinary);

        // Side-by-side comparison strip: image | ground truth | prediction.
        cv::Mat strip;
        cv::hconcat(std::vector<cv::Mat>{valSet[i].image, valSet[i].mask, predBinary}, strip);
        cv::imwrite(outDir + "/samples/val_" + std::to_string(i) + "_comparison.png", strip);
    }
    std::cout << "Wrote sample predictions to " << outDir << "/samples\n";

    return 0;
}
