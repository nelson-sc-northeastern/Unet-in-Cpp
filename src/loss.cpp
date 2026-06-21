#include "loss.h"
#include <cmath>
#include <algorithm>

float bceLoss(Tensor& pred, const Tensor& target) {
    const float eps = 1e-7f;
    size_t n = pred.size();
    float loss = 0.f;
    for (size_t i = 0; i < n; ++i) {
        float p = std::clamp(pred.data[i], eps, 1.f - eps);
        float t = target.data[i];
        loss += -(t * std::log(p) + (1.f - t) * std::log(1.f - p));
        // dLoss/dp for mean BCE, averaged over n pixels
        pred.grad[i] = (-(t / p) + (1.f - t) / (1.f - p)) / (float)n;
    }
    return loss / (float)n;
}

float diceScore(const Tensor& pred, const Tensor& target, float threshold) {
    size_t inter = 0, sizeA = 0, sizeB = 0;
    for (size_t i = 0; i < pred.size(); ++i) {
        bool a = pred.data[i] > threshold;
        bool b = target.data[i] > 0.5f;
        if (a) ++sizeA;
        if (b) ++sizeB;
        if (a && b) ++inter;
    }
    if (sizeA + sizeB == 0) return 1.f; // both empty masks -> perfect agreement
    return 2.f * (float)inter / (float)(sizeA + sizeB);
}
