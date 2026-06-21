#include "optimizer.h"
#include <cmath>

void AdamOptimizer::step(std::vector<float>& param, std::vector<float>& grad) {
    auto& st = states[(void*)&param];
    if (st.m.empty()) {
        st.m.assign(param.size(), 0.f);
        st.v.assign(param.size(), 0.f);
    }
    float b1t = std::pow(beta1, (float)t);
    float b2t = std::pow(beta2, (float)t);

    for (size_t i = 0; i < param.size(); ++i) {
        st.m[i] = beta1 * st.m[i] + (1.f - beta1) * grad[i];
        st.v[i] = beta2 * st.v[i] + (1.f - beta2) * grad[i] * grad[i];
        float mHat = st.m[i] / (1.f - b1t);
        float vHat = st.v[i] / (1.f - b2t);
        param[i] -= lr * mHat / (std::sqrt(vHat) + eps);
    }
}
