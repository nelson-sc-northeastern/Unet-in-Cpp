#include "layers.h"
#include <cmath>
#include <algorithm>

// ----------------------------- Conv2D ---------------------------------

Conv2D::Conv2D(int inC_, int outC_, int k_, std::mt19937& rng)
    : inC(inC_), outC(outC_), k(k_), pad(k_ / 2) {
    weight.resize((size_t)outC * inC * k * k);
    bias.assign(outC, 0.f);
    gradWeight.resize(weight.size(), 0.f);
    gradBias.assign(outC, 0.f);

    // He initialization, appropriate for ReLU-activated convolutions.
    float fanIn = (float)(inC * k * k);
    float stddev = std::sqrt(2.0f / fanIn);
    std::normal_distribution<float> dist(0.f, stddev);
    for (auto& w : weight) w = dist(rng);
}

void Conv2D::zeroParamGrad() {
    std::fill(gradWeight.begin(), gradWeight.end(), 0.f);
    std::fill(gradBias.begin(), gradBias.end(), 0.f);
}

Tensor Conv2D::forward(const Tensor& input) {
    lastInput = input; // cache (cheap enough at these image sizes)
    int H = input.H, W = input.W;
    Tensor out(outC, H, W);

    for (int oc = 0; oc < outC; ++oc) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float sum = bias[oc];
                for (int ic = 0; ic < inC; ++ic) {
                    for (int ky = 0; ky < k; ++ky) {
                        int iy = y + ky - pad;
                        if (iy < 0 || iy >= H) continue;
                        for (int kx = 0; kx < k; ++kx) {
                            int ix = x + kx - pad;
                            if (ix < 0 || ix >= W) continue;
                            float wv = weight[((size_t)oc * inC + ic) * k * k + ky * k + kx];
                            sum += wv * input.at(ic, iy, ix);
                        }
                    }
                }
                out.at(oc, y, x) = sum;
            }
        }
    }
    return out;
}

Tensor Conv2D::backward(const Tensor& gradOutput) {
    int H = lastInput.H, W = lastInput.W;
    Tensor gradInput(inC, H, W);

    for (int oc = 0; oc < outC; ++oc) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float go = gradOutput.at(oc, y, x);
                if (go == 0.f) continue;
                gradBias[oc] += go;
                for (int ic = 0; ic < inC; ++ic) {
                    for (int ky = 0; ky < k; ++ky) {
                        int iy = y + ky - pad;
                        if (iy < 0 || iy >= H) continue;
                        for (int kx = 0; kx < k; ++kx) {
                            int ix = x + kx - pad;
                            if (ix < 0 || ix >= W) continue;
                            size_t widx = ((size_t)oc * inC + ic) * k * k + ky * k + kx;
                            gradWeight[widx] += go * lastInput.at(ic, iy, ix);
                            gradInput.at(ic, iy, ix) += go * weight[widx];
                        }
                    }
                }
            }
        }
    }
    return gradInput;
}

// ----------------------------- ReLU ------------------------------------

Tensor ReLU::forward(const Tensor& input) {
    lastInput = input;
    Tensor out(input.C, input.H, input.W);
    for (size_t i = 0; i < input.size(); ++i)
        out.data[i] = std::max(0.f, input.data[i]);
    return out;
}

Tensor ReLU::backward(const Tensor& gradOutput) {
    Tensor gradInput(lastInput.C, lastInput.H, lastInput.W);
    for (size_t i = 0; i < lastInput.size(); ++i)
        gradInput.data[i] = lastInput.data[i] > 0.f ? gradOutput.data[i] : 0.f;
    return gradInput;
}

// ----------------------------- Sigmoid ----------------------------------

Tensor Sigmoid::forward(const Tensor& input) {
    Tensor out(input.C, input.H, input.W);
    for (size_t i = 0; i < input.size(); ++i)
        out.data[i] = 1.f / (1.f + std::exp(-input.data[i]));
    lastOutput = out;
    return out;
}

Tensor Sigmoid::backward(const Tensor& gradOutput) {
    Tensor gradInput(lastOutput.C, lastOutput.H, lastOutput.W);
    for (size_t i = 0; i < lastOutput.size(); ++i) {
        float s = lastOutput.data[i];
        gradInput.data[i] = gradOutput.data[i] * s * (1.f - s);
    }
    return gradInput;
}

// ----------------------------- MaxPool2D --------------------------------

Tensor MaxPool2D::forward(const Tensor& input) {
    inC = input.C; inH = input.H; inW = input.W;
    int outH = inH / 2, outW = inW / 2;
    Tensor out(inC, outH, outW);
    argmaxY.assign((size_t)inC * outH * outW, 0);
    argmaxX.assign((size_t)inC * outH * outW, 0);

    for (int c = 0; c < inC; ++c) {
        for (int oy = 0; oy < outH; ++oy) {
            for (int ox = 0; ox < outW; ++ox) {
                int by = oy * 2, bx = ox * 2;
                float best = -1e30f; int by_best = by, bx_best = bx;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        float v = input.at(c, by + dy, bx + dx);
                        if (v > best) { best = v; by_best = by + dy; bx_best = bx + dx; }
                    }
                }
                out.at(c, oy, ox) = best;
                size_t oi = ((size_t)c * outH + oy) * outW + ox;
                argmaxY[oi] = by_best;
                argmaxX[oi] = bx_best;
            }
        }
    }
    return out;
}

Tensor MaxPool2D::backward(const Tensor& gradOutput) {
    Tensor gradInput(inC, inH, inW); // zero-initialized
    int outH = gradOutput.H, outW = gradOutput.W;
    for (int c = 0; c < inC; ++c) {
        for (int oy = 0; oy < outH; ++oy) {
            for (int ox = 0; ox < outW; ++ox) {
                size_t oi = ((size_t)c * outH + oy) * outW + ox;
                int sy = argmaxY[oi], sx = argmaxX[oi];
                gradInput.at(c, sy, sx) += gradOutput.at(c, oy, ox);
            }
        }
    }
    return gradInput;
}

// ----------------------------- UpsampleNearest2x -------------------------

Tensor UpsampleNearest2x::forward(const Tensor& input) {
    inH = input.H; inW = input.W;
    Tensor out(input.C, input.H * 2, input.W * 2);
    for (int c = 0; c < input.C; ++c)
        for (int y = 0; y < input.H; ++y)
            for (int x = 0; x < input.W; ++x) {
                float v = input.at(c, y, x);
                out.at(c, 2*y,   2*x)   = v;
                out.at(c, 2*y,   2*x+1) = v;
                out.at(c, 2*y+1, 2*x)   = v;
                out.at(c, 2*y+1, 2*x+1) = v;
            }
    return out;
}

Tensor UpsampleNearest2x::backward(const Tensor& gradOutput) {
    Tensor gradInput(gradOutput.C, inH, inW);
    for (int c = 0; c < gradOutput.C; ++c)
        for (int y = 0; y < inH; ++y)
            for (int x = 0; x < inW; ++x) {
                float s = gradOutput.at(c, 2*y, 2*x) + gradOutput.at(c, 2*y, 2*x+1)
                        + gradOutput.at(c, 2*y+1, 2*x) + gradOutput.at(c, 2*y+1, 2*x+1);
                gradInput.at(c, y, x) = s;
            }
    return gradInput;
}

// ----------------------------- Concat ------------------------------------

Tensor concatChannels(const Tensor& a, const Tensor& b) {
    Tensor out(a.C + b.C, a.H, a.W);
    std::copy(a.data.begin(), a.data.end(), out.data.begin());
    std::copy(b.data.begin(), b.data.end(), out.data.begin() + a.data.size());
    return out;
}

void concatBackward(const Tensor& gradOut, int cA, int cB, Tensor& gradA, Tensor& gradB) {
    gradA = Tensor(cA, gradOut.H, gradOut.W);
    gradB = Tensor(cB, gradOut.H, gradOut.W);
    size_t na = gradA.size();
    std::copy(gradOut.data.begin(), gradOut.data.begin() + na, gradA.data.begin());
    std::copy(gradOut.data.begin() + na, gradOut.data.end(), gradB.data.begin());
}
