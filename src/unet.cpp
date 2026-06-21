#include "unet.h"
#include <fstream>
#include <stdexcept>

static Tensor addTensors(const Tensor& a, const Tensor& b) {
    Tensor out(a.C, a.H, a.W);
    for (size_t i = 0; i < a.size(); ++i) out.data[i] = a.data[i] + b.data[i];
    return out;
}

UNet::UNet(int inChannels, std::mt19937& rng)
    : inC(inChannels),
      enc1a(inChannels, 8, 3, rng), enc1b(8, 8, 3, rng),
      enc2a(8, 16, 3, rng), enc2b(16, 16, 3, rng),
      bota(16, 32, 3, rng), botb(32, 32, 3, rng),
      dec2a(32 + 16, 16, 3, rng), dec2b(16, 16, 3, rng),
      dec1a(16 + 8, 8, 3, rng), dec1b(8, 8, 3, rng),
      outConv(8, 1, 1, rng) {}

Tensor UNet::forward(const Tensor& input) {
    // --- Encoder ---
    Tensor e1 = relu1a.forward(enc1a.forward(input));
    e1 = relu1b.forward(enc1b.forward(e1));
    skip1 = e1; skip1C = e1.C;
    Tensor p1 = pool1.forward(e1);

    Tensor e2 = relu2a.forward(enc2a.forward(p1));
    e2 = relu2b.forward(enc2b.forward(e2));
    skip2 = e2; skip2C = e2.C;
    Tensor p2 = pool2.forward(e2);

    // --- Bottleneck ---
    Tensor b = relub_a.forward(bota.forward(p2));
    b = relub_b.forward(botb.forward(b));

    // --- Decoder level 2 (H/4 -> H/2) ---
    Tensor u2 = up2.forward(b);
    Tensor c2 = concatChannels(u2, skip2);
    Tensor d2 = relud2a.forward(dec2a.forward(c2));
    d2 = relud2b.forward(dec2b.forward(d2));

    // --- Decoder level 1 (H/2 -> H) ---
    Tensor u1 = up1.forward(d2);
    Tensor c1 = concatChannels(u1, skip1);
    Tensor d1 = relud1a.forward(dec1a.forward(c1));
    d1 = relud1b.forward(dec1b.forward(d1));

    // --- Head ---
    Tensor logits = outConv.forward(d1);
    return sigmoid.forward(logits);
}

void UNet::backward(const Tensor& gradOutput) {
    // Head
    Tensor gradLogits = sigmoid.backward(gradOutput);
    Tensor gradD1 = outConv.backward(gradLogits);

    // Decoder level 1 (reverse of dec1a->relu->dec1b->relu)
    Tensor g = relud1b.backward(gradD1);
    g = dec1b.backward(g);
    g = relud1a.backward(g);
    Tensor gradC1 = dec1a.backward(g);

    // Split concat(u1, skip1): u1 has 16 channels (dec2b output), skip1 has skip1C channels.
    Tensor gradU1, gradSkip1FromDecoder;
    concatBackward(gradC1, 16, skip1C, gradU1, gradSkip1FromDecoder);
    Tensor gradD2 = up1.backward(gradU1);

    // Decoder level 2
    g = relud2b.backward(gradD2);
    g = dec2b.backward(g);
    g = relud2a.backward(g);
    Tensor gradC2 = dec2a.backward(g);

    // Split concat(u2, skip2): u2 has 32 channels (bottleneck output), skip2 has skip2C channels.
    Tensor gradU2, gradSkip2FromDecoder;
    concatBackward(gradC2, 32, skip2C, gradU2, gradSkip2FromDecoder);
    Tensor gradB = up2.backward(gradU2);

    // Bottleneck
    g = relub_b.backward(gradB);
    g = botb.backward(g);
    g = relub_a.backward(g);
    Tensor gradP2 = bota.backward(g);

    // e2 has two consumers in forward(): pool2 (-> bottleneck) and the
    // decoder-2 skip connection. Their gradients must be summed before
    // continuing back through encoder block 2.
    Tensor gradE2FromPool = pool2.backward(gradP2);
    Tensor gradE2 = addTensors(gradE2FromPool, gradSkip2FromDecoder);

    g = relu2b.backward(gradE2);
    g = enc2b.backward(g);
    g = relu2a.backward(g);
    Tensor gradP1 = enc2a.backward(g);

    // Likewise e1 feeds pool1 and the decoder-1 skip connection.
    Tensor gradE1FromPool = pool1.backward(gradP1);
    Tensor gradE1 = addTensors(gradE1FromPool, gradSkip1FromDecoder);

    g = relu1b.backward(gradE1);
    g = enc1b.backward(g);
    g = relu1a.backward(g);
    enc1a.backward(g); // gradient w.r.t. the input image itself; nothing to train there, discard
}

std::vector<Conv2D*> UNet::allConvLayers() {
    return { &enc1a, &enc1b, &enc2a, &enc2b, &bota, &botb,
             &dec2a, &dec2b, &dec1a, &dec1b, &outConv };
}

void UNet::step(AdamOptimizer& opt) {
    opt.tick();
    for (Conv2D* c : allConvLayers()) {
        opt.step(c->weight, c->gradWeight);
        opt.step(c->bias, c->gradBias);
        c->zeroParamGrad();
    }
}

void UNet::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("UNet::save: cannot open " + path);
    int marker = 0x554E4554; // "UNET"
    f.write(reinterpret_cast<char*>(&marker), sizeof(marker));
    f.write(reinterpret_cast<const char*>(&inC), sizeof(inC));
    for (Conv2D* c : const_cast<UNet*>(this)->allConvLayers()) {
        size_t wn = c->weight.size(), bn = c->bias.size();
        f.write(reinterpret_cast<char*>(&wn), sizeof(wn));
        f.write(reinterpret_cast<const char*>(c->weight.data()), wn * sizeof(float));
        f.write(reinterpret_cast<char*>(&bn), sizeof(bn));
        f.write(reinterpret_cast<const char*>(c->bias.data()), bn * sizeof(float));
    }
}

void UNet::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("UNet::load: cannot open " + path);
    int marker = 0; f.read(reinterpret_cast<char*>(&marker), sizeof(marker));
    if (marker != 0x554E4554) throw std::runtime_error("UNet::load: bad file header in " + path);
    int fileInC = 0; f.read(reinterpret_cast<char*>(&fileInC), sizeof(fileInC));
    if (fileInC != inC) throw std::runtime_error("UNet::load: input channel mismatch");
    for (Conv2D* c : allConvLayers()) {
        size_t wn = 0, bn = 0;
        f.read(reinterpret_cast<char*>(&wn), sizeof(wn));
        if (wn != c->weight.size()) throw std::runtime_error("UNet::load: weight size mismatch");
        f.read(reinterpret_cast<char*>(c->weight.data()), wn * sizeof(float));
        f.read(reinterpret_cast<char*>(&bn), sizeof(bn));
        if (bn != c->bias.size()) throw std::runtime_error("UNet::load: bias size mismatch");
        f.read(reinterpret_cast<char*>(c->bias.data()), bn * sizeof(float));
    }
}
