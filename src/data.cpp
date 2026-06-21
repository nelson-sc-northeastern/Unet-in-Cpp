#include "data.h"

Tensor matToTensor(const cv::Mat& mat) {
    Tensor t(1, mat.rows, mat.cols);
    for (int y = 0; y < mat.rows; ++y)
        for (int x = 0; x < mat.cols; ++x)
            t.at(0, y, x) = mat.at<uchar>(y, x) / 255.f;
    return t;
}

cv::Mat tensorToMat(const Tensor& t) {
    cv::Mat out(t.H, t.W, CV_8U);
    for (int y = 0; y < t.H; ++y)
        for (int x = 0; x < t.W; ++x) {
            float v = t.at(0, y, x) * 255.f;
            if (v < 0.f) v = 0.f;
            if (v > 255.f) v = 255.f;
            out.at<uchar>(y, x) = (uchar)(v + 0.5f);
        }
    return out;
}

SyntheticSample generateSyntheticSample(int size, std::mt19937& rng) {
    std::uniform_int_distribution<int> baseDist(20, 80);
    std::uniform_real_distribution<float> noiseAmt(8.f, 16.f);
    std::uniform_int_distribution<int> numShapesDist(1, 3);
    std::uniform_int_distribution<int> shapeTypeDist(0, 1);
    std::uniform_int_distribution<int> colorDist(160, 255);
    std::uniform_real_distribution<float> posFrac(0.15f, 0.85f);
    std::uniform_int_distribution<int> radiusDist(size / 10, size / 4);

    cv::Mat imgF(size, size, CV_32F, cv::Scalar((float)baseDist(rng)));
    cv::Mat noise(size, size, CV_32F);
    cv::randn(noise, 0.0, noiseAmt(rng));
    imgF += noise;

    cv::Mat mask(size, size, CV_8U, cv::Scalar(0));

    int numShapes = numShapesDist(rng);
    for (int i = 0; i < numShapes; ++i) {
        int color = colorDist(rng);
        cv::Point center((int)(posFrac(rng) * size), (int)(posFrac(rng) * size));
        int radius = radiusDist(rng);

        if (shapeTypeDist(rng) == 0) {
            cv::circle(imgF, center, radius, cv::Scalar((float)color), -1, cv::LINE_AA);
            cv::circle(mask, center, radius, cv::Scalar(255), -1, cv::LINE_8);
        } else {
            cv::Rect rect(center.x - radius, center.y - radius, 2 * radius, 2 * radius);
            rect &= cv::Rect(0, 0, size, size); // clip to image bounds
            cv::rectangle(imgF, rect, cv::Scalar((float)color), -1, cv::LINE_AA);
            cv::rectangle(mask, rect, cv::Scalar(255), -1, cv::LINE_8);
        }
    }

    cv::Mat image;
    imgF.convertTo(image, CV_8U); // saturate_cast clamps to [0,255]
    cv::GaussianBlur(image, image, cv::Size(3, 3), 0);

    return { image, mask };
}
