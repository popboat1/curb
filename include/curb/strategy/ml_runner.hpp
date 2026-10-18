#pragma once

#include <cmath>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>
#include "curb/core/types.hpp"

namespace curb {

// completed asynchronous or synchronous ml inference payload
struct InferenceResult {
    uint64_t request_id{0};
    std::string symbol{};
    Timestamp request_time_ns{0};
    Timestamp ready_time_ns{0};
    Price trigger_price{0.0}; // price when inference started, used to check adverse drift at ready_time_ns
    std::vector<double> scores{};

    double primary_score() const noexcept {
        return scores.empty() ? 0.0 : scores[0];
    }
};

// abstract interface for on-the-fly ml models (onnx, lightgbm, linear, or python callables)
class IMlModel {
public:
    virtual ~IMlModel() = default;
    virtual std::vector<double> predict(std::span<const double> features) const = 0;
};

// lightweight linear/logistic scorer for fast c++ baselines and testing
class LinearMlModel : public IMlModel {
private:
    std::vector<double> weights_;
    double bias_{0.0};
    bool apply_sigmoid_{false};

public:
    LinearMlModel(std::vector<double> weights, double bias = 0.0, bool apply_sigmoid = false)
        : weights_(std::move(weights)), bias_(bias), apply_sigmoid_(apply_sigmoid) {}

    std::vector<double> predict(std::span<const double> features) const override {
        double z = bias_;
        size_t n = std::min(weights_.size(), features.size());
        for (size_t i = 0; i < n; ++i) {
            z += weights_[i] * features[i];
        }
        if (apply_sigmoid_) {
            z = 1.0 / (1.0 + std::exp(-z));
        }
        return {z};
    }
};

// generic callable wrapper for custom c++ or nanobind model runners
class CallbackMlModel : public IMlModel {
private:
    std::function<std::vector<double>(std::span<const double>)> fn_;

public:
    explicit CallbackMlModel(std::function<std::vector<double>(std::span<const double>)> fn)
        : fn_(std::move(fn)) {}

    std::vector<double> predict(std::span<const double> features) const override {
        return fn_(features);
    }
};

} // namespace curb