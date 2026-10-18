#pragma once

#include <cstdint>
#include <optional>
#include <queue>
#include <string>
#include <vector>
#include "curb/core/types.hpp"
#include "curb/strategy/ml_runner.hpp"
#include "curb/strategy/rate_limiter.hpp"

namespace curb {

// schedules non-blocking ml inference requests with simulated compute latency (t -> t + dt)
class AsyncInferencePipeline {
private:
    struct PendingTask {
        InferenceResult result;

        // min-heap ordering: earliest ready_time_ns first, tie-broken by request_id
        bool operator>(const PendingTask& other) const noexcept {
            if (result.ready_time_ns != other.result.ready_time_ns) {
                return result.ready_time_ns > other.result.ready_time_ns;
            }
            return result.request_id > other.result.request_id;
        }
    };

    const IMlModel* model_{nullptr};
    int64_t default_latency_ns_{0};
    RateLimiter* rate_limiter_{nullptr};
    uint64_t next_request_id_{1};
    std::priority_queue<PendingTask, std::vector<PendingTask>, std::greater<PendingTask>> queue_;

public:
    explicit AsyncInferencePipeline(const IMlModel* model = nullptr,
                                    int64_t default_latency_ns = 0,
                                    RateLimiter* rate_limiter = nullptr) noexcept
        : model_(model),
          default_latency_ns_(std::max<int64_t>(0, default_latency_ns)),
          rate_limiter_(rate_limiter) {}

    void set_model(const IMlModel* model) noexcept { model_ = model; }
    void set_default_latency_ns(int64_t latency_ns) noexcept {
        default_latency_ns_ = std::max<int64_t>(0, latency_ns);
    }
    void set_rate_limiter(RateLimiter* limiter) noexcept { rate_limiter_ = limiter; }

    // submits an async inference job at now_ns; returns std::nullopt if throttled or no model is set
    std::optional<uint64_t> request_inference(const std::string& symbol,
                                              Timestamp now_ns,
                                              Price trigger_price,
                                              std::span<const double> features,
                                              std::optional<int64_t> custom_latency_ns = std::nullopt) {
        if (!model_) return std::nullopt;
        if (rate_limiter_ && !rate_limiter_->try_acquire(now_ns)) {
            return std::nullopt;
        }

        int64_t latency = custom_latency_ns.value_or(default_latency_ns_);
        if (latency < 0) latency = 0;

        uint64_t req_id = next_request_id_++;
        InferenceResult res{
            req_id,
            symbol,
            now_ns,
            now_ns + latency,
            trigger_price,
            model_->predict(features)
        };

        queue_.push(PendingTask{std::move(res)});
        return req_id;
    }

    // drains all inference results whose compute window has completed by up_to_ns
    std::vector<InferenceResult> poll_ready(Timestamp up_to_ns) {
        std::vector<InferenceResult> ready;
        while (!queue_.empty() && queue_.top().result.ready_time_ns <= up_to_ns) {
            ready.push_back(queue_.top().result);
            queue_.pop();
        }
        return ready;
    }

    size_t in_flight_count() const noexcept { return queue_.size(); }
};

} // namespace curb