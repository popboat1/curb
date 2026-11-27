#pragma once

#include <cstdint>
#include <random>
#include <cmath>
#include <algorithm>

namespace curb {

// operational modes for execution gateway latency
enum class GatewayMode : uint8_t {
    ZeroLatency = 0,         // bit-exact deterministic zero-latency mode
    RealisticStochastic = 1  // dual-stage lognormal wire transport and matching engine jitter
};

// models realistic physical wire transport and exchange matching engine jitter distributions
class StochasticGateway {
private:
    GatewayMode mode_{GatewayMode::ZeroLatency};
    std::mt19937_64 rng_{42};
    // lognormal distribution with median 15ms (15,000,000 ns) and sigma 0.35
    std::lognormal_distribution<double> wire_dist_{16.52356195605701, 0.35};
    // uniform distribution for exchange matching engine processing jitter between 1ms and 5ms
    std::uniform_int_distribution<int64_t> jitter_dist_{1000000, 5000000};

public:
    explicit StochasticGateway(GatewayMode mode = GatewayMode::ZeroLatency, uint64_t seed = 42) noexcept
        : mode_(mode), rng_(seed) {}

    [[nodiscard]] GatewayMode mode() const noexcept { return mode_; }
    void set_mode(GatewayMode mode) noexcept { mode_ = mode; }
    void set_seed(uint64_t seed) noexcept {
        rng_.seed(seed);
        // clear cached normal/polar state so identical seeds reproduce identical streams
        wire_dist_.reset();
        jitter_dist_.reset();
    }

    // sample wire transport latency in nanoseconds
    int64_t sample_wire_latency_ns(int32_t distance_km = 0) noexcept {
        if (mode_ == GatewayMode::ZeroLatency) {
            return 0;
        }
        double sample = wire_dist_(rng_);
        // add 5 microseconds per fiber kilometer if distance is specified
        if (distance_km > 0) {
            sample += static_cast<double>(distance_km) * 5000.0;
        }
        return static_cast<int64_t>(std::max(0.0, sample));
    }

    // sample exchange matching engine processing jitter in nanoseconds
    int64_t sample_matching_jitter_ns() noexcept {
        if (mode_ == GatewayMode::ZeroLatency) {
            return 0;
        }
        return jitter_dist_(rng_);
    }

    // sample composite end-to-end latency (wire + matching engine)
    int64_t sample_total_latency_ns(int32_t distance_km = 0) noexcept {
        if (mode_ == GatewayMode::ZeroLatency) {
            return 0;
        }
        return sample_wire_latency_ns(distance_km) + sample_matching_jitter_ns();
    }

    int64_t total_latency_ns(int32_t distance_km = 0) noexcept {
        return sample_total_latency_ns(distance_km);
    }
};

} // namespace curb
