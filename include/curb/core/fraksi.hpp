#pragma once

#include <cmath>
#include <cstdint>
#include <algorithm>

namespace curb {

enum class RoundMode : uint8_t {
    Nearest,
    Floor,
    Ceil
};

class IdxFraksi {
public:
    // returns statutory tick size for a given price
    static constexpr double get_tick_size(double price) noexcept {
        if(price < 200.0) return 1.0;
        if(price < 500.0) return 2.0;
        if(price < 2000.0) return 5.0;
        if(price < 5000.0) return 10.0;
        return 25.0;
    }

    // snaps arbitrary price to the nearest valid fraksi tick
    static double snap_to_tick(double price, RoundMode mode = RoundMode::Nearest) noexcept {
        if (price <= 0.0) return 0.0;
        
        double tick = get_tick_size(price);
        double ticks = price / tick;
        switch (mode) {
            case RoundMode::Floor:
                return std::floor(ticks) * tick;
            case RoundMode::Ceil:
                return std::ceil(ticks) * tick;
            case RoundMode::Nearest:
            default:
                return std::round(ticks) * tick;
        }
    }

    // checks if a price sits exactly on a valid discrete tick boundary
    static bool is_valid_tick(double price, double eps = 1e-4) noexcept {
        if (price <= 0.0) return false;
        double tick = get_tick_size(price);
        double remainder = std::fmod(price, tick);
        return remainder < eps || (tick - remainder) < eps;
    }

    // counts discrete tick steps between two prices
    static int64_t ticks_between(double p1, double p2) noexcept {
        if (std::abs(p1 - p2) < 1e-4) return 0;
        
        double start = std::min(p1, p2);
        double target = std::max(p1, p2);
        int64_t count = 0;
        while (start < target - 1e-4) {
            double tick = get_tick_size(start);
            start += tick;
            ++count;
        }
        return (p2 >= p1) ? count : -count;
    }
};

} // namespace curb