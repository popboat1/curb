#pragma once

#include <cmath>
#include <cstdint>
#include <algorithm>
#include "curb/core/types.hpp"

namespace curb {

enum class RoundMode : uint8_t {
    Nearest,
    Floor,
    Ceil
};

class ITickRule {
public:
    virtual ~ITickRule() = default;
    virtual double tick_size(double price) const noexcept = 0;
    virtual double snap(double price, RoundMode mode = RoundMode::Nearest) const noexcept = 0;
    virtual bool is_valid(double price) const noexcept = 0;
};

// constant tick size rule for futures, fx, crypto, and us equities
class FixedTickRule : public ITickRule {
private:
    double tick_{0.01};
    PriceKey tick_key_{to_key(0.01)};

public:
    explicit FixedTickRule(double tick = 0.01) noexcept
        : tick_(tick), tick_key_(to_key(tick)) {}

    double tick_size(double /*price*/) const noexcept override {
        return tick_;
    }

    double snap(double price, RoundMode mode = RoundMode::Nearest) const noexcept override {
        if (price <= 0.0 || tick_ <= 0.0) return 0.0;
        double ticks = price / tick_;
        switch (mode) {
            case RoundMode::Floor:   return std::floor(ticks) * tick_;
            case RoundMode::Ceil:    return std::ceil(ticks) * tick_;
            case RoundMode::Nearest:
            default:                 return std::round(ticks) * tick_;
        }
    }

    bool is_valid(double price) const noexcept override {
        if (price <= 0.0 || tick_key_ <= 0) return false;
        return (to_key(price) % tick_key_) == 0;
    }
};

class IdxFraksi : public ITickRule {
public:
    // returns statutory tick size for a given price
    static constexpr double get_tick_size(double price) noexcept {
        if (price < 200.0) return 1.0;
        if (price < 500.0) return 2.0;
        if (price < 2000.0) return 5.0;
        if (price < 5000.0) return 10.0;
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

    // counts discrete tick steps between two prices in O(1) across IDX tiers
    static int64_t ticks_between(double p1, double p2) noexcept {
        if (std::abs(p1 - p2) < 1e-4) return 0;

        double lo = std::min(p1, p2);
        double hi = std::max(p1, p2);

        struct Tier { double floor_px; double ceil_px; double tick; };
        constexpr Tier tiers[] = {
            {0.0,    200.0,  1.0},
            {200.0,  500.0,  2.0},
            {500.0,  2000.0, 5.0},
            {2000.0, 5000.0, 10.0},
        };

        int64_t count = 0;
        for (const auto& t : tiers) {
            if (hi <= t.floor_px) break;
            if (lo < t.ceil_px) {
                double seg_lo = std::max(lo, t.floor_px);
                double seg_hi = std::min(hi, t.ceil_px);
                if (seg_hi > seg_lo) {
                    count += static_cast<int64_t>(std::llround((seg_hi - seg_lo) / t.tick));
                }
            }
        }
        if (hi > 5000.0) {
            double seg_lo = std::max(lo, 5000.0);
            count += static_cast<int64_t>(std::llround((hi - seg_lo) / 25.0));
        }

        return (p2 >= p1) ? count : -count;
    }

    // ITickRule overrides
    double tick_size(double price) const noexcept override {
        return get_tick_size(price);
    }

    double snap(double price, RoundMode mode = RoundMode::Nearest) const noexcept override {
        return snap_to_tick(price, mode);
    }

    bool is_valid(double price) const noexcept override {
        return is_valid_tick(price);
    }
};

} // namespace curb