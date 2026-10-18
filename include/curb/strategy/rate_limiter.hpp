#pragma once

#include <algorithm>
#include <cstdint>
#include "curb/core/types.hpp"

namespace curb {

// combines fixed cooldown spacing and token-bucket rate limiting in virtual simulation time
class RateLimiter {
private:
    double capacity_{1.0};
    double tokens_{1.0};
    double refill_per_sec_{0.0};
    int64_t cooldown_ns_{0};
    Timestamp last_refill_ns_{-1};
    Timestamp last_accepted_ns_{-1};
    uint64_t accepted_count_{0};
    uint64_t dropped_count_{0};

    void refill(Timestamp now_ns) noexcept {
        if(last_refill_ns_ < 0) {
            last_refill_ns_ = now_ns;
            return;
        }
        if (now_ns > last_refill_ns_ && refill_per_sec_ > 0.0) {
            double elapsed_sec = static_cast<double>(now_ns - last_refill_ns_) / 1e9;
            tokens_ = std::min(capacity_, tokens_ + elapsed_sec * refill_per_sec_);
            last_refill_ns_ = now_ns;
        }
    }

public:
    explicit RateLimiter(int64_t cooldown_ns = 0,
                         double capacity = 1.0,
                         double refill_per_sec = 0.0) noexcept
        : capacity_(std::max(1.0, capacity)),
          tokens_(std::max(1.0, capacity)),
          refill_per_sec_( std::max(0.0, refill_per_sec)),
          cooldown_ns_(std::max<int64_t>(0, cooldown_ns)) {}

    // factory for pure cooldown throttling (e.g., at most 1 call every cooldown_ns)
    static RateLimiter cooldown_only(int64_t cooldown_ns) noexcept {
        return RateLimiter(cooldown_ns, 1.0, 0.0);
    }

    // factory for token bucket with optional minimum spacing between bursts
    static RateLimiter token_bucket(double capacity,
                                    double refill_per_sec,
                                    int64_t cooldown_ns = 0) noexcept {
        return RateLimiter(cooldown_ns, capacity, refill_per_sec);
    }

    bool try_acquire(Timestamp now_ns) noexcept {
        refill(now_ns);

        // check fixed cooldown window first
        if (cooldown_ns_ > 0 && last_accepted_ns_ >= 0 &&
            (now_ns - last_accepted_ns_) < cooldown_ns_) {
            ++dropped_count_;
            return false;
        }

        // if refill_per_sec_ > 0, enforce token bucket balance
        if (refill_per_sec_ > 0.0) {
            if (tokens_ < 1.0) {
                ++dropped_count_;
                return false;
            }
            tokens_ -= 1.0;
        }

        last_accepted_ns_ = now_ns;
        ++accepted_count_;
        return true;
    }

    uint64_t accepted_count() const noexcept { return accepted_count_; }
    uint64_t dropped_count() const noexcept { return dropped_count_; }
    Timestamp last_accepted_ns() const noexcept { return last_accepted_ns_; }
};

} // namespace curb