#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include "curb/core/types.hpp"

namespace curb {

enum class FlightEventType : uint16_t {
    OrderPlaced = 1,
    QueueDepleted = 2,
    OrderFilled = 3,
    OrderCanceled = 4,
    DataSanitizerDrop = 5
};

struct alignas(64) FlightRecord {
    int64_t timestamp_ns{0};
    FlightEventType event_type{FlightEventType::OrderPlaced};
    uint16_t symbol_id{0};
    Price price{0.0};
    Quantity quantity{0};
    Quantity queue_ahead{0};
    double cash_after{0.0};
};

class FlightRecorder {
private:
    static constexpr size_t CAPACITY = 65536; // 64K events ring buffer
    static constexpr size_t MASK = CAPACITY - 1;

    std::vector<FlightRecord> buffer_;
    size_t head_{0};
    size_t count_{0};

public:
    FlightRecorder() : buffer_(CAPACITY) {}

    void record(const FlightRecord& rec) noexcept {
        buffer_[head_++ & MASK] = rec;
        if (count_ < CAPACITY) ++count_;
    }

    size_t size() const noexcept { return count_; }
    size_t capacity() const noexcept { return CAPACITY; }

    void clear() noexcept {
        head_ = 0;
        count_ = 0;
    }

    // dumps recent events for debugging / python inspection
    std::vector<FlightRecord> dump_recent(size_t n = 100) const {
        size_t to_dump = std::min(n, count_);
        std::vector<FlightRecord> res;
        res.reserve(to_dump);

        size_t start = (head_ >= to_dump) ? (head_ - to_dump) : 0;
        for (size_t i = 0; i < to_dump; ++i) {
            res.push_back(buffer_[(start + i) & MASK]);
        }
        return res;
    }
};

} // namespace curb