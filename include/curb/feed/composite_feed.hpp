#pragma once

#include <queue>
#include <vector>
#include <memory>
#include "curb/feed/market_feed.hpp"

namespace curb {

// min-heap comparator for chronological event stream merging
struct StreamNode {
    MarketEvent event;
    size_t stream_index{0};
    uint64_t seq_no{0};

    // smaller timestamp has higher priority
    bool operator>(const StreamNode& other) const noexcept {
        if (event.timestamp_ns != other.event.timestamp_ns) {
            return event.timestamp_ns > other.event.timestamp_ns;
        }
        // tie-breaking: order book / quotes before trade prints
        if (event.event_type != other.event.event_type) {
            return static_cast<uint8_t>(event.event_type) > static_cast<uint8_t>(other.event.event_type);
        }
        // deterministic stream and sequence tie-breaker
        if (stream_index != other.stream_index) {
            return stream_index > other.stream_index;
        }
        return seq_no > other.seq_no;
    }
};

class CompositeMarketFeed : public IMarketFeed {
private:
    std::vector<std::unique_ptr<IMarketFeed>> streams_;
    std::priority_queue<StreamNode, std::vector<StreamNode>, std::greater<StreamNode>> min_heap_;
    uint64_t seq_counter_{0};

    void push_from_stream(size_t idx) {
        MarketEvent ev;
        if (streams_[idx] && streams_[idx]->next_event(ev)) {
            min_heap_.push(StreamNode{std::move(ev), idx, seq_counter_++});
        }
    }

public:
    void add_feed(std::unique_ptr<IMarketFeed> feed) {
        if (!feed) return;
        size_t idx = streams_.size();
        streams_.push_back(std::move(feed));
        // prime immediately so has_next() is accurate before first next_event()
        push_from_stream(idx);
    }

    void reset() override {
        while (!min_heap_.empty()) min_heap_.pop();
        seq_counter_ = 0;
        for (auto& s : streams_) {
            if (s) s->reset();
        }
        prime_heap();
    }

    void prime_heap() {
        for (size_t i = 0; i < streams_.size(); ++i) {
            push_from_stream(i);
        }
    }

    bool has_next() const override {
        return !min_heap_.empty();
    }

    bool next_event(MarketEvent& out) override {
        if (min_heap_.empty()) return false;

        StreamNode top = min_heap_.top();
        min_heap_.pop();
        out = std::move(top.event);

        // pull next event from the stream that provided the top node
        push_from_stream(top.stream_index);

        return true;
    }
};

} // namespace curb