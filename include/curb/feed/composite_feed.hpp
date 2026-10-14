#pragma once

#include <queue>
#include <vector>
#include <memory>
#include "curb/feed/market_feed.hpp"

namespace curb {

// min-heap comparator for chronological event stream merging
struct StreamNode {
    MarketEvent event;
    size_t stream_index;

    // smaller timestamp has higher priority
    bool operator>(const StreamNode& other) const noexcept {
        if (event.timestamp_ns != other.event.timestamp_ns) {
            return event.timestamp_ns > other.event.timestamp_ns;
        }
        // tie-breaking: order book / quotes before trade prints
        return static_cast<uint8_t>(event.event_type) > static_cast<uint8_t>(other.event.event_type);
    }
};

class CompositeMarketFeed : public IMarketFeed {
private:
    std::vector<std::unique_ptr<IMarketFeed>> streams_;
    std::priority_queue<StreamNode, std::vector<StreamNode>, std::greater<StreamNode>> min_heap_;

public:
    void add_feed(std::unique_ptr<IMarketFeed> feed) {
        streams_.push_back(std::move(feed));
    }

    void reset() override {
        while (!min_heap_.empty()) min_heap_.pop();
        for (auto& s : streams_) s->reset();
        prime_heap();
    }

    void prime_heap() {
        for (size_t i = 0; i < streams_.size(); ++i) {
            MarketEvent ev;
            if (streams_[i]->next_event(ev)) {
                min_heap_.push(StreamNode{ev, i});
            }
        }
    }

    bool has_next() const override {
        return !min_heap_.empty();
    }

    bool next_event(MarketEvent& out) override {
        if (min_heap_.empty()) {
            prime_heap();
            if (min_heap_.empty()) return false;
        }

        StreamNode top = min_heap_.top();
        min_heap_.pop();
        out = top.event;

        // pull next event from the stream that provided the top node
        MarketEvent next_ev;
        if (streams_[top.stream_index]->next_event(next_ev)) {
            min_heap_.push(StreamNode{next_ev, top.stream_index});
        }

        return true;
    }
};

} // namespace curb