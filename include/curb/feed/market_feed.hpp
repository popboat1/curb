#pragma once

#include <string>
#include <vector>
#include <memory>
#include "curb/core/types.hpp"
#include "curb/feed/mbo_action.hpp"

namespace curb {

enum class EventType : uint8_t {
    Bar = 1,
    Quote = 2,
    Trade = 3,
    Mbo = 4,
    AltData = 5
};

struct MarketEvent {
    int64_t timestamp_ns{0};
    std::string symbol;
    EventType event_type{EventType::Bar};

    // core market fields
    Price price{0.0};
    Quantity quantity{0};
    Side side{Side::Buy};

    // bar specific fields
    Price open{0.0};
    Price high{0.0};
    Price low{0.0};
    Price close{0.0};
    Quantity volume{0};

    // mbo specific fields
    OrderId order_id{0};
    MboAction mbo_action{MboAction::Unknown};

    // dynamic engineered feature buffer
    std::vector<double> features;

    // optional statutory limits (ara / arb / previous close)
    Price ara_price{0.0};
    Price arb_price{0.0};
    Price prev_close{0.0};

    // optional ground-truth queue position (e.g. from stockbit order_queue)
    Quantity queue_lot{0};       // exact cumulative lots queued ahead at price level
    int32_t queue_number{0};     // queue rank

    // optional institutional attribution & board (from running_trades / order_queue)
    std::string market_board{"RG"}; // "RG", "NG", "TN"
    std::string buyer_broker;       // e.g. "AK", "YP", "CC"
    std::string seller_broker;
    char buyer_type{' '};           // 'F' foreign, 'D' domestic
    char seller_type{' '};          // 'F' foreign, 'D' domestic

    MarketEvent() = default;
    MarketEvent(int64_t ts, std::string sym, EventType type, Price px = 0.0, Quantity qty = 0)
        : timestamp_ns(ts), symbol(std::move(sym)), event_type(type), price(px), quantity(qty) {}

    bool has_ara_arb() const noexcept { return ara_price > 0.0 && arb_price > 0.0; }
    bool is_foreign_buyer() const noexcept { return buyer_type == 'F'; }
    bool is_foreign_seller() const noexcept { return seller_type == 'F'; }
    bool is_regular_board() const noexcept { return market_board == "RG" || market_board.empty(); }
    InstrumentLimits limits() const noexcept { return {ara_price, arb_price, prev_close}; }
};

class IMarketFeed {
public:
    virtual ~IMarketFeed() = default;
    virtual bool next_event(MarketEvent& out) = 0;
    virtual bool has_next() const = 0;
    virtual void reset() = 0;
};

} // namespace curb
