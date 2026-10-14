#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace curb {

// basic numeric type
using Price = double;
using Quantity = int64_t;
using Timestamp = int64_t; // nanosecond since unix epoch
using OrderId = uint64_t;

// strong enums
enum class Side : uint8_t{
    Buy = 1,
    Sell = 2
};

enum class OrderType : uint8_t {
    Limit = 1,
    Market = 2
};

enum class TimeInForce : uint8_t {
    GTC = 1, // good 'til cancel
    IOC = 2, // immediate or cancel
    Day = 3
};

enum class OrderStatus : uint8_t {
    PendingNew = 1,
    Open = 2,
    PartiallyFilled = 3,
    Filled = 4,
    Canceled = 5,
    Rejected = 6,
    Expired = 7
};

inline std::string_view to_string(Side side) {
    return side == Side::Buy ? "BUY" : "SELL";
}

// official statutory limits (ara/arb/previous close)
struct InstrumentLimits {
    Price ara_price{0.0};
    Price arb_price{0.0};
    Price prev_close{0.0};

    bool is_valid() const noexcept {
        return ara_price > 0.0 && arb_price > 0.0;
    }

    bool is_within_bounds(Price price) const noexcept {
        if (!is_valid()) return true;
        return price <= ara_price * 1.001 && price >= arb_price * 0.999;
    }

    double headroom_ara(Price price) const noexcept {
        if (price <= 0.0 || ara_price <= 0.0) return 0.0;
        return (ara_price - price) / price;
    }

    // checks if stock is locked at ara ceiling with zero ask liquidity
    bool is_ara_locked(Price best_bid, Quantity ask_qty) const noexcept {
        if (!is_valid()) return false;
        return (best_bid >= ara_price * 0.999) && (ask_qty == 0);
    }

    // checks if stock is locked at arb floor with zero bid liquidity
    bool is_arb_locked(Price best_ask, Quantity bid_qty) const noexcept {
        if (!is_valid()) return false;
        return (best_ask <= arb_price * 1.001) && (bid_qty == 0);
    }
};

} // namespace curb


