#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <cmath>

namespace curb {

// basic numeric type
using Price = double;
using Quantity = int64_t;
using Timestamp = int64_t; // nanosecond since unix epoch
using OrderId = uint64_t;

// prices stay double at the api, but levels are keyed/compared on a fixed-point grid.
// 1e-9 matches databento; it absorbs double arithmetic noise (0.1+0.2 != 0.3)
// without assuming a tick size, so it works for idx, us cents, crypto and fx alike.
using PriceKey = int64_t;
inline constexpr double kPriceScale = 1e9;

inline PriceKey to_key(Price p) noexcept {
    return static_cast<PriceKey>(std::llround(p * kPriceScale));
}

inline Price from_key(PriceKey k) noexcept {
    return static_cast<Price>(k) / kPriceScale;
}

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
        PriceKey k = to_key(price);
        return k <= to_key(ara_price) && k >= to_key(arb_price);
    }

    double headroom_ara(Price price) const noexcept {
        if (price <= 0.0 || ara_price <= 0.0) return 0.0;
        return (ara_price - price) / price;
    }

    // checks if stock is locked at ara ceiling with zero ask liquidity
    bool is_ara_locked(Price best_bid, Quantity ask_qty) const noexcept {
        if (!is_valid()) return false;
        return to_key(best_bid) >= to_key(ara_price) && ask_qty == 0;
    }

    // checks if stock is locked at arb floor with zero bid liquidity
    bool is_arb_locked(Price best_ask, Quantity bid_qty) const noexcept {
        if (!is_valid()) return false;
        return to_key(best_ask) <= to_key(arb_price) && bid_qty == 0;
    }
};

} // namespace curb


