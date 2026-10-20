#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <cmath>
#include <optional>
#include <vector>
#include <unordered_map>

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

enum class RejectReason : uint8_t {
    None = 0,
    InvalidPriceOrQty = 1,
    PriceOutOfLimits = 2,
    InvalidTick = 3,
    InvalidLot = 4,
    DuplicateOrderId = 5,
    UnknownOrder = 6,
    SessionClosed = 7,
    InsufficientCash = 8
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

// universal instrument specification across equities, futures, fx, and spot crypto
struct InstrumentSpec {
    uint32_t symbol_id{0};
    std::string symbol{};
    double multiplier{1.0};    // contract value multiplier (e.g., 1.0 equity, 5.0 CME BTC futures)
    Quantity lot_size{1};      // minimum tradable lot in scaled Quantity units (e.g., 100 shares on IDX)
    uint8_t qty_precision{0};  // decimal places for fractional quantities (0 = integer, 8 = satoshis)
    InstrumentLimits limits{};

    constexpr Quantity qty_scale() const noexcept {
        Quantity s = 1;
        for (uint8_t i = 0; i < qty_precision; ++i) s *= 10;
        return s;
    }

    // converts user-facing double quantity (e.g. 0.025 BTC) into exact integer Quantity
    Quantity to_qty(double raw_qty) const noexcept {
        return static_cast<Quantity>(std::llround(raw_qty * static_cast<double>(qty_scale())));
    }

    // converts internal integer Quantity back to user-facing double quantity
    double from_qty(Quantity q) const noexcept {
        return static_cast<double>(q) / static_cast<double>(qty_scale());
    }

    // checks that internal quantity is a positive multiple of the minimum lot size
    constexpr bool is_valid_lot(Quantity q) const noexcept {
        return q > 0 && lot_size > 0 && (q % lot_size == 0);
    }

    // economic notional = price * unscaled_quantity * contract_multiplier
    double notional(Price price, Quantity q) const noexcept {
        return price * from_qty(q) * multiplier;
    }

    static InstrumentSpec idx_equity(std::string sym,
                                     Price prev_close = 0.0,
                                     Price ara = 0.0,
                                     Price arb = 0.0,
                                     uint32_t id = 0) {
        return InstrumentSpec{id, std::move(sym), 1.0, 100, 0, InstrumentLimits{ara, arb, prev_close}};
    }
};

// structured order submission request
struct OrderRequest {
    OrderId order_id{0};
    std::string symbol{};
    Side side{Side::Buy};
    OrderType order_type{OrderType::Limit};
    TimeInForce tif{TimeInForce::Day};
    Price price{0.0};
    Quantity quantity{0};
    std::optional<Quantity> explicit_queue_ahead{};
    uint32_t queue_number{0};
    int64_t timestamp_ns{0};
    uint16_t symbol_id{0};
};

// bidirectional registry mapping ticker strings to dense 1-based integer symbol_ids for o(1) hot-path lookup
class SymbolRegistry {
private:
    std::vector<std::string> id_to_symbol_{""}; // index 0 reserved for unknown/unset
    std::unordered_map<std::string, uint32_t> symbol_to_id_;

public:
    uint32_t intern(const std::string& symbol) {
        if(symbol.empty()) return 0;
        auto it = symbol_to_id_.find(symbol);
        if (it != symbol_to_id_.end()) return it->second;

        uint32_t id = static_cast<uint32_t>(id_to_symbol_.size());
        id_to_symbol_.push_back(symbol);
        symbol_to_id_.emplace(symbol, id);
        return id;
    }

    uint32_t find_id(const std::string& symbol) const noexcept {
        auto it = symbol_to_id_.find(symbol);
        return (it != symbol_to_id_.end()) ? it->second : 0;
    }

    std::string_view symbol_of(uint32_t id) const noexcept {
        if (id == 0 || id >= id_to_symbol_.size()) return {};
        return id_to_symbol_[id];
    }
    
    size_t size() const noexcept {
        return id_to_symbol_.size() - 1;
    }
};

} // namespace curb


