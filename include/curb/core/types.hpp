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

} // namespace curb


