#pragma once

#include <cstdint>
#include <type_traits>

namespace curb {

// compact action types matching exchange feed events
enum class CompactAction : uint8_t {
    Add = 0,
    Modify = 1,
    Cancel = 2,
    Trade = 3
};

// compact order side representation
enum class CompactSide : uint8_t {
    Buy = 0,
    Sell = 1
};

// idx market board classifications
enum class CompactBoard : uint8_t {
    Regular = 0,    // regular continuous auction board
    Negotiated = 1, // negotiated block board
    Cash = 2        // immediate cash settlement board
};

// 64-byte cache-line aligned pod event: eliminates heap indirection and fits in l1 line
struct alignas(64) CompactMarketEvent {
    int64_t timestamp_ns{0};     // monotonic exchange event timestamp in nanoseconds
    uint64_t order_id{0};        // unique exchange order identifier
    int32_t price_ticks{0};      // discrete integer tick offset relative to instrument base
    uint32_t quantity{0};        // event share or lot volume
    uint16_t symbol_id{0};       // dense interned symbol identifier
    uint8_t action{0};           // compact action (add, modify, cancel, trade)
    uint8_t side{0};             // compact side (buy, sell)
    uint8_t board{0};            // idx board category (regular, negotiated, cash)
    uint8_t flags{0};            // bitflags for synthetic or aggressive liquidity tags
    char padding[34]{0};         // explicit padding to ensure exact 64-byte l1 cache alignment
};

static_assert(sizeof(CompactMarketEvent) == 64, "CompactMarketEvent must be exactly 64 bytes");
static_assert(alignof(CompactMarketEvent) == 64, "CompactMarketEvent must be aligned to 64 bytes");
static_assert(std::is_trivially_copyable_v<CompactMarketEvent>, "CompactMarketEvent must be trivially copyable");
static_assert(std::is_standard_layout_v<CompactMarketEvent>, "CompactMarketEvent must be standard layout");

} // namespace curb
