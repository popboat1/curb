#pragma once

#include <bit>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include "curb/core/types.hpp"
#include "curb/feed/mbo_action.hpp"

namespace curb {

static_assert(std::endian::native == std::endian::little,
              "curb binary mmap layout requires a little-endian host");

// compact action values aligned 1-to-1 with MboAction
enum class CompactAction : uint8_t {
    Unknown = 0,
    Add = 1,
    Cancel = 2,
    Modify = 3,
    Execute = 4,
    Trade = 5,
    Reset = 6
};

// compact side values aligned 1-to-1 with Side
enum class CompactSide : uint8_t {
    Buy = 1,
    Sell = 2
};

static_assert(static_cast<uint8_t>(CompactAction::Unknown) == static_cast<uint8_t>(MboAction::Unknown));
static_assert(static_cast<uint8_t>(CompactAction::Add) == static_cast<uint8_t>(MboAction::Add));
static_assert(static_cast<uint8_t>(CompactAction::Cancel) == static_cast<uint8_t>(MboAction::Cancel));
static_assert(static_cast<uint8_t>(CompactAction::Modify) == static_cast<uint8_t>(MboAction::Modify));
static_assert(static_cast<uint8_t>(CompactAction::Execute) == static_cast<uint8_t>(MboAction::Execute));
static_assert(static_cast<uint8_t>(CompactAction::Trade) == static_cast<uint8_t>(MboAction::Trade));
static_assert(static_cast<uint8_t>(CompactAction::Reset) == static_cast<uint8_t>(MboAction::Reset));

static_assert(static_cast<uint8_t>(CompactSide::Buy) == static_cast<uint8_t>(Side::Buy));
static_assert(static_cast<uint8_t>(CompactSide::Sell) == static_cast<uint8_t>(Side::Sell));

constexpr Side to_side(uint8_t raw_side) noexcept {
    return (raw_side == static_cast<uint8_t>(CompactSide::Sell)) ? Side::Sell : Side::Buy;
}

constexpr CompactSide to_compact_side(Side side) noexcept {
    return (side == Side::Sell) ? CompactSide::Sell : CompactSide::Buy;
}

constexpr MboAction to_mbo_action(uint8_t raw_action) noexcept {
    return (raw_action <= static_cast<uint8_t>(MboAction::Reset))
        ? static_cast<MboAction>(raw_action)
        : MboAction::Unknown;
}

constexpr CompactAction to_compact_action(MboAction action) noexcept {
    return static_cast<CompactAction>(static_cast<uint8_t>(action));
}

// idx market board classifications
enum class CompactBoard : uint8_t {
    Regular = 0,    // regular continuous auction board
    Negotiated = 1, // negotiated block board
    Cash = 2        // immediate cash settlement board
};

// optional 64-byte header for self-describing .dat streams; high bit in magic[7] never matches non-negative timestamp_ns
struct alignas(64) CompactFileHeader {
    static constexpr char kMagic[8] = {'C', 'U', 'R', 'B', 'D', 'A', 'T', static_cast<char>(0x89)};
    static constexpr uint32_t kVersion = 1;
    static constexpr uint8_t kLittleEndian = 1;

    char magic[8]{'C', 'U', 'R', 'B', 'D', 'A', 'T', static_cast<char>(0x89)};
    uint32_t version{kVersion};
    uint32_t record_size{64};
    uint64_t event_count{0};
    uint8_t endian{kLittleEndian};
    uint8_t reserved[39]{};

    bool has_valid_magic() const noexcept {
        return std::memcmp(magic, kMagic, sizeof(kMagic)) == 0;
    }
};

static_assert(sizeof(CompactFileHeader) == 64, "CompactFileHeader must be exactly 64 bytes");
static_assert(std::is_trivially_copyable_v<CompactFileHeader>);
static_assert(std::is_standard_layout_v<CompactFileHeader>);

// 64-byte cache-line aligned little-endian pod event
struct alignas(64) CompactMarketEvent {
    int64_t timestamp_ns{0};     // monotonic exchange event timestamp in nanoseconds
    uint64_t order_id{0};        // unique exchange order identifier
    int32_t price_ticks{0};      // discrete integer tick offset relative to instrument base
    uint32_t quantity{0};        // event share or lot volume
    uint16_t symbol_id{0};       // dense interned symbol identifier
    uint8_t action{0};           // CompactAction enum value
    uint8_t side{0};             // CompactSide enum value
    uint8_t board{0};            // CompactBoard enum value
    uint8_t flags{0};            // bitflags for synthetic or aggressive liquidity tags
    char padding[34]{0};         // explicit padding to ensure exact 64-byte l1 cache alignment
};

static_assert(sizeof(CompactMarketEvent) == 64, "CompactMarketEvent must be exactly 64 bytes");
static_assert(alignof(CompactMarketEvent) == 64, "CompactMarketEvent must be aligned to 64 bytes");
static_assert(std::is_trivially_copyable_v<CompactMarketEvent>, "CompactMarketEvent must be trivially copyable");
static_assert(std::is_standard_layout_v<CompactMarketEvent>, "CompactMarketEvent must be standard layout");

} // namespace curb
