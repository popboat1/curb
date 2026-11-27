#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <new>
#include <vector>

#include "curb/core/compact_event.hpp"
#include "curb/core/flat_orderbook.hpp"
#include "curb/feed/binary_mmap_feed.hpp"
#include "curb/sim/fast_fifo_queue.hpp"
#include "curb/tensor_engine.hpp"

#if defined(__SANITIZE_ADDRESS__)
#define CURB_HAS_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define CURB_HAS_ASAN 1
#else
#define CURB_HAS_ASAN 0
#endif
#else
#define CURB_HAS_ASAN 0
#endif

static std::atomic<size_t> g_hot_path_allocations{0};
static thread_local bool g_tracking_enabled{false};
static volatile uint64_t g_sink{0};

#if !CURB_HAS_ASAN
static void* tracked_malloc(size_t size) {
    if (g_tracking_enabled) {
        g_hot_path_allocations.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(size == 0 ? 1 : size);
    if (!p) throw std::bad_alloc{};
    return p;
}

static void* tracked_aligned_alloc(size_t size, size_t alignment) {
    if (g_tracking_enabled) {
        g_hot_path_allocations.fetch_add(1, std::memory_order_relaxed);
    }
    size_t align = std::max(alignment, sizeof(void*));
    size_t sz = std::max(size, align);
    size_t rounded = ((sz + align - 1) / align) * align;
    void* p = std::aligned_alloc(align, rounded);
    if (!p) throw std::bad_alloc{};
    return p;
}

void* operator new(size_t size) { return tracked_malloc(size); }
void* operator new[](size_t size) { return tracked_malloc(size); }
void* operator new(size_t size, std::align_val_t align) {
    return tracked_aligned_alloc(size, static_cast<size_t>(align));
}
void* operator new[](size_t size, std::align_val_t align) {
    return tracked_aligned_alloc(size, static_cast<size_t>(align));
}

void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr, size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, size_t, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, size_t, std::align_val_t) noexcept { std::free(ptr); }
#endif

int main() {
    namespace fs = std::filesystem;

    std::cout << "=================================================================\n";
    std::cout << "   CURB-TENSOR MICROSECOND BENCHMARK & ALLOCATION AUDIT          \n";
    std::cout << "=================================================================\n";
#if CURB_HAS_ASAN
    std::cout << "[note] ASan build: global operator new hooks disabled; run Release for allocation audit.\n";
#endif

    constexpr size_t NUM_BOOK_EVENTS = 10'000'000;

    // -------------------------------------------------------------
    // 1. Non-crossed FlatOrderBook with active BBO clears & updates
    // -------------------------------------------------------------
    std::cout << "[1/4] Benchmarking FlatOrderBook across " << NUM_BOOK_EVENTS << " events...\n";
    curb::FlatOrderBook flat_book;
    flat_book.init_bounds(900, 1100);

    for (int32_t t = 950; t <= 999; ++t) {
        flat_book.set_level(curb::CompactSide::Buy, t, 1000, 5);
    }
    for (int32_t t = 1001; t <= 1050; ++t) {
        flat_book.set_level(curb::CompactSide::Sell, t, 1000, 5);
    }

    g_hot_path_allocations.store(0);
    g_tracking_enabled = true;

    auto start_flat = std::chrono::steady_clock::now();
    uint64_t flat_checksum = 0;
    for (size_t i = 0; i < NUM_BOOK_EVENTS; ++i) {
        bool is_bid = (i & 1) == 0;
        int32_t tick = is_bid
            ? (950 + static_cast<int32_t>(i % 50))
            : (1001 + static_cast<int32_t>(i % 50));
        curb::CompactSide side = is_bid ? curb::CompactSide::Buy : curb::CompactSide::Sell;

        if ((i & 15) == 0) {
            int32_t bbo = is_bid ? flat_book.best_bid_tick() : flat_book.best_ask_tick();
            if (bbo != curb::FlatOrderBook::NO_TICK) {
                flat_book.clear_level(side, bbo);
            }
            flat_book.set_level(side, tick, 800 + static_cast<uint32_t>(i % 500), 3);
        } else if ((i & 3) == 0) {
            flat_book.apply_delta(side, tick, 50, 1);
        } else {
            flat_book.set_level(side, tick, 500 + static_cast<uint32_t>((i * 7) % 5000), 2);
        }

        flat_checksum += static_cast<uint64_t>(flat_book.best_bid_volume() + flat_book.best_ask_volume());
    }
    auto end_flat = std::chrono::steady_clock::now();
    g_tracking_enabled = false;
    g_sink ^= flat_checksum;

    if (flat_book.is_crossed()) {
        std::cerr << "FAIL: FlatOrderBook crossed during non-crossed benchmark!\n";
        return 1;
    }

    std::chrono::duration<double> flat_dur = end_flat - start_flat;
    double flat_ops_sec = static_cast<double>(NUM_BOOK_EVENTS) / flat_dur.count();
    double flat_ns_per_op = (flat_dur.count() * 1e9) / static_cast<double>(NUM_BOOK_EVENTS);
    size_t flat_allocs = g_hot_path_allocations.load();

    std::cout << "      Duration:         " << flat_dur.count() * 1000.0 << " ms\n";
    std::cout << "      Throughput:       " << (flat_ops_sec / 1e6) << " Million events/sec\n";
    std::cout << "      Latency / op:     " << flat_ns_per_op << " ns\n";
    std::cout << "      Heap Allocations: " << flat_allocs << "\n";
    std::cout << "      Checksum:         " << flat_checksum << "\n";

    if (flat_allocs > 0) {
        std::cerr << "FAIL: Hot-path heap allocations detected in FlatOrderBook!\n";
        return 1;
    }

    // -------------------------------------------------------------
    // 2. Legacy std::map OrderBook baseline
    // -------------------------------------------------------------
    constexpr size_t NUM_MAP_EVENTS = NUM_BOOK_EVENTS / 5;
    std::cout << "\n[2/4] Benchmarking Legacy std::map OrderBook across " << NUM_MAP_EVENTS << " events...\n";
    std::map<int32_t, uint32_t> map_bids;
    std::map<int32_t, uint32_t> map_asks;
    for (int32_t t = 950; t <= 999; ++t) map_bids[t] = 1000;
    for (int32_t t = 1001; t <= 1050; ++t) map_asks[t] = 1000;

    auto start_map = std::chrono::steady_clock::now();
    uint64_t map_checksum = 0;
    for (size_t i = 0; i < NUM_MAP_EVENTS; ++i) {
        bool is_bid = (i & 1) == 0;
        int32_t tick = is_bid
            ? (950 + static_cast<int32_t>(i % 50))
            : (1001 + static_cast<int32_t>(i % 50));
        if ((i & 15) == 0) {
            if (is_bid && !map_bids.empty()) map_bids.erase(std::prev(map_bids.end()));
            if (!is_bid && !map_asks.empty()) map_asks.erase(map_asks.begin());
        }
        if (is_bid) {
            map_bids[tick] = 500 + static_cast<uint32_t>((i * 7) % 5000);
        } else {
            map_asks[tick] = 500 + static_cast<uint32_t>((i * 7) % 5000);
        }
        uint32_t bbv = map_bids.empty() ? 0 : map_bids.rbegin()->second;
        uint32_t bav = map_asks.empty() ? 0 : map_asks.begin()->second;
        map_checksum += static_cast<uint64_t>(bbv + bav);
    }
    auto end_map = std::chrono::steady_clock::now();
    g_sink ^= map_checksum;

    std::chrono::duration<double> map_dur = end_map - start_map;
    double map_ops_sec = static_cast<double>(NUM_MAP_EVENTS) / map_dur.count();
    double speedup = flat_ops_sec / map_ops_sec;
    std::cout << "      Legacy std::map:  " << (map_ops_sec / 1e6) << " Million events/sec\n";
    std::cout << "      Speedup factor:   " << speedup << "x faster than std::map\n";

    // -------------------------------------------------------------
    // 3. FastFifoQueueMatcher real trade matching + cancel depletion
    // -------------------------------------------------------------
    constexpr size_t MATCHER_OPS = 1'000'000;
    std::cout << "\n[3/4] Benchmarking FastFifoQueueMatcher across " << MATCHER_OPS << " trade/cancel ops...\n";
    curb::FastFifoQueueMatcher matcher;
    uint64_t next_oid = 1;
    auto submit_replenish = [&](uint64_t oid, curb::Price px) {
        curb::OrderRequest req{};
        req.order_id = oid;
        req.symbol_id = 1;
        req.side = curb::Side::Buy;
        req.price = px;
        req.quantity = 200;
        req.explicit_queue_ahead = 300;
        matcher.submit_order(req);
    };
    for (size_t k = 0; k < 64; ++k) {
        submit_replenish(next_oid++, 100.0 + static_cast<double>(k % 4));
    }

    std::array<curb::Fill, curb::FastFifoQueueMatcher::MAX_ACTIVE_ORDERS> fill_buf{};
    uint64_t total_fills = 0;
    uint64_t fill_qty_sum = 0;

    g_hot_path_allocations.store(0);
    g_tracking_enabled = true;
    auto start_matcher = std::chrono::steady_clock::now();
    for (size_t i = 0; i < MATCHER_OPS; ++i) {
        curb::Price px = 100.0 + static_cast<double>(i % 4);
        if ((i & 3) == 0) {
            matcher.on_level_cancel(1, curb::Side::Buy, px, 50, 500, 0.45);
        } else {
            size_t nf = matcher.on_market_trade(1, px, 250, static_cast<int64_t>(i + 1), fill_buf);
            total_fills += nf;
            for (size_t f = 0; f < nf; ++f) {
                fill_qty_sum += static_cast<uint64_t>(fill_buf[f].quantity);
            }
            if (matcher.active_order_count() < 48) {
                submit_replenish(next_oid++, px);
            }
        }
    }
    auto end_matcher = std::chrono::steady_clock::now();
    g_tracking_enabled = false;
    g_sink ^= fill_qty_sum;

    std::chrono::duration<double> matcher_dur = end_matcher - start_matcher;
    double matcher_ops_sec = static_cast<double>(MATCHER_OPS) / matcher_dur.count();
    size_t matcher_allocs = g_hot_path_allocations.load();

    std::cout << "      Throughput:       " << (matcher_ops_sec / 1e6) << " Million ops/sec\n";
    std::cout << "      Total Fills:      " << total_fills << " (" << fill_qty_sum << " shares)\n";
    std::cout << "      Heap Allocations: " << matcher_allocs << "\n";

    if (total_fills == 0 || matcher_allocs > 0) {
        std::cerr << "FAIL: FastFifoQueueMatcher produced zero fills or allocated on hot path!\n";
        return 1;
    }

    // -------------------------------------------------------------
    // 4. End-to-end TensorEngine replay from BinaryMmapFeed
    // -------------------------------------------------------------
    constexpr size_t ENGINE_EVENTS = 500'000;
    std::cout << "\n[4/4] Benchmarking end-to-end TensorEngine across " << ENGINE_EVENTS << " events...\n";
    fs::path tmp_dat = fs::temp_directory_path() / "curb_tensor_bench.dat";
    {
        std::ofstream out(tmp_dat, std::ios::binary);
        curb::CompactFileHeader hdr{};
        hdr.event_count = ENGINE_EVENTS;
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

        // synthesize alternating imbalanced book depth + oscillating trades to trigger entries/TP/SL
        for (size_t i = 0; i < ENGINE_EVENTS; ++i) {
            curb::CompactMarketEvent ev{};
            ev.timestamp_ns = 1'700'000'000'000'000'000LL + static_cast<int64_t>(i * 1'000'000LL);
            ev.order_id = 10'000 + i;
            size_t phase = (i / 400) % 4;
            int32_t px = 1000;
            if (phase == 1) px = 1060;
            else if (phase == 2) px = 1120;
            else if (phase == 3) px = 960;

            ev.symbol_id = 0;
            ev.board = static_cast<uint8_t>(curb::CompactBoard::Regular);
            if (i % 3 == 0) {
                ev.action = static_cast<uint8_t>(curb::CompactAction::Modify);
                ev.side = static_cast<uint8_t>(curb::CompactSide::Buy);
                ev.price_ticks = px;
                ev.quantity = 4000;
            } else if (i % 3 == 1) {
                ev.action = static_cast<uint8_t>(curb::CompactAction::Modify);
                ev.side = static_cast<uint8_t>(curb::CompactSide::Sell);
                ev.price_ticks = px + 5;
                ev.quantity = 500;
            } else {
                ev.action = static_cast<uint8_t>(curb::CompactAction::Trade);
                ev.side = static_cast<uint8_t>(curb::CompactSide::Buy);
                ev.price_ticks = px;
                ev.quantity = 1500;
            }
            out.write(reinterpret_cast<const char*>(&ev), sizeof(ev));
        }
    }

    curb::BinaryMmapFeed feed(tmp_dat.string());
    curb::TensorEngineConfig ecfg{};
    ecfg.initial_cash = 100'000'000.0;
    ecfg.tick_value = 1.0;
    ecfg.record_equity_curve = true;

    curb::ParameterizedStrategyConfig scfg{};
    scfg.shark_score_entry_long = 0.50;
    scfg.take_profit_1 = 0.05;
    scfg.take_profit_2 = 0.10;
    scfg.stop_loss = 0.03;
    scfg.fixed_order_quantity = 1000;

    curb::TensorEngine engine(ecfg);
    engine.prepare(feed, 0, feed.total_events());

    g_hot_path_allocations.store(0);
    g_tracking_enabled = true;
    auto start_eng = std::chrono::steady_clock::now();
    engine.replay_prepared(feed, 0, feed.total_events(), scfg);
    auto end_eng = std::chrono::steady_clock::now();
    g_tracking_enabled = false;

    auto res = engine.finalize_result();
    fs::remove(tmp_dat);

    std::chrono::duration<double> eng_dur = end_eng - start_eng;
    double eng_ops_sec = static_cast<double>(ENGINE_EVENTS) / eng_dur.count();
    size_t eng_allocs = g_hot_path_allocations.load();
    g_sink ^= static_cast<uint64_t>(res.total_fills + res.trades.size());

    std::cout << "      Duration:         " << eng_dur.count() * 1000.0 << " ms\n";
    std::cout << "      Throughput:       " << (eng_ops_sec / 1e6) << " Million events/sec\n";
    std::cout << "      Total Fills:      " << res.total_fills << "\n";
    std::cout << "      Round-Trip Trades:" << res.trades.size() << "\n";
    std::cout << "      Heap Allocations: " << eng_allocs << "\n";

    if (res.events_processed != ENGINE_EVENTS || res.total_fills == 0 || res.trades.empty() || eng_allocs > 0) {
        std::cerr << "FAIL: TensorEngine benchmark failed verification!\n";
        return 1;
    }

    std::cout << "\n=================================================================\n";
    std::cout << "   ALL BENCHMARK & ZERO-ALLOCATION TARGETS VERIFIED!            \n";
    std::cout << "=================================================================\n";
    return 0;
}
