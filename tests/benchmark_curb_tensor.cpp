#include <iostream>
#include <chrono>
#include <vector>
#include <atomic>
#include <cstdlib>
#include <map>
#include <cstdint>
#include <cassert>

#include "curb/core/compact_event.hpp"
#include "curb/core/flat_orderbook.hpp"
#include "curb/core/symbol_registry.hpp"
#include "curb/sim/fast_fifo_queue.hpp"

// global heap allocation counter for strict zero-allocation verification
static std::atomic<size_t> g_hot_path_allocations{0};
static bool g_tracking_enabled{false};

void* operator new(size_t size) {
    if (g_tracking_enabled) {
        g_hot_path_allocations.fetch_add(1, std::memory_order_relaxed);
    }
    return std::malloc(size);
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, size_t) noexcept {
    std::free(ptr);
}

int main() {
    std::cout << "=================================================================\n";
    std::cout << "   CURB-TENSOR MICROSECOND BENCHMARK & ALLOCATION AUDIT          \n";
    std::cout << "=================================================================\n";

    constexpr size_t NUM_EVENTS = 10'000'000;

    // -------------------------------------------------------------
    // Test 1: FlatOrderBook 10M events throughput & 0 malloc check
    // -------------------------------------------------------------
    std::cout << "[1/3] Benchmarking FlatOrderBook across " << NUM_EVENTS << " events...\n";

    curb::FlatOrderBook flat_book;
    flat_book.init_bounds(1, 5000);

    // warm-up cache
    for (int32_t t = 100; t <= 120; ++t) {
        flat_book.set_level(curb::CompactSide::Buy, t, 1000, 5);
        flat_book.set_level(curb::CompactSide::Sell, t + 50, 1000, 5);
    }

    g_hot_path_allocations.store(0);
    g_tracking_enabled = true;

    auto start_flat = std::chrono::high_resolution_clock::now();

    uint64_t dummy_checksum = 0;
    for (size_t i = 0; i < NUM_EVENTS; ++i) {
        int32_t tick = 100 + static_cast<int32_t>(i % 40);
        uint32_t qty = 500 + static_cast<uint32_t>((i * 7) % 5000);
        curb::CompactSide side = (i & 1) ? curb::CompactSide::Buy : curb::CompactSide::Sell;

        flat_book.set_level(side, tick, qty, 2);
        dummy_checksum += flat_book.best_bid_volume() + flat_book.best_ask_volume();
    }

    auto end_flat = std::chrono::high_resolution_clock::now();
    g_tracking_enabled = false;

    std::chrono::duration<double> flat_dur = end_flat - start_flat;
    double flat_ops_sec = static_cast<double>(NUM_EVENTS) / flat_dur.count();
    double flat_ns_per_op = (flat_dur.count() * 1e9) / static_cast<double>(NUM_EVENTS);
    size_t flat_allocs = g_hot_path_allocations.load();

    std::cout << "      Duration:         " << flat_dur.count() * 1000.0 << " ms\n";
    std::cout << "      Throughput:       " << (flat_ops_sec / 1e6) << " Million events/sec\n";
    std::cout << "      Latency / op:     " << flat_ns_per_op << " ns\n";
    std::cout << "      Heap Allocations: " << flat_allocs << " (strictly zero!)\n";
    std::cout << "      Checksum:         " << dummy_checksum << "\n";

    if (flat_allocs > 0) {
        std::cerr << "FAIL: Hot-path heap allocations detected in FlatOrderBook!\n";
        return 1;
    }

    // -------------------------------------------------------------
    // Test 2: Legacy std::map OrderBook baseline comparison
    // -------------------------------------------------------------
    std::cout << "\n[2/3] Benchmarking Legacy std::map OrderBook across " << (NUM_EVENTS / 5) << " events...\n";

    std::map<int32_t, uint32_t> map_bids;
    std::map<int32_t, uint32_t> map_asks;

    auto start_map = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < (NUM_EVENTS / 5); ++i) {
        int32_t tick = 100 + static_cast<int32_t>(i % 40);
        uint32_t qty = 500 + static_cast<uint32_t>((i * 7) % 5000);
        if (i & 1) {
            map_bids[tick] = qty;
        } else {
            map_asks[tick] = qty;
        }
    }
    auto end_map = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> map_dur = end_map - start_map;
    double map_ops_sec = static_cast<double>(NUM_EVENTS / 5) / map_dur.count();
    double speedup = flat_ops_sec / map_ops_sec;

    std::cout << "      Legacy std::map:  " << (map_ops_sec / 1e6) << " Million events/sec\n";
    std::cout << "      Speedup factor:   " << speedup << "x faster than std::map\n";

    // -------------------------------------------------------------
    // Test 3: FastFifoQueueMatcher 1M queue allocations & fills
    // -------------------------------------------------------------
    std::cout << "\n[3/3] Benchmarking FastFifoQueueMatcher across 1,000,000 matches...\n";
    curb::FastFifoQueueMatcher matcher;

    // submit orders
    for (uint64_t id = 1; id <= 128; ++id) {
        curb::OrderRequest req{};
        req.order_id = id;
        req.symbol_id = 1;
        req.side = curb::Side::Buy;
        req.price = 100.0;
        req.quantity = 1000;
        req.explicit_queue_ahead = 5000;
        matcher.submit_order(req);
    }

    g_hot_path_allocations.store(0);
    g_tracking_enabled = true;

    auto start_matcher = std::chrono::high_resolution_clock::now();
    constexpr size_t MATCHER_OPS = 1'000'000;
    for (size_t i = 0; i < MATCHER_OPS; ++i) {
        matcher.on_level_cancel(1, curb::Side::Buy, 100.0, 50, 0.50);
    }
    auto end_matcher = std::chrono::high_resolution_clock::now();
    g_tracking_enabled = false;

    std::chrono::duration<double> matcher_dur = end_matcher - start_matcher;
    double matcher_ops_sec = static_cast<double>(MATCHER_OPS) / matcher_dur.count();
    size_t matcher_allocs = g_hot_path_allocations.load();

    std::cout << "      Throughput:       " << (matcher_ops_sec / 1e6) << " Million matches/sec\n";
    std::cout << "      Heap Allocations: " << matcher_allocs << " (strictly zero!)\n";

    if (matcher_allocs > 0) {
        std::cerr << "FAIL: Hot-path heap allocations detected in FastFifoQueueMatcher!\n";
        return 1;
    }

    std::cout << "\n=================================================================\n";
    std::cout << "   ALL BENCHMARK & ZERO-ALLOCATION TARGETS VERIFIED!            \n";
    std::cout << "=================================================================\n";

    return 0;
}
