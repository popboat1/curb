#include <catch2/catch_test_macros.hpp>
#include <fstream>
#include <filesystem>
#include <vector>
#include "curb/core/compact_event.hpp"
#include "curb/feed/binary_mmap_feed.hpp"

namespace fs = std::filesystem;

TEST_CASE("BinaryMmapFeed: zero-copy memory mapping, iteration, seek, and error handling", "[feed]") {
    fs::path temp_dir = fs::temp_directory_path() / "curb_mmap_test";
    fs::create_directories(temp_dir);
    fs::path test_file = temp_dir / "events.dat";

    // prepare 100 deterministic compact events
    constexpr size_t NUM_EVENTS = 100;
    std::vector<curb::CompactMarketEvent> events(NUM_EVENTS);
    for (size_t i = 0; i < NUM_EVENTS; ++i) {
        events[i].timestamp_ns = 1'000'000'000LL + static_cast<int64_t>(i * 100);
        events[i].order_id = 1000 + i;
        events[i].price_ticks = 200 + static_cast<int32_t>(i % 10);
        events[i].quantity = 50 + static_cast<uint32_t>(i * 5);
        events[i].symbol_id = static_cast<uint16_t>(i % 3);
        events[i].action = static_cast<uint8_t>(i % 4);
        events[i].side = static_cast<uint8_t>(i % 2);
        events[i].board = 0;
        events[i].flags = static_cast<uint8_t>(i & 0x01);
    }

    // write raw binary to disk
    {
        std::ofstream out(test_file, std::ios::binary);
        out.write(reinterpret_cast<const char*>(events.data()), sizeof(curb::CompactMarketEvent) * NUM_EVENTS);
    }

    SECTION("mmap reading and field verification") {
        curb::BinaryMmapFeed feed(test_file.string());
        REQUIRE(feed.total_events() == NUM_EVENTS);
        REQUIRE(feed.has_next());
        REQUIRE(feed.current_index() == 0);

        // peek should not advance cursor
        const auto* peek_ev = feed.peek();
        REQUIRE(peek_ev != nullptr);
        REQUIRE(peek_ev->order_id == 1000);
        REQUIRE(feed.current_index() == 0);

        // iterate all events sequentially
        for (size_t i = 0; i < NUM_EVENTS; ++i) {
            REQUIRE(feed.has_next());
            REQUIRE(feed.current_index() == i);
            const auto* ev = feed.next();
            REQUIRE(ev != nullptr);
            REQUIRE(ev->timestamp_ns == events[i].timestamp_ns);
            REQUIRE(ev->order_id == events[i].order_id);
            REQUIRE(ev->price_ticks == events[i].price_ticks);
            REQUIRE(ev->quantity == events[i].quantity);
            REQUIRE(ev->symbol_id == events[i].symbol_id);
            REQUIRE(ev->action == events[i].action);
            REQUIRE(ev->side == events[i].side);
        }

        REQUIRE_FALSE(feed.has_next());
        REQUIRE(feed.next() == nullptr);
        REQUIRE(feed.peek() == nullptr);

        // seek and reset
        feed.seek_to(42);
        REQUIRE(feed.current_index() == 42);
        const auto* ev42 = feed.next();
        REQUIRE(ev42 != nullptr);
        REQUIRE(ev42->order_id == events[42].order_id);

        feed.reset();
        REQUIRE(feed.current_index() == 0);
        REQUIRE(feed.peek()->order_id == 1000);
    }

    SECTION("empty file handling") {
        fs::path empty_file = temp_dir / "empty.dat";
        {
            std::ofstream out(empty_file, std::ios::binary);
        }
        curb::BinaryMmapFeed empty_feed(empty_file.string());
        REQUIRE(empty_feed.total_events() == 0);
        REQUIRE_FALSE(empty_feed.has_next());
        REQUIRE(empty_feed.next() == nullptr);
        fs::remove(empty_file);
    }

    SECTION("invalid file size error handling") {
        fs::path corrupted_file = temp_dir / "corrupted.dat";
        {
            std::ofstream out(corrupted_file, std::ios::binary);
            std::vector<char> junk(75, 0); // 75 bytes is not a multiple of 64
            out.write(junk.data(), junk.size());
        }
        REQUIRE_THROWS_AS(curb::BinaryMmapFeed(corrupted_file.string()), std::runtime_error);
        fs::remove(corrupted_file);
    }

    SECTION("nonexistent file throws") {
        REQUIRE_THROWS_AS(curb::BinaryMmapFeed((temp_dir / "does_not_exist.dat").string()), std::runtime_error);
    }

    SECTION("directory path throws and headered files + enum parity work") {
        REQUIRE_THROWS_AS(curb::BinaryMmapFeed(temp_dir.string()), std::runtime_error);

        fs::path hdr_file = temp_dir / "headered.dat";
        {
            std::ofstream out(hdr_file, std::ios::binary);
            curb::CompactFileHeader hdr{};
            hdr.event_count = 2;
            out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            curb::CompactMarketEvent e0{};
            e0.timestamp_ns = 1000;
            e0.action = static_cast<uint8_t>(curb::CompactAction::Add);
            e0.side = static_cast<uint8_t>(curb::CompactSide::Buy);
            curb::CompactMarketEvent e1{};
            e1.timestamp_ns = 2000;
            e1.action = static_cast<uint8_t>(curb::CompactAction::Trade);
            e1.side = static_cast<uint8_t>(curb::CompactSide::Sell);
            out.write(reinterpret_cast<const char*>(&e0), sizeof(e0));
            out.write(reinterpret_cast<const char*>(&e1), sizeof(e1));
        }

        curb::BinaryMmapFeed hfeed(hdr_file.string());
        REQUIRE(hfeed.has_header());
        REQUIRE(hfeed.total_events() == 2);
        auto r0 = hfeed.at(0);
        auto r1 = hfeed.at(1);
        REQUIRE(curb::to_mbo_action(r0.action) == curb::MboAction::Add);
        REQUIRE(curb::to_side(r0.side) == curb::Side::Buy);
        REQUIRE(curb::to_mbo_action(r1.action) == curb::MboAction::Trade);
        REQUIRE(curb::to_side(r1.side) == curb::Side::Sell);
        fs::remove(hdr_file);
    }

    // cleanup
    fs::remove_all(temp_dir);
}
