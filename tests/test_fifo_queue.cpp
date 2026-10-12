#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "curb/core/types.hpp"
#include "curb/sim/fifo_queue.hpp"
#include "curb/sim/flight_recorder.hpp"

using namespace curb;

TEST_CASE("FifoQueue: Queue depletion and priority", "[fifo_queue]") {
    FifoQueueMatcher matcher;

    // placed limit buy at 200 with 1,000 shares ahead in queue
    matcher.place_order(1, "VKTR", Side::Buy, 200.0, 500, /* queue_ahead = */ 1000);

    // 1. trade of 400 shares prints at 200: queue_ahead decreases to 600, NO fill yet
    auto fills1 = matcher.on_market_trade("VKTR", 200.0, 400);
    REQUIRE(fills1.empty());
    REQUIRE(matcher.active_orders()[0].queue_ahead == 600);

    // 2. trade of 600 shares prints at 200: queue_ahead reaches 0, NO fill yet
    auto fills2 = matcher.on_market_trade("VKTR", 200.0, 600);
    REQUIRE(fills2.empty());
    REQUIRE(matcher.active_orders()[0].queue_ahead == 0);

    // 3. trade of 300 shares prints at 200: partial fill of 300 shares!
    auto fills3 = matcher.on_market_trade("VKTR", 200.0, 300);
    REQUIRE(fills3.size() == 1);
    REQUIRE(fills3[0].quantity == 300);
    REQUIRE(fills3[0].price == 200.0);
    REQUIRE(matcher.active_orders()[0].filled_quantity == 300);
    REQUIRE(matcher.active_orders()[0].remaining_quantity() == 200);

    // 4. trade prints at 198 (below 200): level swept, remaining 200 shares fill!
    auto fills4 = matcher.on_market_trade("VKTR", 198.0, 500);
    REQUIRE(fills4.size() == 1);
    REQUIRE(fills4[0].quantity == 200);
    REQUIRE(matcher.active_orders().empty()); // order completely finished
}

TEST_CASE("FlightRecorder: Zero allocation ring buffer", "[flight_recorder]") {
    FlightRecorder recorder;
    REQUIRE(recorder.size() == 0);

    FlightRecord r1{1000, FlightEventType::OrderPlaced, 1, 200.0, 500, 1000, 10000000.0};
    FlightRecord r2{2000, FlightEventType::OrderFilled, 1, 200.0, 500, 0, 9900000.0};

    recorder.record(r1);
    recorder.record(r2);

    REQUIRE(recorder.size() == 2);
    auto dumped = recorder.dump_recent(2);
    REQUIRE(dumped.size() == 2);
    REQUIRE(dumped[0].timestamp_ns == 1000);
    REQUIRE(dumped[1].timestamp_ns == 2000);
}