#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "curb/core/orderbook.hpp"
#include "curb/strategy/rate_limiter.hpp"
#include "curb/strategy/ml_runner.hpp"
#include "curb/strategy/async_inference_pipeline.hpp"

using namespace curb;

TEST_CASE("RateLimiter: Cooldown and token bucket throttling", "[strategy][ratelimiter]") {
    // 1 second (1,000,000,000 ns) cooldown
    auto cooldown = RateLimiter::cooldown_only(1'000'000'000LL);
    REQUIRE(cooldown.try_acquire(1'000'000'000LL));
    REQUIRE_FALSE(cooldown.try_acquire(1'500'000'000LL)); // 500ms later -> throttled
    REQUIRE(cooldown.try_acquire(2'000'000'000LL));       // 1.0s later -> accepted
    REQUIRE(cooldown.accepted_count() == 2);
    REQUIRE(cooldown.dropped_count() == 1);

    // Token bucket: burst capacity 2, refills at 1 token/sec
    auto bucket = RateLimiter::token_bucket(2.0, 1.0);
    REQUIRE(bucket.try_acquire(0));
    REQUIRE(bucket.try_acquire(100'000'000LL));
    REQUIRE_FALSE(bucket.try_acquire(200'000'000LL)); // bucket empty
    REQUIRE(bucket.try_acquire(1'100'000'000LL));     // +1.0s elapsed -> 1 token refilled
}

TEST_CASE("AsyncInferencePipeline: Book updates during compute latency window", "[strategy][inference]") {
    OrderBook book("BBCA");
    book.update_level(Side::Buy, 9000.0, 5000);
    book.update_level(Side::Sell, 9025.0, 2000);

    // Linear model: score = 0.5 * f0 + 0.5 * f1
    LinearMlModel model({0.5, 0.5}, 0.0, false);
    RateLimiter limiter = RateLimiter::cooldown_only(10'000'000LL); // 10ms cooldown
    AsyncInferencePipeline pipeline(&model, 15'000'000LL, &limiter); // 15ms compute lag

    // T = 100ms: Strategy requests async inference when best ask is 9025
    std::vector<double> features{0.8, 0.6};
    auto req_id = pipeline.request_inference("BBCA", 100'000'000LL, book.best_ask(), features);
    REQUIRE(req_id.has_value());
    REQUIRE(*req_id == 1);
    REQUIRE(pipeline.in_flight_count() == 1);

    // T = 105ms: Duplicate request within 10ms cooldown is throttled
    auto throttled_id = pipeline.request_inference("BBCA", 105'000'000LL, book.best_ask(), features);
    REQUIRE_FALSE(throttled_id.has_value());

    // T = 110ms (while inference is still in-flight): Market sweeps 9025 ask, new best ask is 9050!
    REQUIRE(pipeline.poll_ready(110'000'000LL).empty());
    book.update_level(Side::Sell, 9025.0, 0);
    book.update_level(Side::Sell, 9050.0, 3000);
    REQUIRE(book.best_ask() == Catch::Approx(9050.0));

    // T = 115ms (100ms + 15ms): Inference completes!
    auto ready = pipeline.poll_ready(115'000'000LL);
    REQUIRE(ready.size() == 1);
    REQUIRE(ready[0].request_id == 1);
    REQUIRE(ready[0].primary_score() == Catch::Approx(0.7));
    // Strategy can see that price drifted from trigger_price (9025) to current best_ask (9050)
    REQUIRE(ready[0].trigger_price == Catch::Approx(9025.0));
    REQUIRE(book.best_ask() > ready[0].trigger_price);
}