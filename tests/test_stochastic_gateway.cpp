#include <catch2/catch_test_macros.hpp>
#include "curb/sim/stochastic_gateway.hpp"

// verify zero latency deterministic mode vs dual-stage lognormal wire + uniform jitter
TEST_CASE("StochasticGateway: ZeroLatency vs Stochastic priority displacement", "[sim]") {
    curb::StochasticGateway gw_zero(curb::GatewayMode::ZeroLatency);
    int64_t wire_ns = gw_zero.sample_wire_latency_ns(100);
    REQUIRE(wire_ns == 0);
    REQUIRE(gw_zero.sample_matching_jitter_ns() == 0);
    REQUIRE(gw_zero.sample_total_latency_ns(100) == 0);

    curb::StochasticGateway gw_stoch(curb::GatewayMode::RealisticStochastic, 42); // seeded
    int64_t lat_ns = gw_stoch.sample_wire_latency_ns(100);
    REQUIRE(lat_ns > 0);
    REQUIRE(lat_ns >= 5000000); // at least 5ms in nanoseconds

    int64_t jitter_ns = gw_stoch.sample_matching_jitter_ns();
    REQUIRE(jitter_ns >= 1000000); // between 1ms and 5ms
    REQUIRE(jitter_ns <= 5000000);

    int64_t total_ns = gw_stoch.sample_total_latency_ns(100);
    REQUIRE(total_ns >= 6000000);

    // deterministic reproducibility with identical seed
    curb::StochasticGateway gw_stoch_repeat(curb::GatewayMode::RealisticStochastic, 42);
    REQUIRE(gw_stoch_repeat.sample_wire_latency_ns(100) == lat_ns);
    REQUIRE(gw_stoch_repeat.sample_matching_jitter_ns() == jitter_ns);

    // set_seed() must reset internal distribution state even after odd number of draws
    gw_stoch_repeat.sample_wire_latency_ns(100);
    gw_stoch_repeat.set_seed(42);
    REQUIRE(gw_stoch_repeat.sample_wire_latency_ns(100) == lat_ns);
    REQUIRE(gw_stoch_repeat.sample_matching_jitter_ns() == jitter_ns);
}
