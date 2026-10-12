#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "curb/core/types.hpp"
#include "curb/fee/fee_model.hpp"

using namespace curb;

TEST_CASE("Fees: BpsFeeModel asymmetric rates", "[fee]") {
    BpsFeeModel model(15.0, 25.0); // 15 bps buy, 25 bps sell

    Fill buy_fill{Side::Buy, 1000.0, 100, false}; // notional: 100,000
    Fill sell_fill{Side::Sell, 1000.0, 100, false}; // notional: 100,000

    REQUIRE(model.calculate_fee(buy_fill) == Catch::Approx(150.0));
    REQUIRE(model.calculate_fee(sell_fill) == Catch::Approx(250.0));
}

TEST_CASE("Fees: IdxEquityFeeModel statutory rates and floor", "[fee]") {
    IdxEquityFeeModel idx_model(0.001515, 0.002515, 5000.0);

    // large order exceeding rp 5000 floor (notional: 10,000,000)
    Fill large_buy{Side::Buy, 1000.0, 10000, false};
    REQUIRE(idx_model.calculate_fee(large_buy) == Catch::Approx(15150.0));

    // small retail order where fee is below rp 5000 (notional: 50,000)
    // 50,000 * 0.001515 = rp 75.75 -> must hit rp 5000 minimum floor
    Fill small_buy{Side::Buy, 500.0, 100, false};
    REQUIRE(idx_model.calculate_fee(small_buy) == Catch::Approx(5000.0));

    // large sell: 10,000,000 * 0.002515 = rp 25,150
    Fill large_sell{Side::Sell, 1000.0, 10000, false};
    REQUIRE(idx_model.calculate_fee(large_sell) == Catch::Approx(25150.0));
}

TEST_CASE("Fees: CustomFeeModel lambda dispatch", "[fee]") {
    // maker rebate (-1 bps) vs taker fee (+5 bps)
    CustomFeeModel maker_taker_model([](const Fill& f) {
        double notional = f.notional();
        return f.is_maker ? -notional * 0.0001 : notional * 0.0005;
    });

    Fill maker_fill{Side::Buy, 200.0, 1000, true}; // is_maker = true, notional: 200,000
    Fill taker_fill{Side::Buy, 200.0, 1000, false}; // is_maker = false, notional: 200,000

    REQUIRE(maker_taker_model.calculate_fee(maker_fill) == Catch::Approx(-20.0));
    REQUIRE(maker_taker_model.calculate_fee(taker_fill) == Catch::Approx(100.0));
}