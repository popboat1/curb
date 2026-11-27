#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "curb/core/types.hpp"
#include "curb/fee/fee_model.hpp"
#include "curb/core/position.hpp"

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

TEST_CASE("Portfolio: Cash reservation, PnL, and Fractional Kelly", "[core][portfolio]") {
    curb::Portfolio portfolio(100'000'000.0); // Rp 100M initial cash
    portfolio.register_instrument(curb::InstrumentSpec::idx_equity("BBCA", 9000.0, 10800.0, 7200.0));
    curb::IdxEquityFeeModel fee_model;

    // 1. Reserve cash for a working buy order: 10 lots (1,000 shares) @ 9,000 = Rp 9,000,000
    curb::OrderRequest buy_req{1, "BBCA", curb::Side::Buy, curb::OrderType::Limit,
                               curb::TimeInForce::Day, 9000.0, 1000};
    REQUIRE(portfolio.reserve_for_order(buy_req));
    REQUIRE(portfolio.available_cash() == Catch::Approx(91'000'000.0));

    // Oversized second buy order exceeding available cash is rejected
    curb::OrderRequest huge_buy{2, "BBCA", curb::Side::Buy, curb::OrderType::Limit,
                                curb::TimeInForce::Day, 9000.0, 15000};
    REQUIRE_FALSE(portfolio.reserve_for_order(huge_buy));

    // 2. Fill the buy order
    curb::Fill buy_fill{curb::Side::Buy, 9000.0, 1000, true, 1, "BBCA", 1000};
    portfolio.on_fill(buy_fill, &fee_model);
    REQUIRE(portfolio.locked_cash() == Catch::Approx(0.0));

    auto pos = portfolio.get_position("BBCA");
    REQUIRE(pos.quantity == 1000);
    REQUIRE(pos.avg_entry_price == Catch::Approx(9000.0));

    // 3. Mark to market at 9,500 -> unrealized PnL = (9500 - 9000) * 1000 = Rp 500,000
    portfolio.mark_to_market("BBCA", 9500.0);
    REQUIRE(portfolio.total_unrealized_pnl() == Catch::Approx(500'000.0));

    // 4. Fractional Kelly sizing check (p=0.60, b=2.0 -> full kelly=0.40, 0.25x kelly=0.10)
    // 10% of ~100.48M equity is ~10.04M -> at Rp 9,500/share = ~1,057 shares -> 1,000 shares (10 lots)
    curb::Quantity kelly_qty = portfolio.fractional_kelly_qty("BBCA", 9500.0, 0.60, 2.0, 0.25, 0.20);
    REQUIRE(kelly_qty == 1000);
}

TEST_CASE("Fees: IdxEquityFeeModel applies Rp 5000 minimum ticket floor once per order across partial fills", "[fee]") {
    curb::Portfolio portfolio(10'000'000.0);
    portfolio.register_instrument(curb::InstrumentSpec::idx_equity("DEWA", 200.0, 270.0, 130.0));
    curb::IdxEquityFeeModel fee_model;

    // 3 partial fills on order_id = 55 totaling 1,000 shares @ 200 (notional 200,000; raw fee 303 < 5,000)
    curb::Fill f1{curb::Side::Buy, 200.0, 100, true, 55, "DEWA", 1000};
    curb::Fill f2{curb::Side::Buy, 200.0, 400, true, 55, "DEWA", 2000};
    curb::Fill f3{curb::Side::Buy, 200.0, 500, true, 55, "DEWA", 3000};

    double fee1 = portfolio.on_fill(f1, &fee_model);
    double fee2 = portfolio.on_fill(f2, &fee_model);
    double fee3 = portfolio.on_fill(f3, &fee_model);

    REQUIRE(fee1 == Catch::Approx(5000.0));
    REQUIRE(fee2 == Catch::Approx(0.0));
    REQUIRE(fee3 == Catch::Approx(0.0));
    REQUIRE(portfolio.total_fees() == Catch::Approx(5000.0));
}