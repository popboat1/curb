#include <catch2/catch_test_macros.hpp>
#include "curb/feed/mbo_action.hpp"
#include "curb/feed/data_sanitizer.hpp"
#include "curb/feed/composite_feed.hpp"
#include "curb/feed/pit_store.hpp"

using namespace curb;

// mock in-memory feed for testing
class MockFeed : public IMarketFeed {
    std::vector<MarketEvent> events_;
    size_t idx_{0};

public:
    explicit MockFeed(std::vector<MarketEvent> events) : events_(std::move(events)) {}

    bool next_event(MarketEvent& out) override {
        if (idx_ < events_.size()) { 
            out = events_[idx_++]; 
            return true; 
        }
        return false;
    }

    bool has_next() const override { 
        return idx_ < events_.size(); 
    }

    void reset() override { 
        idx_ = 0; 
    }
};

TEST_CASE("Feed: MboAction normalizer (Databento CME + Stockbit)", "[feed]") {
    MboActionMapping mapper;

    // 1. databento cme btc actions (verified from BTC.c.0 parquet files)
    REQUIRE(mapper.decode('A') == MboAction::Add);     // add order
    REQUIRE(mapper.decode('C') == MboAction::Cancel);  // cancel order
    REQUIRE(mapper.decode('M') == MboAction::Modify);  // modify order
    REQUIRE(mapper.decode('F') == MboAction::Execute); // fill resting order
    REQUIRE(mapper.decode('T') == MboAction::Trade);   // trade print
    REQUIRE(mapper.decode('R') == MboAction::Reset);   // book reset

    // 2. stockbit official status strings
    REQUIRE(mapper.decode("ORDER_STATUS_OPEN") == MboAction::Add);
    REQUIRE(mapper.decode("ORDER_STATUS_NEW") == MboAction::Add);
    REQUIRE(mapper.decode("ORDER_STATUS_AMENDED") == MboAction::Modify);
    REQUIRE(mapper.decode("ORDER_STATUS_WITHDRAWN") == MboAction::Cancel);
    REQUIRE(mapper.decode("ORDER_STATUS_MATCHED") == MboAction::Execute);

    // 3. common aliases
    REQUIRE(mapper.decode("NEW") == MboAction::Add);
    REQUIRE(mapper.decode("AMMEND") == MboAction::Modify);
    REQUIRE(mapper.decode("WITHDRAW") == MboAction::Cancel);
    REQUIRE(mapper.decode("MATCH") == MboAction::Execute);
}

TEST_CASE("Feed: DataSanitizer dirty tape defenses", "[feed]") {
    DataSanitizer sanitizer;

    // non-regular board "NG" should be dropped
    REQUIRE_FALSE(sanitizer.is_valid_board("NG"));
    REQUIRE(sanitizer.is_valid_board("RG"));

    // crossed book (bid 200 >= ask 198) should be dropped
    REQUIRE_FALSE(sanitizer.is_valid_quote(200.0, 198.0));
    REQUIRE(sanitizer.is_valid_quote(198.0, 200.0));

    // zero-volume trade should be dropped
    REQUIRE_FALSE(sanitizer.is_valid_trade(1000, 200.0, 0));

    // trade outside 35% ARA bound (prev_close=100, price=150) should be dropped
    REQUIRE_FALSE(sanitizer.is_valid_trade(2000, 150.0, 100, /* prev_close = */ 100.0));

    // exact statutory bounds via InstrumentLimits
    InstrumentLimits limits{135.0, 65.0, 100.0};
    REQUIRE(sanitizer.is_valid_trade(2001, 134.0, 100, 100.0, limits));
    REQUIRE_FALSE(sanitizer.is_valid_trade(2002, 136.0, 100, 100.0, limits));
    REQUIRE_FALSE(sanitizer.is_valid_trade(2003, 64.0, 100, 100.0, limits));

    // MarketEvent microstructural attributes
    MarketEvent ev;
    ev.market_board = "RG";
    ev.buyer_type = 'F';
    ev.seller_type = 'D';
    ev.ara_price = 135.0;
    ev.arb_price = 65.0;
    ev.queue_lot = 500;
    ev.queue_number = 3;
    REQUIRE(ev.is_regular_board());
    REQUIRE(ev.is_foreign_buyer());
    REQUIRE_FALSE(ev.is_foreign_seller());
    REQUIRE(ev.has_ara_arb());
    REQUIRE(ev.queue_lot == 500);
}

TEST_CASE("Feed: MultiStreamMerger chronological K-way merge", "[feed]") {
    // stream 1: order queue events
    MarketEvent e1{100, "BRIS", EventType::Quote, 100.0};
    MarketEvent e3{300, "BRIS", EventType::Quote, 102.0};
    auto stream1 = std::make_unique<MockFeed>(std::vector<MarketEvent>{e1, e3});

    // stream 2: running trades
    MarketEvent e2{200, "BRIS", EventType::Trade, 101.0};
    MarketEvent e4{400, "BRIS", EventType::Trade, 102.0};
    auto stream2 = std::make_unique<MockFeed>(std::vector<MarketEvent>{e2, e4});

    CompositeMarketFeed merger;
    merger.add_feed(std::move(stream1));
    merger.add_feed(std::move(stream2));
    REQUIRE(merger.has_next());

    MarketEvent ev;
    REQUIRE(merger.next_event(ev)); 
    REQUIRE(ev.timestamp_ns == 100);

    REQUIRE(merger.next_event(ev)); 
    REQUIRE(ev.timestamp_ns == 200);

    REQUIRE(merger.next_event(ev)); 
    REQUIRE(ev.timestamp_ns == 300);

    REQUIRE(merger.next_event(ev)); 
    REQUIRE(ev.timestamp_ns == 400);

    REQUIRE_FALSE(merger.next_event(ev));
}

TEST_CASE("Feed: PointInTimeStore lookahead defense", "[feed]") {
    PointInTimeStore pit;

    // data published at timestamp 5000 (referring to session 1000)
    pit.update("GIAA", "broker_flow", 5000, 1000, {0.25, 1.5});

    // query at timestamp 4000 (before publication): must return nullopt!
    auto early = pit.get_as_of("GIAA", "broker_flow", 4000);
    REQUIRE_FALSE(early.has_value());

    // query at timestamp 5000 (exact publication time): returns data
    auto on_time = pit.get_as_of("GIAA", "broker_flow", 5000);
    REQUIRE(on_time.has_value());
    REQUIRE(on_time->at(0) == 0.25);

    // preload a second day's record published at 10000
    pit.update("GIAA", "broker_flow", 10000, 6000, {0.80, 3.0});

    // query at 7000 must still return the first record (0.25), not nullopt and not 0.80
    auto mid_time = pit.get_as_of("GIAA", "broker_flow", 7000);
    REQUIRE(mid_time.has_value());
    REQUIRE(mid_time->at(0) == 0.25);

    // query at 12000 returns the newer record (0.80)
    auto late_time = pit.get_as_of("GIAA", "broker_flow", 12000);
    REQUIRE(late_time.has_value());
    REQUIRE(late_time->at(0) == 0.80);
}

TEST_CASE("Feed: DataSanitizer multi-symbol isolation and IDX ARB regimes", "[feed]") {
    // 1. Multi-symbol isolation: BBCA @ 9000 must not drop DEWA @ 350 or backward-offset symbol
    DataSanitizer multi;
    REQUIRE(multi.is_valid_trade(1000, 9000.0, 100, 9000.0, {}, nullptr, "BBCA"));
    REQUIRE(multi.is_valid_trade(500, 350.0, 100, 350.0, {}, nullptr, "DEWA"));
    REQUIRE(multi.dropped_count() == 0);

    // 2. IDX Kep-00158/BEI/10-2026 Asymmetric7_Oct2026 across all 5 price tiers
    SanitizeConfig cfg7;
    cfg7.arb_regime = IdxArbRegime::Asymmetric7_Oct2026;
    cfg7.max_tick_jump_pct = 0.0;
    cfg7.enforce_monotonic_time = false;
    DataSanitizer s7(cfg7);

    // Tier 1: [1, 10] -> +1 / -1
    REQUIRE(s7.is_valid_trade(100, 11.0, 100, 10.0, {}, nullptr, "T10"));
    REQUIRE_FALSE(s7.is_valid_trade(101, 12.0, 100, 10.0, {}, nullptr, "T10"));
    REQUIRE(s7.is_valid_trade(102, 9.0, 100, 10.0, {}, nullptr, "T10"));
    REQUIRE_FALSE(s7.is_valid_trade(103, 8.0, 100, 10.0, {}, nullptr, "T10"));

    // Tier 2: [11, 14] -> +35% / -1
    REQUIRE(s7.is_valid_trade(100, 18.0, 100, 14.0, {}, nullptr, "T14"));
    REQUIRE_FALSE(s7.is_valid_trade(101, 19.0, 100, 14.0, {}, nullptr, "T14"));
    REQUIRE(s7.is_valid_trade(102, 13.0, 100, 14.0, {}, nullptr, "T14"));
    REQUIRE_FALSE(s7.is_valid_trade(103, 12.0, 100, 14.0, {}, nullptr, "T14"));

    // Tier 3a: prev_close = 15 -> +35% / -7% (ARB 13.95)
    REQUIRE(s7.is_valid_trade(100, 14.0, 100, 15.0, {}, nullptr, "T15"));
    REQUIRE_FALSE(s7.is_valid_trade(101, 13.0, 100, 15.0, {}, nullptr, "T15"));

    // Tier 3b: prev_close = 200 -> +35% (270) / -7% (186)
    REQUIRE(s7.is_valid_trade(100, 270.0, 100, 200.0, {}, nullptr, "T200"));
    REQUIRE_FALSE(s7.is_valid_trade(101, 271.0, 100, 200.0, {}, nullptr, "T200"));
    REQUIRE(s7.is_valid_trade(102, 186.0, 100, 200.0, {}, nullptr, "T200"));
    REQUIRE_FALSE(s7.is_valid_trade(103, 185.0, 100, 200.0, {}, nullptr, "T200"));

    // Tier 4: prev_close = 5000 -> +25% (6250) / -7% (4650)
    REQUIRE(s7.is_valid_trade(100, 6250.0, 100, 5000.0, {}, nullptr, "T5K"));
    REQUIRE_FALSE(s7.is_valid_trade(101, 6260.0, 100, 5000.0, {}, nullptr, "T5K"));
    REQUIRE(s7.is_valid_trade(102, 4650.0, 100, 5000.0, {}, nullptr, "T5K"));
    REQUIRE_FALSE(s7.is_valid_trade(103, 4640.0, 100, 5000.0, {}, nullptr, "T5K"));

    // Tier 5: prev_close = 9000 -> +20% (10800) / -7% (8370)
    REQUIRE(s7.is_valid_trade(100, 10800.0, 100, 9000.0, {}, nullptr, "T9K"));
    REQUIRE_FALSE(s7.is_valid_trade(101, 10825.0, 100, 9000.0, {}, nullptr, "T9K"));
    REQUIRE(s7.is_valid_trade(102, 8375.0, 100, 9000.0, {}, nullptr, "T9K"));
    REQUIRE_FALSE(s7.is_valid_trade(103, 8350.0, 100, 9000.0, {}, nullptr, "T9K"));

    // 3. AutoByDate switching around 2026-10-20 00:00 WIB .. 2026-12-31 23:59:59 WIB
    SanitizeConfig cfg_auto;
    cfg_auto.arb_regime = IdxArbRegime::AutoByDate;
    cfg_auto.max_tick_jump_pct = 0.0;
    cfg_auto.enforce_monotonic_time = false;
    DataSanitizer sauto(cfg_auto);

    constexpr int64_t ts_before = 1'792'429'199'000'000'000LL; // 2026-10-19 23:59:59 WIB (15% ARB -> 850 valid)
    constexpr int64_t ts_start  = 1'792'429'200'000'000'000LL; // 2026-10-20 00:00:00 WIB (7% ARB -> 850 dropped)
    constexpr int64_t ts_end_in = 1'798'736'399'000'000'000LL; // 2026-12-31 23:59:59 WIB (7% ARB -> 850 dropped)
    constexpr int64_t ts_after  = 1'798'736'400'000'000'000LL; // 2027-01-01 00:00:00 WIB (15% ARB -> 850 valid)

    REQUIRE(sauto.is_valid_trade(ts_before, 850.0, 100, 1000.0, {}, nullptr, "AUTO"));
    REQUIRE_FALSE(sauto.is_valid_trade(ts_start, 850.0, 100, 1000.0, {}, nullptr, "AUTO"));
    REQUIRE(sauto.is_valid_trade(ts_start, 930.0, 100, 1000.0, {}, nullptr, "AUTO"));
    REQUIRE_FALSE(sauto.is_valid_trade(ts_end_in, 850.0, 100, 1000.0, {}, nullptr, "AUTO"));
    REQUIRE(sauto.is_valid_trade(ts_after, 850.0, 100, 1000.0, {}, nullptr, "AUTO"));

    // Explicit InstrumentLimits overrides AutoByDate fallback
    InstrumentLimits custom_limits{1250.0, 850.0, 1000.0};
    REQUIRE(sauto.is_valid_trade(ts_start, 850.0, 100, 1000.0, custom_limits, nullptr, "AUTO"));
}