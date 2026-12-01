#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <filesystem>
#include <fstream>
#include <vector>

#include "curb/analytics/wfo.hpp"
#include "curb/core/compact_event.hpp"
#include "curb/core/symbol_registry.hpp"
#include "curb/feed/binary_mmap_feed.hpp"
#include "curb/tensor_engine.hpp"

using namespace curb;

TEST_CASE("TensorEngine: end-to-end BinaryMmapFeed replay produces fills and round-trip trades", "[tensor]") {
    namespace fs = std::filesystem;
    fs::path tmp_dir = fs::temp_directory_path() / "curb_tensor_engine_test";
    fs::create_directories(tmp_dir);
    fs::path dat_path = tmp_dir / "synthetic.dat";

    constexpr size_t N = 1200;
    {
        std::ofstream out(dat_path, std::ios::binary);
        CompactFileHeader hdr{};
        hdr.event_count = N;
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

        for (size_t i = 0; i < N; ++i) {
            CompactMarketEvent ev{};
            ev.timestamp_ns = 1'700'000'000'000'000'000LL + static_cast<int64_t>(i * 1'000'000'000LL);
            ev.order_id = 100 + i;
            size_t phase = (i / 150) % 4;
            int32_t px = 1000;
            if (phase == 1) px = 1060;
            else if (phase == 2) px = 1120;
            else if (phase == 3) px = 960;

            ev.symbol_id = 0;
            ev.board = static_cast<uint8_t>(CompactBoard::Regular);
            if (i % 3 == 0) {
                ev.action = static_cast<uint8_t>(CompactAction::Modify);
                ev.side = static_cast<uint8_t>(CompactSide::Buy);
                ev.price_ticks = px;
                ev.quantity = 4000;
            } else if (i % 3 == 1) {
                ev.action = static_cast<uint8_t>(CompactAction::Modify);
                ev.side = static_cast<uint8_t>(CompactSide::Sell);
                ev.price_ticks = px + 5;
                ev.quantity = 500;
            } else {
                ev.action = static_cast<uint8_t>(CompactAction::Trade);
                ev.side = static_cast<uint8_t>(CompactSide::Buy);
                ev.price_ticks = px;
                ev.quantity = 1500;
            }
            out.write(reinterpret_cast<const char*>(&ev), sizeof(ev));
        }
    }

    SymbolRegistry reg;
    reg.intern("DEWA");

    BinaryMmapFeed feed(dat_path.string());
    REQUIRE(feed.has_header());
    REQUIRE(feed.total_events() == N);

    TensorEngineConfig cfg{};
    cfg.initial_cash = 100'000'000.0;
    cfg.tick_value = 1.0;

    ParameterizedStrategyConfig scfg{};
    scfg.shark_score_entry_long = 0.50;
    scfg.take_profit_1 = 0.05;
    scfg.take_profit_2 = 0.10;
    scfg.stop_loss = 0.03;
    scfg.fixed_order_quantity = 1000;

    TensorEngine engine(cfg);
    auto res = engine.run(feed, scfg, &reg);

    REQUIRE(res.events_processed == N);
    REQUIRE(res.total_fills > 0);
    REQUIRE(!res.trades.empty());
    REQUIRE(res.trades[0].symbol == "DEWA");
    REQUIRE(res.metrics.total_trades == static_cast<int>(res.trades.size()));
    REQUIRE(!res.equity_curve.empty());

    // slice determinism: identical slice produces identical metrics
    auto slice_a = engine.run_slice(feed, 0, N / 2, scfg, &reg);
    auto slice_b = engine.run_slice(feed, 0, N / 2, scfg, &reg);
    REQUIRE(slice_a.total_fills == slice_b.total_fills);
    REQUIRE(slice_a.metrics.total_net_profit == Catch::Approx(slice_b.metrics.total_net_profit));

    fs::remove_all(tmp_dir);
}

TEST_CASE("TensorEngine: delayed rejection clears active_entry_order and active_exit_order", "[tensor]") {
    namespace fs = std::filesystem;
    fs::path tmp_dir = fs::temp_directory_path() / "curb_tensor_reject_unwedge_test";
    fs::create_directories(tmp_dir);
    fs::path dat_path = tmp_dir / "delayed_reject.dat";

    std::vector<CompactMarketEvent> evs;
    uint64_t next_oid = 1;
    auto push_book_and_trade = [&](int64_t ts_ns, int32_t bid_t, uint32_t bid_q,
                                   int32_t ask_t, uint32_t ask_q, int32_t tr_t, uint32_t tr_q) {
        CompactMarketEvent r{};
        r.timestamp_ns = ts_ns;
        r.order_id = next_oid++;
        r.symbol_id = 0;
        r.board = static_cast<uint8_t>(CompactBoard::Regular);
        r.action = static_cast<uint8_t>(CompactAction::Reset);
        r.side = static_cast<uint8_t>(CompactSide::Buy);
        r.price_ticks = bid_t;
        r.quantity = 0;
        evs.push_back(r);

        CompactMarketEvent b = r;
        b.timestamp_ns = ts_ns + 1;
        b.order_id = next_oid++;
        b.action = static_cast<uint8_t>(CompactAction::Modify);
        b.side = static_cast<uint8_t>(CompactSide::Buy);
        b.price_ticks = bid_t;
        b.quantity = bid_q;
        evs.push_back(b);

        CompactMarketEvent a = b;
        a.timestamp_ns = ts_ns + 2;
        a.order_id = next_oid++;
        a.side = static_cast<uint8_t>(CompactSide::Sell);
        a.price_ticks = ask_t;
        a.quantity = ask_q;
        evs.push_back(a);

        CompactMarketEvent t = b;
        t.timestamp_ns = ts_ns + 3;
        t.order_id = next_oid++;
        t.action = static_cast<uint8_t>(CompactAction::Trade);
        t.side = static_cast<uint8_t>(CompactSide::Buy);
        t.price_ticks = tr_t;
        t.quantity = tr_q;
        evs.push_back(t);
    };

    constexpr int64_t kBase = 1'700'000'000'000'000'000LL;
    constexpr int64_t kStep = 500'000'000LL; // 500ms >> ~18ms StochasticGateway latency
    // chunk 1: bullish book triggers in-flight entry order at 1000 under stochastic latency
    push_book_and_trade(kBase, 1000, 5000, 1005, 400, 1000, 2000);
    const size_t idx_after_entry_submit = evs.size();

    // chunk 2: 500ms later, a single book-only event flushes the gateway while limits are tightened (no new trade signal)
    {
        CompactMarketEvent flush_ev{};
        flush_ev.timestamp_ns = kBase + kStep;
        flush_ev.order_id = next_oid++;
        flush_ev.symbol_id = 0;
        flush_ev.board = static_cast<uint8_t>(CompactBoard::Regular);
        flush_ev.action = static_cast<uint8_t>(CompactAction::Reset);
        flush_ev.side = static_cast<uint8_t>(CompactSide::Buy);
        flush_ev.price_ticks = 900;
        flush_ev.quantity = 0;
        evs.push_back(flush_ev);
    }
    const size_t idx_after_entry_reject = evs.size();

    // chunk 3: limits restored; subsequent bullish entry submits, arrives, and fills at 1000
    push_book_and_trade(kBase + 2 * kStep, 1000, 5000, 1005, 400, 1000, 2000);
    push_book_and_trade(kBase + 3 * kStep, 1000, 5000, 1005, 400, 1000, 8000);
    // price jumps to 1120 (+12% >= TP2 10%) -> submits in-flight exit order at 1120
    push_book_and_trade(kBase + 4 * kStep, 1120, 5000, 1125, 500, 1120, 5000);
    const size_t idx_after_exit_submit = evs.size();

    // chunk 4: 500ms later, book-only event flushes the gateway while limits are tightened -> exit rejected
    {
        CompactMarketEvent flush_ev{};
        flush_ev.timestamp_ns = kBase + 5 * kStep;
        flush_ev.order_id = next_oid++;
        flush_ev.symbol_id = 0;
        flush_ev.board = static_cast<uint8_t>(CompactBoard::Regular);
        flush_ev.action = static_cast<uint8_t>(CompactAction::Reset);
        flush_ev.side = static_cast<uint8_t>(CompactSide::Buy);
        flush_ev.price_ticks = 1010;
        flush_ev.quantity = 0;
        evs.push_back(flush_ev);
    }
    const size_t idx_after_exit_reject = evs.size();

    // chunk 5: limits restored; subsequent exit at 1120 submits, arrives, and fills
    push_book_and_trade(kBase + 6 * kStep, 1120, 5000, 1125, 500, 1120, 5000);
    push_book_and_trade(kBase + 7 * kStep, 1120, 5000, 1125, 500, 1120, 8000);

    {
        std::ofstream out(dat_path, std::ios::binary);
        CompactFileHeader hdr{};
        hdr.event_count = evs.size();
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(evs.data()),
                  static_cast<std::streamsize>(evs.size() * sizeof(CompactMarketEvent)));
    }

    BinaryMmapFeed feed(dat_path.string());
    TensorEngineConfig cfg{};
    cfg.initial_cash = 50'000'000.0;
    cfg.tick_value = 1.0;
    cfg.gateway_mode = GatewayMode::RealisticStochastic;
    cfg.gateway_distance_km = 100;
    cfg.gateway_seed = 42;
    cfg.default_spec = InstrumentSpec::idx_equity("DEWA", 1000.0, 1250.0, 800.0);

    ParameterizedStrategyConfig scfg{};
    scfg.shark_score_entry_long = 0.45;
    scfg.take_profit_1 = 0.05;
    scfg.take_profit_2 = 0.10;
    scfg.stop_loss = 0.05;
    scfg.fixed_order_quantity = 1000;
    scfg.use_ev_router = false;

    TensorEngine engine(cfg);
    engine.prepare(feed, 0, evs.size());

    // 1. entry submits and sits in flight
    engine.replay_prepared(feed, 0, idx_after_entry_submit, scfg);
    // 2. tighten limits before arrival -> delayed entry reject must unwedge symbol 0
    engine.set_default_limits(InstrumentLimits{950.0, 850.0, 900.0});
    engine.replay_prepared(feed, idx_after_entry_submit, idx_after_entry_reject, scfg);
    // 3. restore limits -> new entry succeeds and exit order submits in flight
    engine.set_default_limits(InstrumentLimits{1250.0, 800.0, 1000.0});
    engine.replay_prepared(feed, idx_after_entry_reject, idx_after_exit_submit, scfg);
    // 4. tighten limits before exit arrival -> delayed exit reject must unwedge active_exit_order
    engine.set_default_limits(InstrumentLimits{1050.0, 950.0, 1000.0});
    engine.replay_prepared(feed, idx_after_exit_submit, idx_after_exit_reject, scfg);
    // 5. restore limits -> subsequent exit completes round trip
    engine.set_default_limits(InstrumentLimits{1250.0, 800.0, 1000.0});
    engine.replay_prepared(feed, idx_after_exit_reject, evs.size(), scfg);

    auto res = engine.finalize_result();
    REQUIRE(res.total_fills == 2);
    REQUIRE(res.trades.size() == 1);
    REQUIRE(res.trades[0].entry_price == Catch::Approx(1000.0));
    REQUIRE(res.trades[0].exit_price == Catch::Approx(1120.0));

    fs::remove_all(tmp_dir);
}

TEST_CASE("TensorEngine: options, futures, and fractional crypto fee, notional, and turnover scaling", "[tensor]") {
    namespace fs = std::filesystem;
    fs::path tmp_dir = fs::temp_directory_path() / "curb_tensor_notional_scaling_test";
    fs::create_directories(tmp_dir);

    auto write_round_trip_tape = [&](const fs::path& p, int32_t entry_px, int32_t exit_px, uint32_t book_qty) {
        std::vector<CompactMarketEvent> evs;
        uint64_t oid = 1;
        auto push_step = [&](int64_t ts, int32_t bid_px, uint32_t bid_q, int32_t ask_px, uint32_t ask_q,
                             int32_t tr_px, uint32_t tr_q) {
            CompactMarketEvent r{};
            r.timestamp_ns = ts;
            r.order_id = oid++;
            r.symbol_id = 0;
            r.board = static_cast<uint8_t>(CompactBoard::Regular);
            r.action = static_cast<uint8_t>(CompactAction::Reset);
            r.side = static_cast<uint8_t>(CompactSide::Buy);
            r.price_ticks = bid_px;
            r.quantity = 0;
            evs.push_back(r);

            CompactMarketEvent b = r;
            b.timestamp_ns = ts + 1;
            b.order_id = oid++;
            b.action = static_cast<uint8_t>(CompactAction::Modify);
            b.side = static_cast<uint8_t>(CompactSide::Buy);
            b.price_ticks = bid_px;
            b.quantity = bid_q;
            evs.push_back(b);

            CompactMarketEvent a = b;
            a.timestamp_ns = ts + 2;
            a.order_id = oid++;
            a.side = static_cast<uint8_t>(CompactSide::Sell);
            a.price_ticks = ask_px;
            a.quantity = ask_q;
            evs.push_back(a);

            CompactMarketEvent t = b;
            t.timestamp_ns = ts + 3;
            t.order_id = oid++;
            t.action = static_cast<uint8_t>(CompactAction::Trade);
            t.side = static_cast<uint8_t>(CompactSide::Buy);
            t.price_ticks = tr_px;
            t.quantity = tr_q;
            evs.push_back(t);
        };
        constexpr int64_t t0 = 1'700'000'000'000'000'000LL;
        // step 1: bullish imbalance submits passive bid at entry_px (queue ahead = book_qty)
        push_step(t0, entry_px, book_qty, entry_px + 1, std::max<uint32_t>(1, book_qty / 10), entry_px, book_qty);
        // step 2: large trade at entry_px clears queue ahead and fills entry order
        push_step(t0 + 1'000'000'000LL, entry_px, book_qty, entry_px + 1, std::max<uint32_t>(1, book_qty / 10), entry_px, book_qty * 4);
        // step 3: jump to exit_px triggers TP2 exit order (crosses resting bid at exit_px immediately)
        push_step(t0 + 2'000'000'000LL, exit_px, book_qty * 4, exit_px + 1, std::max<uint32_t>(1, book_qty / 10), exit_px, book_qty);

        std::ofstream out(p, std::ios::binary);
        CompactFileHeader hdr{};
        hdr.event_count = evs.size();
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(evs.data()),
                  static_cast<std::streamsize>(evs.size() * sizeof(CompactMarketEvent)));
    };

    SECTION("Options 100x multiplier: 1 contract @ 25 -> 30 at 5 bps") {
        fs::path p = tmp_dir / "opt.dat";
        write_round_trip_tape(p, 25, 30, 10);
        BinaryMmapFeed feed(p.string());

        TensorEngineConfig cfg{};
        cfg.initial_cash = 50'000.0;
        cfg.tick_value = 1.0;
        cfg.use_idx_tick_rule = false;
        cfg.buy_fee_rate = 0.0005;
        cfg.sell_fee_rate = 0.0005;
        cfg.min_ticket_fee = 0.0;
        cfg.default_spec = InstrumentSpec{0, "SPX_CALL", 100.0, 1, 0, {}};

        ParameterizedStrategyConfig scfg{};
        scfg.shark_score_entry_long = 0.25;
        scfg.take_profit_1 = 0.50; // disable partial scale-out for 1 contract
        scfg.take_profit_2 = 0.15;
        scfg.fixed_order_quantity = 1;
        scfg.use_ev_router = false;

        TensorEngine eng(cfg);
        auto res = eng.run(feed, scfg);
        REQUIRE(res.total_fills == 2);
        REQUIRE(res.trades.size() == 1);
        REQUIRE(res.trades[0].multiplier == Catch::Approx(100.0));
        REQUIRE(res.trades[0].pnl == Catch::Approx(497.25));
        REQUIRE(res.metrics.total_net_profit == Catch::Approx(497.25));
        REQUIRE(res.metrics.turnover == Catch::Approx(2500.0 / 50'000.0));
    }

    SECTION("Futures 5x multiplier: 2 contracts @ 1000 -> 1020 at 5 bps") {
        fs::path p = tmp_dir / "fut.dat";
        write_round_trip_tape(p, 1000, 1020, 20);
        BinaryMmapFeed feed(p.string());

        TensorEngineConfig cfg{};
        cfg.initial_cash = 100'000.0;
        cfg.tick_value = 1.0;
        cfg.use_idx_tick_rule = false;
        cfg.buy_fee_rate = 0.0005;
        cfg.sell_fee_rate = 0.0005;
        cfg.min_ticket_fee = 0.0;
        cfg.default_spec = InstrumentSpec{0, "BTC_FUT", 5.0, 1, 0, {}};

        ParameterizedStrategyConfig scfg{};
        scfg.shark_score_entry_long = 0.25;
        scfg.take_profit_1 = 0.50;
        scfg.take_profit_2 = 0.015;
        scfg.fixed_order_quantity = 2;
        scfg.use_ev_router = false;

        TensorEngine eng(cfg);
        auto res = eng.run(feed, scfg);
        REQUIRE(res.total_fills == 2);
        REQUIRE(res.trades.size() == 1);
        REQUIRE(res.trades[0].multiplier == Catch::Approx(5.0));
        REQUIRE(res.trades[0].pnl == Catch::Approx(200.0 - 10.10));
        REQUIRE(res.metrics.turnover == Catch::Approx(10'000.0 / 100'000.0));
    }

    SECTION("Fractional crypto qty_precision=8: 0.01 BTC @ 60k -> 62k on 10k account") {
        fs::path p = tmp_dir / "btc.dat";
        write_round_trip_tape(p, 60'000, 62'000, 2'000'000);
        BinaryMmapFeed feed(p.string());

        TensorEngineConfig cfg{};
        cfg.initial_cash = 10'000.0;
        cfg.tick_value = 1.0;
        cfg.use_idx_tick_rule = false;
        cfg.buy_fee_rate = 0.0005;
        cfg.sell_fee_rate = 0.0005;
        cfg.min_ticket_fee = 0.0;
        cfg.default_spec = InstrumentSpec{0, "BTCUSD", 1.0, 1, 8, {}};

        ParameterizedStrategyConfig scfg{};
        scfg.shark_score_entry_long = 0.45;
        scfg.take_profit_1 = 0.50;
        scfg.take_profit_2 = 0.02;
        scfg.fixed_order_quantity = 1'000'000; // 0.01 BTC
        scfg.use_ev_router = false;

        TensorEngine eng(cfg);
        auto res = eng.run(feed, scfg);
        REQUIRE(res.total_fills == 2);
        REQUIRE(res.trades.size() == 1);
        REQUIRE(res.trades[0].pnl == Catch::Approx(20.0 - 0.61));
        REQUIRE(res.metrics.turnover == Catch::Approx(600.0 / 10'000.0));
    }

    fs::remove_all(tmp_dir);
}
