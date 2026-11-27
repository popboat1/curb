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
