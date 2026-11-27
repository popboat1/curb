# curb

`curb` is a C++20 and nanobind backtesting engine built for Level-3 Market-By-Order replay, FIFO queue-position simulation, and Indonesian Stock Exchange microstructure. I wrote it because standard bar-level backtesters ignore where a passive limit order sits inside a resting queue, how wire latency displaces execution priority, and how exchange tick ladders, asymmetric price limits, and minimum ticket floors reshape real equity curves.

The engine exposes two execution paths that share the same fee, tick-rule, and analytics core. `BacktestEngine` drives flexible Python and C++ `IStrategy` callbacks against full Level-2 and Level-3 `OrderBook` state, point-in-time alternative data, and async ML inference windows. `TensorEngine` runs on a zero-allocation hot path, streaming 64-byte cache-line-aligned `CompactMarketEvent` records from memory-mapped binary files through a contiguous `FlatOrderBook` with two-level occupancy bitsets, a fixed-slot `FastFifoQueueMatcher`, and a dual-stage `StochasticGateway`.

![CME BTC.c.0 L2 Orderbook Liquidity Heatmap and Trade Flow](plots/portfolio/curb_orderflow_book.png)

Microstructure fidelity sits at the center of the simulator. `IdxFraksi` enforces Indonesia's five statutory price tiers and `IdxEquityFeeModel` applies the per-order Rp 5,000 minimum ticket floor once across partial fills rather than per fill. `DataSanitizer` filters non-regular boards, crossed quotes, and off-market prints per symbol, switching automatically across historical and current IDX asymmetric auto-rejection regimes unless explicit daily bounds are supplied.

![Monte Carlo Equity Cloud and Realized Trajectory](plots/portfolio/curb_mc_fan.png)

To validate edge stability after replay, `curb` pairs trade-level excursion tracking with daily-resampled Sharpe, Sortino, and Calmar metrics, a 10,000-path bootstrap Monte Carlo simulator, and a multi-threaded walk-forward dispatcher that shares a single read-only memory map across worker threads with configurable purge and embargo gaps.

## Verified Performance

Measured on a clean `Release` build with `g++ 15.2.0` on an AMD Ryzen 9 5900HX under Ubuntu WSL2.

| Benchmark | Throughput | Details | Hot-Path Allocations |
| --- | --- | --- | --- |
| `FlatOrderBook` 10M updates and BBO clears | 199.60 M events/sec | 5.01 ns per op, 1.51x faster than `std::map` across 50 ticks | 0 |
| `FastFifoQueueMatcher` 1M trade and cancel ops | 8.54 M ops/sec | 750,119 fills totaling 150,007,800 shares | 0 |
| `TensorEngine` 500k mmap replay | 43.09 M events/sec | 11.61 ms total, 5,000 fills, 1,876 round-trip trades | 0 |
| `BacktestEngine` Python `IStrategy` 1M events | 2.33 M events/sec | 429.9 ms total via `curb_py` | - |

## Build and Test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(which python3)"
cmake --build build -j8
ctest --test-dir build --output-on-failure
./build/benchmark_curb_tensor
PYTHONPATH=build:python pytest -v
```

To verify memory safety under AddressSanitizer and UndefinedBehaviorSanitizer:

```bash
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCURB_SANITIZE=ON -DPython_EXECUTABLE="$(which python3)"
cmake --build build-san -j8
ctest --test-dir build-san --output-on-failure
LIBASAN="$(g++ -print-file-name=libasan.so)"
LIBSTDCXX="$(g++ -print-file-name=libstdc++.so.6)"
LD_PRELOAD="$LIBASAN:$LIBSTDCXX" ASAN_OPTIONS=detect_leaks=0 PYTHONPATH=build-san:python pytest -v
```

## Demo

Interactive walkthrough notebook coming soon.
