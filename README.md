# curb

Most backtesters lie to you in subtle ways. They look at a bar, assume your limit order got filled the moment price touched it, ignore where you actually sat in the queue, and treat exchange tick rules and minimum fees as an afterthought. I built `curb` in C++20 and nanobind to stop lying to myself when testing strategies on real Indonesian equity data and CME Level-3 order books.

There are two ways to run it depending on what you are doing. When I want to prototype fast in Python, `BacktestEngine` lets you write strategies cleanly against full Level-2 and Level-3 `OrderBook` state, point-in-time alternative data, and delayed ML inference. When I want raw speed for parameter sweeps or walk-forward runs, `TensorEngine` takes over. It memory-maps 64-byte `CompactMarketEvent` records straight off disk via `BinaryMmapFeed`, updates a flat contiguous `FlatOrderBook` with two-level bitsets, tracks queue priority inside a fixed-slot `FastFifoQueueMatcher`, and injects realistic wire and matching jitter through `StochasticGateway` without touching the heap once on the hot path.

![CME BTC.c.0 L2 Orderbook Liquidity Heatmap and Trade Flow](plots/portfolio/curb_orderflow_book.png)

A lot of the code here exists specifically for Indonesian market quirks. `IdxFraksi` handles the five statutory price tiers on IDX, and `IdxEquityFeeModel` makes sure the Rp 5,000 minimum ticket floor gets charged once per order across partial fills instead of punishing every tiny fill separately. `DataSanitizer` strips out non-regular boards, crossed books, and stray prints per symbol, and automatically switches between IDX asymmetric auto-rejection rules by date unless you pass explicit daily bounds.

![Monte Carlo Equity Cloud and Realized Trajectory](plots/portfolio/curb_mc_fan.png)

Once a run finishes, `curb` gives you proper daily-resampled Sharpe, Sortino, and Calmar numbers instead of tick-inflated ratios, runs 10,000-path bootstrap Monte Carlo simulations to stress drawdown tails, and spreads walk-forward folds across worker threads sharing one read-only memory map with purge and embargo gaps baked in.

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

If you want to run everything under AddressSanitizer and UndefinedBehaviorSanitizer:

```bash
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCURB_SANITIZE=ON -DPython_EXECUTABLE="$(which python3)"
cmake --build build-san -j8
ctest --test-dir build-san --output-on-failure
LIBASAN="$(g++ -print-file-name=libasan.so)"
LIBSTDCXX="$(g++ -print-file-name=libstdc++.so.6)"
LD_PRELOAD="$LIBASAN:$LIBSTDCXX" ASAN_OPTIONS=detect_leaks=0 PYTHONPATH=build-san:python pytest -v
```

## Demo

Walk through the full Python and C++ feature set in [demo/notebook.ipynb](demo/notebook.ipynb).
