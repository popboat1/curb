#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <functional>
#include <span>
#include <thread>
#include <vector>

namespace curb {

// index bounds [start, end) for a single walk-forward train/test split
struct WfoFold {
    size_t fold_id{0};
    size_t train_start{0};
    size_t train_end{0};
    size_t test_start{0};
    size_t test_end{0};
};

// generates rolling or anchored (expanding) walk-forward folds over a dataset of size total_size
inline std::vector<WfoFold> generate_wfo_folds(size_t total_size,
                                               size_t train_window,
                                               size_t test_window,
                                               size_t step_size = 0,
                                               bool anchored = false) {
    std::vector<WfoFold> folds;
    if (train_window == 0 || test_window == 0 || total_size < train_window + test_window) {
        return folds;
    }

    size_t step = (step_size > 0) ? step_size : test_window;
    size_t fold_idx = 0;

    for (size_t train_end = train_window; train_end + test_window <= total_size; train_end += step) {
        size_t train_start = anchored ? 0 : (train_end - train_window);
        size_t test_start = train_end;
        size_t test_end = train_end + test_window;
        folds.push_back(WfoFold{fold_idx++, train_start, train_end, test_start, test_end});
    }

    return folds;
}

// evaluates an arbitrary task list in parallel across std::jthread workers with zero shared state
template <typename ParamT, typename EvalFn>
auto parallel_map(std::span<const ParamT> inputs, EvalFn&& eval_fn, size_t num_threads = 0)
    -> std::vector<decltype(eval_fn(inputs[0], size_t{0}))> {
    using ResultT = decltype(eval_fn(inputs[0], size_t{0}));
    std::vector<ResultT> results(inputs.size());
    if (inputs.empty()) return results;

    size_t hw_threads = std::thread::hardware_concurrency();
    if (hw_threads == 0) hw_threads = 4;
    size_t workers = (num_threads > 0) ? num_threads : hw_threads;
    workers = std::min(workers, inputs.size());

    std::atomic<size_t> next_idx{0};
    std::vector<std::jthread> pool;
    pool.reserve(workers);

    for (size_t w = 0; w < workers; ++w) {
        pool.emplace_back([&]() {
            while (true) {
                size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= inputs.size()) break;
                results[idx] = eval_fn(inputs[idx], idx);
            }
        });
    }

    return results;
}

} // namespace curb