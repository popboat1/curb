#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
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

// generates rolling or anchored walk-forward folds with optional purge and embargo gaps
inline std::vector<WfoFold> generate_wfo_folds(size_t total_size,
                                               size_t train_window,
                                               size_t test_window,
                                               size_t step_size = 0,
                                               bool anchored = false,
                                               size_t purge_gap = 0,
                                               size_t embargo_gap = 0) {
    std::vector<WfoFold> folds;
    if (train_window == 0 || test_window == 0) {
        return folds;
    }
    if (purge_gap > total_size || train_window > total_size - purge_gap ||
        test_window > total_size - purge_gap - train_window) {
        return folds;
    }

    size_t step = (step_size > 0) ? step_size : (test_window + embargo_gap);
    if (step == 0) step = 1;
    size_t fold_idx = 0;

    for (size_t train_end = train_window;
         train_end <= total_size - purge_gap && test_window <= total_size - (train_end + purge_gap);
         ) {
        size_t train_start = anchored ? 0 : (train_end - train_window);
        size_t test_start = train_end + purge_gap;
        size_t test_end = test_start + test_window;
        folds.push_back(WfoFold{fold_idx++, train_start, train_end, test_start, test_end});

        if (train_end > total_size - step) break;
        train_end += step;
    }

    return folds;
}

// evaluates inputs in parallel, joining all workers before returning or rethrowing worker exceptions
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
    std::atomic<bool> failed{false};
    std::mutex exc_mutex;
    std::exception_ptr first_exception;

    {
        // scope pool strictly inside block so all jthreads join before results is returned
        std::vector<std::jthread> pool;
        pool.reserve(workers);

        for (size_t w = 0; w < workers; ++w) {
            pool.emplace_back([&]() {
                try {
                    while (!failed.load(std::memory_order_acquire)) {
                        size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= inputs.size()) break;
                        results[idx] = eval_fn(inputs[idx], idx);
                    }
                } catch (...) {
                    failed.store(true, std::memory_order_release);
                    std::lock_guard<std::mutex> lock(exc_mutex);
                    if (!first_exception) {
                        first_exception = std::current_exception();
                    }
                }
            });
        }
    }

    if (first_exception) {
        std::rethrow_exception(first_exception);
    }

    return results;
}

} // namespace curb
