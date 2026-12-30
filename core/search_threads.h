// Threads that share out short loops: each() is called thousands of times a second.
#pragma once
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <thread>
#include <vector>

// The CPUs this program may use, as taskset gives them
inline int all_cpus() {
    cpu_set_t set;
    return sched_getaffinity(0, sizeof set, &set) ? 1 : CPU_COUNT(&set);
}
inline int cpus() {  // for short loops: beside a GPU 8 are enough
#ifdef __CUDACC__
    return std::min(all_cpus(), 8);
#else
    return all_cpus();
#endif
}

class Threads {
  public:
    explicit Threads(int count) {  // the caller of each() is one of them
        for (int i = 1; i < count; i++) workers.emplace_back([this] { work(); });
    }
    ~Threads() {
        ending = true;
        announce();
    }

    // body(i) for every i below n, in any order; returns when all are done. A thread takes `chunk`
    // at a time. Threads that are slow to wake are not waited for, so many of them do no harm
    void each(int n, const std::function<void(int)>& body, int chunk = 32) {
        task = &body, this->chunk = chunk, done = 0;
        left = n;
        if (n > chunk) announce();
        share();
        for (int i = 0; done < n; i++) i < SPINS ? pause() : std::this_thread::yield();
    }

  private:
    static void pause() { __builtin_ia32_pause(); }
    void announce() {
        round++;
        round.notify_all();
    }
    void share() {
        for (int last = left; last > 0;) {
            const int count = std::min<int>(chunk, last);
            if (!left.compare_exchange_weak(last, last - count)) continue;  // `last` is now what is left
            // these are ours, so the loop can't end, nor `task` change, before they are done
            for (int i = last - count; i < last; i++) (*task)(i);
            done += count, last = left;
        }
    }
    void work() {
        for (unsigned seen = 0;; seen = round) {
            share();
            if (ending) return;  // before the wait: `seen` may be the last round there is
            // the next loop is usually microseconds away, and waking from sleep takes tens
            for (int i = 0; i < SPINS && round == seen; i++) pause();
            round.wait(seen);
        }
    }
    static constexpr int SPINS = 2000;

    const std::function<void(int)>* task = nullptr;
    std::atomic<int> chunk = 0, left = 0, done = 0;
    std::atomic<unsigned> round = 0;
    std::atomic<bool> ending = false;
    std::vector<std::jthread> workers;  // last, so that they end before the rest does
};
