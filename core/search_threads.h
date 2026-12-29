// Threads that share out short loops: each() is called thousands of times a second.
#pragma once
#include <algorithm>
#include <atomic>
#include <functional>
#include <thread>
#include <vector>

class Threads {
  public:
    explicit Threads(int count) {  // the caller of each() is one of them
        for (int i = 1; i < count; i++) workers.emplace_back([this] { work(); });
    }
    ~Threads() {
        size = -1;
        announce();
    }

    // body(i) for every i below n, in any order; returns when all are done
    void each(int n, const std::function<void(int)>& body) {
        size = n, task = &body, next = 0, busy = int(workers.size());
        announce();
        share();
        while (busy) pause();
    }

  private:
    static void pause() { __builtin_ia32_pause(); }
    void announce() {
        round++;
        round.notify_all();
    }
    void share() {
        constexpr int CHUNK = 32;
        for (int i; (i = next.fetch_add(CHUNK)) < size;)
            for (int j = i; j < std::min(i + CHUNK, size); j++) (*task)(j);
    }
    void work() {
        for (unsigned seen = 0;; seen++) {
            // the next loop is usually microseconds away, and waking from sleep takes tens
            for (int i = 0; i < SPINS && round == seen; i++) pause();
            round.wait(seen);
            if (size < 0) return;
            share();
            busy--;
        }
    }
    static constexpr int SPINS = 2000;

    int size = 0;
    const std::function<void(int)>* task = nullptr;
    std::atomic<int> next = 0, busy = 0;
    std::atomic<unsigned> round = 0;
    std::vector<std::jthread> workers;  // last, so that they end before the rest does
};
