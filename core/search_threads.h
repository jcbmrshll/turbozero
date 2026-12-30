// The program's threads: they share out short loops, as each() is called thousands of times a second, and do
// longer jobs in between.
#pragma once
#include <sched.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <deque>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// How many threads this program may have busy at once: the CPUs that taskset gives it, or fewer where its group
// of processes, or one around that, has a limit on their time, as containers do. Busy threads beyond that use
// the limit up early, and then all of them stand still for the rest of each 100 ms
inline int cpus() {
    cpu_set_t set;
    int count = sched_getaffinity(0, sizeof set, &set) ? 1 : CPU_COUNT(&set);
    std::ifstream groups("/proc/self/cgroup");
    for (std::string line; std::getline(groups, line);) {
        if (!line.starts_with("0::/")) continue;
        for (size_t end = line.size(); end != line.npos; end = line.rfind('/', end - 1)) {
            double time, period;
            if (std::ifstream("/sys/fs/cgroup" + line.substr(3, end - 3) + "/cpu.max") >> time >> period)
                count = std::min(count, std::max(1, int(time / period)));
        }
    }
    return count;
}

// CPU time of all the program's threads so far
inline double process_seconds() {
    timespec time;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time);
    return time.tv_sec + 1e-9 * time.tv_nsec;
}

class Threads {
  public:
    explicit Threads(int count) : count(count) {  // the caller of each() is one of them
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

    // Has `job` done by a thread that no loop needs, oldest first, the `urgent` ones before the others. Those may
    // take long, so two threads are left for loops and urgent jobs, the caller of each() among them. The jobs
    // not begun when this ends are dropped
    void later(bool urgent, std::function<void()> job) {
        {
            std::lock_guard lock(mutex);
            jobs[urgent].push_back(std::move(job));
        }
        round++;
        round.notify_one();
    }
    // Does an urgent job, or any if this thread is the only one; false if there is none
    bool help() { return work_off(count == 1); }
    // Does jobs until `done`, with all the threads: for a caller that has no loop to run before that. It asks
    // between two jobs, so it can be late by as long as one takes
    void help_until(const std::function<bool()>& done) {
        spared = 0;
        announce();
        while (!done())
            if (!work_off(true)) usleep(200);
        spared = 2;
    }

  private:
    bool work_off(bool others) {
        std::unique_lock lock(mutex);
        const bool urgent = !jobs[1].empty();
        if (!urgent && (!others || jobs[0].empty() || long_ones >= std::max(1, count - spared))) return false;
        const std::function<void()> job = std::move(jobs[urgent].front());
        jobs[urgent].pop_front(), long_ones += !urgent;
        lock.unlock();
        job();
        if (!urgent) lock.lock(), long_ones--;
        return true;
    }
    static void pause() { __builtin_ia32_pause(); }
    void announce() {
        round++;
        round.notify_all();
    }
    void share() {
        for (int last = left; last > 0;) {
            const int size = std::min<int>(chunk, last);
            if (!left.compare_exchange_weak(last, last - size)) continue;  // `last` is now what is left
            // these are ours, so the loop can't end, nor `task` change, before they are done
            for (int i = last - size; i < last; i++) (*task)(i);
            done += size, last = left;
        }
    }
    void work() {
        for (unsigned seen = 0;; seen = round) {
            share();
            if (ending) return;  // before the wait: `seen` may be the last round there is
            if (work_off(true)) continue;
            // the next loop is usually microseconds away, and waking from sleep takes tens
            for (int i = 0; i < SPINS && round == seen; i++) pause();
            round.wait(seen);
        }
    }
    static constexpr int SPINS = 2000;

    const int count;
    const std::function<void(int)>* task = nullptr;
    std::atomic<int> chunk = 0, left = 0, done = 0;
    std::atomic<unsigned> round = 0;
    std::atomic<bool> ending = false;
    std::atomic<int> spared = 2;  // threads that do no long jobs
    std::mutex mutex;  // of the next two
    std::deque<std::function<void()>> jobs[2];  // the urgent ones second
    int long_ones = 0;                          // under way, of the others
    std::vector<std::jthread> workers;  // last, so that they end before the rest does
};
