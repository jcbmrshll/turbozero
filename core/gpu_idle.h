// A GPU that has nothing to do is money lost. How much of the time that is, why, and when a run ends for it.
#pragma once
#include <cmath>
#include <map>
#include <string>

#include "clock.h"
#include "files.h"
#include "gpu.h"

// What the program had of its machine since the last call: seconds, those of all its threads on a CPU, and
// those that the GPU worked (NaN without one)
struct Usage {
    double seconds, cpu, gpu;
};
class Meter {
  public:
    Usage lap() {
        const Usage before = std::exchange(at, now());
        return {at.seconds - before.seconds, at.cpu - before.cpu, at.gpu - before.gpu};
    }

  private:
    static Usage now() { return {seconds_now(), seconds_of(CLOCK_PROCESS_CPUTIME_ID), GpuWork::seconds()}; }
    Usage at = now();
};

// The cores that keep a GPU busy in self-play: its CPU time for each second of the GPU's, and two for the
// threads that are kept free of long jobs (search_threads.h). Of an L40S's 8 cores, 5.6 to 6.2 were ever busy
inline double cores_needed(double cpu, double gpu) { return 2 + cpu / gpu; }

class IdleWatch {
  public:
    static constexpr double WARNING = 0.05;  // of the time
    static constexpr int EPOCHS = 3;         // in a row over the limit, and the run ends
    std::string warnings;                    // of the epoch, a line each
    std::string verdict;                     // why the run has to end, if it has to

    // No machine's epoch counts while `awaited`: others that shall play are on their way
    void begin(int epoch, bool awaited) { this->epoch = epoch, this->awaited = awaited, warnings.clear(); }

    // What a machine did in the epoch: `seconds`, `gpu_busy_seconds`, and of the rest `leaf_wait_seconds`,
    // `solve_wait_seconds` and `outside_seconds`, spent on other things than self-play; its `cpus`, and
    // `cores_needed`; and `has_players`, if others play for it, which it does too while it waits for games.
    // Returns the share of the time in which its GPU had nothing to do. The first epoch counts for nothing, as
    // a machine starts in it. A machine whose own limit `own` is higher doesn't end the run:
    // whoever started it sees to it
    double look(const std::string& machine, Metrics did, double limit, double own = 0) {
        const double idle = did["seconds"] - did["gpu_busy_seconds"], share = std::max(0., idle / did["seconds"]);
        const auto [known, is_new] = in_a_row.try_emplace(machine, 0);
        if (is_new) return share;
        int& epochs = known->second;
        epochs = share > limit && !awaited ? epochs + 1 : 0;
        if (share <= std::min(WARNING, limit)) return share;

        const double leaves = did["leaf_wait_seconds"], labels = did["solve_wait_seconds"], outside = did["outside_seconds"];
        const double searches = idle - leaves - labels - outside, most = std::max({leaves, labels, outside, searches});
        const int cores = std::max(int(ceil(did["cores_needed"])), int(did["cpus"]) + 1);
        const std::string too = did["has_players"] ? "it played too, as games came too slowly, and " : "";
        const std::string more = "Too few cores: give it " + std::to_string(cores) + " cores, it has " + std::to_string(int(did["cpus"]));
        char text[96];
        snprintf(text, sizeof text, "'s GPU had nothing to do for %.1f%% of epoch %d: ", 100 * share, epoch);
        const std::string line = machine + text +
            (most == outside  ? "it waited for files, metrics and saves. Give it longer epochs (positions) or fewer saves (save_every)"
             : did["has_players"] && did["cores_needed"] <= did["cpus"] ? "training waits for games. Start more players"
             : most == labels ? too + "it waited for the outcomes of games that had ended. " + more
             : most == leaves ? too + "it waited for leaves to be solved. " + more
                              : too + "the searches couldn't keep up. " + more);
        warnings += "WARNING: " + line + "\n";
        if (epochs >= EPOCHS && share > own && verdict.empty())
            verdict = "for " + std::to_string(epochs) + " epochs in a row over max_gpu_idle, " + shortest(float(limit)) + ". " + line;
        return share;
    }
    int starved(const std::string& machine) const {  // epochs in a row over the limit
        const auto found = in_a_row.find(machine);
        return found == in_a_row.end() ? 0 : found->second;
    }

  private:
    int epoch = 0;
    bool awaited = false;
    std::map<std::string, int> in_a_row;  // of each machine that was there before this epoch
};
