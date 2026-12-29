// The distributed learner (core/distributed/CONTRACT.md) for one network, without Python: reads
// the shards donnager's actors write, trains on them, and publishes quantized weights for them.
//
//     build/learner --run-id dev --weights-root DIR --shards-root DIR --search search.json
//
// As core/distributed/learner.py's loop: a thread polls for new shards and decodes them; the main
// thread takes them into the replay buffer (on the GPU), trains an epoch once new positions pay
// for it, moves the weight average, publishes it, and saves the whole state every few epochs,
// after which the shards that state covers are deleted. Started again, it resumes from the newest
// state. Files are written whole, then renamed into place.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <variant>

#include "export.h"
#include "host.h"
#include "io.h"
#include "train.h"

namespace fs = std::filesystem;
using std::string;

namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
double unix_time() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
const double launched = now();

volatile std::sig_atomic_t signalled = 0;

struct Settings {
    string run_id, weights_root, shards_root, search = "{}";
    int epochs = 200, batch = 4096, steps = 256, buffer = 1125 * 1024, calibration = 4096, seed = 0;
    int average_norm_batches = 32, search_every = 10, save_state_every = 10, states_kept = 2, weights_kept = 4;
    double lr = 1e-3, weight_decay = 0.5, passes = 8, average_epochs = 4, poll_seconds = 3;
    double idle_timeout = 1800, bad_shard_after = 120;
    string dtype = "bfloat16";
};

Settings parse(int argc, char** argv) {
    Settings s;
    const std::map<string, std::variant<string*, int*, double*>> flags = {
        {"--run-id", &s.run_id}, {"--weights-root", &s.weights_root}, {"--shards-root", &s.shards_root},
        {"--search", &s.search}, {"--epochs", &s.epochs}, {"--train-batch", &s.batch}, {"--train-steps", &s.steps},
        {"--buffer-positions", &s.buffer}, {"--calibration-positions", &s.calibration}, {"--seed", &s.seed},
        {"--average-norm-batches", &s.average_norm_batches}, {"--save-state-every", &s.save_state_every},
        {"--lr", &s.lr}, {"--weight-decay", &s.weight_decay}, {"--passes-per-position", &s.passes},
        {"--average-epochs", &s.average_epochs}, {"--ingest-poll-seconds", &s.poll_seconds},
        {"--idle-timeout-s", &s.idle_timeout}, {"--train-dtype", &s.dtype},
    };
    for (int i = 1; i < argc; i += 2) {
        const auto flag = flags.find(argv[i]);
        if (flag == flags.end() || i + 1 == argc) {
            fprintf(stderr, "usage: learner --run-id ID --weights-root DIR --shards-root DIR");
            for (const auto& [name, _] : flags) fprintf(stderr, " [%s X]", name.c_str());
            fprintf(stderr, "\n--search is a file: control.json's \"search\" object, as actors read it\n");
            exit(2);
        }
        std::visit(
            [&](auto* to) {
                using T = std::remove_pointer_t<decltype(to)>;
                if constexpr (std::is_same_v<T, string>) *to = argv[i + 1];
                else *to = static_cast<T>(std::stod(argv[i + 1]));
            },
            flag->second);
    }
    if (s.run_id.empty() || s.weights_root.empty() || s.shards_root.empty())
        throw std::runtime_error("--run-id, --weights-root and --shards-root are needed");
    if (s.batch < 4 || s.batch % 4 || s.batch > s.buffer) throw std::runtime_error("--train-batch is a multiple of 4, at most the buffer");
    if (s.steps < 1 || s.steps > Trainer::SLOTS) throw std::runtime_error("--train-steps is 1 to 4096");
    if (s.calibration < 256) throw std::runtime_error("--calibration-positions is 256 or more");
    if (s.dtype != "bfloat16" && s.dtype != "float32") throw std::runtime_error("--train-dtype is bfloat16 or float32");
    if (s.search != "{}") {
        const auto text = read_file(s.search);
        s.search.assign(text.begin(), text.end());
    }
    return s;
}

// Reads new shards on its own thread, for the main one to take
class Ingestor {
  public:
    Ingestor(const fs::path& root, const Settings& s) : root_(root), settings_(s) {}
    ~Ingestor() { join(); }
    void start() {
        thread_ = std::thread([this] {
            while (!stopping) {
                try {
                    poll();
                } catch (const std::exception& e) {  // tried again next time
                    printf("a poll for shards failed: %s\n", e.what());
                }
                for (double until = now() + settings_.poll_seconds; now() < until && !stopping;)
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        });
    }
    void join() {
        stopping = true;
        if (thread_.joinable()) thread_.join();
    }
    std::vector<Shard> take() {
        std::lock_guard lock(mutex_);
        return std::exchange(staged_, {});
    }
    std::vector<string> take_bad() {
        std::lock_guard lock(mutex_);
        return std::exchange(bad_, {});
    }
    std::set<string> seen;  // before start: shards already taken
    std::atomic<bool> stopping = false, stop_file = false;
    std::atomic<double> last_arrival = now();

  private:
    void poll() {
        if (fs::exists(root_ / "stop")) stop_file = true;
        std::vector<string> found;
        if (fs::is_directory(root_ / "shards"))
            for (const auto& worker : fs::directory_iterator(root_ / "shards"))
                if (worker.is_directory())
                    for (const auto& file : fs::directory_iterator(worker)) {
                        const string name = file.path().filename();
                        if (name.ends_with(".tzs.zst") && name[0] != '.')
                            found.push_back("shards/" + worker.path().filename().string() + "/" + name);
                    }
        std::vector<Shard> read;
        for (const string& path : found) {
            if (seen.contains(path)) continue;
            const double first = failing_.try_emplace(path, now()).first->second;
            try {
                read.push_back(decode_shard(path, read_file(root_ / path)));
            } catch (const std::exception& e) {  // perhaps not all there yet
                if (now() - first < settings_.bad_shard_after) continue;
                printf("dropping shard %s: %s\n", path.c_str(), e.what());
                std::lock_guard lock(mutex_);
                bad_.push_back(path);
            }
            seen.insert(path);
            failing_.erase(path);
        }
        if (read.empty()) return;
        std::sort(read.begin(), read.end(), [](const Shard& a, const Shard& b) { return a.created_at < b.created_at; });
        last_arrival = now();
        std::lock_guard lock(mutex_);
        for (Shard& s : read) staged_.push_back(std::move(s));
    }

    const fs::path root_;
    const Settings& settings_;
    std::thread thread_;
    std::mutex mutex_;
    std::vector<Shard> staged_;
    std::vector<string> bad_;
    std::map<string, double> failing_;
};

class Learner {
  public:
    explicit Learner(const Settings& s)
        : s_(s), weights_(fs::path(s.weights_root) / s.run_id), shards_(fs::path(s.shards_root) / s.run_id),
          checkpoints_(weights_ / "checkpoints"), ingestor_(shards_, s_),
          trainer_(s.batch, s.dtype == "float32" ? Type::f32 : Type::bf16), exporter_(s.calibration),
          buffer_(Positions::allocate(s.buffer)), random_{uint64_t(s.seed)},
          ratio_{s.passes, double(s.batch), s.steps * s.batch / s.passes} {
        fs::create_directories(checkpoints_);
        fs::create_directories(shards_);
        trainer_.lr = s.lr, trainer_.weight_decay = s.weight_decay;
        rows_ = device<int>(size_t(s.steps) * s.batch), symmetries_ = device<uint8_t>(size_t(s.steps) * s.batch);
        weights_on_gpu_ = device<float>(P::size), mean_ = device<float>(N::size), var_ = device<float>(N::size);
        sampler_.marks.resize(s.buffer);
    }

    void run() {
        start();
        settle_average();
        publish();
        printf("published the first weights %.2f s after launch\n", now() - launched);
        ingestor_.start();
        FILE* log = fopen((checkpoints_ / "metrics.jsonl").c_str(), "a");
        while (epoch_ < s_.epochs && !stopped()) {
            const double started = now();
            taken_ = 0;
            if (!fill()) break;
            const double filled = now();
            const Losses l = train();
            const double trained = now();
            move_average(average_, params_, average_share(averaged_++, s_.average_epochs));
            settle_average();
            const double averaged = now();
            epoch_++;
            publish();
            save_average();
            const double published = now();
            if (epoch_ % s_.save_state_every == 0) save_state();
            char line[512];
            snprintf(line, sizeof line,
                     "{\"epoch\": %d, \"loss\": %.5f, \"policy_loss\": %.5f, \"value_loss\": %.5f, \"grad_norm\": %.5f, "
                     "\"positions_taken\": %ld, \"buffer_positions\": %d, \"passes_per_position_run\": %.3f, "
                     "\"active_version\": %d, \"learner_wait_seconds\": %.4f, \"train_seconds\": %.4f, "
                     "\"average_seconds\": %.4f, \"publish_seconds\": %.4f, \"epoch_seconds\": %.4f, \"time\": %.3f}\n",
                     epoch_ - 1, l.loss, l.policy, l.value, l.grad_norm, long(taken_), buffered_,
                     ratio_.steps * ratio_.batch / ratio_.taken, version_, filled - started, trained - filled,
                     averaged - trained, published - averaged, now() - started, unix_time());
            fputs(line, stdout), fputs(line, log);
            fflush(stdout), fflush(log);
        }
        fclose(log);
        ingestor_.join();
        if (saving_.valid()) saving_.get();
        if (!covered_.empty() || !fs::exists(state_path(epoch_))) save_state();
        if (saving_.valid()) saving_.get();
        write_control(true);
        printf("stopped after %d epochs\n", epoch_);
    }

  private:
    bool stopped() const { return signalled || ingestor_.stop_file; }
    string state_path(int epoch) const { return checkpoints_ / ("state-" + std::to_string(epoch) + ".npz"); }

    // the numbers in the names of a directory's files between two strings, ascending
    static std::vector<int> numbered(const fs::path& directory, const string& before, const string& after) {
        std::vector<int> found;
        if (fs::is_directory(directory))
            for (const auto& f : fs::directory_iterator(directory)) {
                const string name = f.path().filename();
                if (name.size() <= before.size() + after.size() || !name.starts_with(before) || !name.ends_with(after)) continue;
                const string number = name.substr(before.size(), name.size() - before.size() - after.size());
                if (number.find_first_not_of("0123456789") == string::npos) found.push_back(std::stoi(number));
            }
        std::sort(found.begin(), found.end());
        return found;
    }

    void start() {
        const std::vector<int> states = numbered(checkpoints_, "state-", ".npz");
        if (states.empty()) {
            params_ = average_ = initial_params(random_);
            to_device(trainer_.params, params_.data(), P::size);
        } else {
            load_state(state_path(states.back()));
        }
        // go on from the newest weights published, whatever the state says
        for (int v : numbered(weights_ / "weights", "v", "-native.npz")) version_ = std::max(version_, v);
    }

    // the buffer

    // takes in every shard read, waiting until there are positions enough for an epoch
    bool fill() {
        for (;;) {
            for (const Shard& shard : ingestor_.take()) splice(shard);
            if (ratio_.needed(s_.steps) <= 1e-9 && buffered_ >= s_.batch) return true;
            if (stopped()) return false;
            if (now() - ingestor_.last_arrival > s_.idle_timeout) {
                printf("no shards for %g s\n", s_.idle_timeout);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    void splice(const Shard& shard) {
        const int n = shard.samples.size(), skipped = std::max(0, n - s_.buffer);
        for (int from = skipped; from < n;) {
            const int count = std::min(n - from, s_.buffer - next_);
            write(&shard.samples[from], count);
            next_ = (next_ + count) % s_.buffer;
            from += count;
        }
        buffered_ = std::min<int64_t>(int64_t(buffered_) + n, s_.buffer);
        ratio_.ingested(n);
        taken_ += n;
        covered_.push_back(shard.path);
    }

    // samples to the buffer's rows from next_ on
    void write(const SelfplaySample* samples, int n) {
        const HostPositions p = unpack(samples, n);
        to_device(buffer_.me + next_, p.me.data(), n), to_device(buffer_.opp + next_, p.opp.data(), n);
        to_device(buffer_.legal + next_, p.legal.data(), n), to_device(buffer_.pass + next_, p.pass.data(), n);
        to_device(buffer_.policy + size_t(next_) * ACTIONS, p.policy.data(), p.policy.size());
        to_device(buffer_.value + next_, p.value.data(), n);
    }

    // draws `batches` batches of different rows, each row with a symmetry, to the GPU
    void draw(int batches) {
        std::vector<int> rows(size_t(batches) * s_.batch);
        std::vector<uint8_t> symmetries(rows.size());
        for (int i = 0; i < batches; i++) sampler_.sample(random_, buffered_, s_.batch, &rows[size_t(i) * s_.batch]);
        for (uint8_t& s : symmetries) s = random_.next() >> 61;
        to_device(rows_, rows.data(), rows.size());
        to_device(symmetries_, symmetries.data(), rows.size());
    }
    void gather(int batch) {
        const size_t at = size_t(batch) * s_.batch;
        trainer_.gather(buffer_, rows_ + at, symmetries_ + at);
    }

    // training

    Losses train() {
        draw(s_.steps);
        for (int i = 0; i < s_.steps; i++) {
            gather(i), trainer_.step(i);
            if (!stepped_) {
                stepped_ = true;
                trainer_.read_losses(1);
                printf("the first step was done %.2f s after launch\n", now() - launched);
            }
        }
        Losses mean{};
        for (const Losses& l : trainer_.read_losses(s_.steps)) {
            mean.loss += l.loss / s_.steps, mean.policy += l.policy / s_.steps;
            mean.value += l.value / s_.steps, mean.grad_norm += l.grad_norm / s_.steps;
        }
        if (!std::isfinite(mean.loss)) throw std::runtime_error("the loss isn't finite");
        ratio_.trained(s_.steps);
        params_ = to_host(trainer_.params, P::size);
        return mean;
    }

    // the average's own normalization statistics, over fresh batches (Trainer.average_params)
    void settle_average() {
        if (buffered_ < s_.batch) {
            average_mean_.assign(N::size, 0), average_var_.assign(N::size, 1);
            return;
        }
        to_device(weights_on_gpu_, average_.data(), P::size);
        for (int done = 0; done < s_.average_norm_batches;) {
            const int batches = std::min(s_.steps, s_.average_norm_batches - done);
            draw(batches);
            if (!done) trainer_.norm_start(weights_on_gpu_);
            for (int i = 0; i < batches; i++) gather(i), trainer_.norm_add();
            done += batches;
        }
        trainer_.norm_finish(mean_, var_);
        average_mean_ = to_host(mean_, N::size), average_var_ = to_host(var_, N::size);
    }

    // publishing

    void write_control(bool stop) {
        char path[64];
        snprintf(path, sizeof path, "weights/v%06d-native.npz", version_);
        char fields[512];
        snprintf(fields, sizeof fields,
                 "{\"schema\": 1, \"run_id\": \"%s\", \"version\": %d, \"weights_path\": \"%s\", \"paused\": false, "
                 "\"stop\": %s, \"updated_at\": %.3f, \"search\": ",
                 s_.run_id.c_str(), version_, path, stop ? "true" : "false", unix_time());
        const string text = fields + s_.search + "}";
        write_atomic(weights_ / "control.json", text.data(), text.size());
    }

    void publish() {
        if (buffered_ == 0) {
            std::vector<uint64_t> me, opp;
            random_boards(random_, s_.calibration, me, opp);
            exporter_.set_boards(me, opp);
        } else {
            std::vector<int> rows(s_.calibration);
            for (int& r : rows) r = random_.below(buffered_);
            exporter_.pick_boards(buffer_, rows);
        }
        const std::vector<uint8_t> file =
            exporter_.run(average_, average_mean_, average_var_, exports_++ % s_.search_every == 0);
        char name[32];
        snprintf(name, sizeof name, "v%06d-native.npz", ++version_);
        write_atomic(weights_ / "weights" / name, file.data(), file.size());
        write_control(false);
        const std::vector<int> versions = numbered(weights_ / "weights", "v", "-native.npz");
        for (int i = 0; i + s_.weights_kept < int(versions.size()); i++) {
            snprintf(name, sizeof name, "v%06d-native.npz", versions[i]);
            fs::remove(weights_ / "weights" / name);
        }
    }

    // the average in float, to go on from or export again
    void save_average() {
        NpzWriter z;
        z.add("params", {P::size}, average_.data());
        z.add("mean", {N::size}, average_mean_.data());
        z.add("var", {N::size}, average_var_.data());
        const std::vector<uint8_t> file = z.finish();
        write_atomic(checkpoints_ / "average" / (std::to_string(epoch_ - 1) + ".npz"), file.data(), file.size());
    }

    // saving and resuming

    // Copies the state off the GPU; the rest goes on in the background
    void save_state() {
        if (saving_.valid()) saving_.get();
        auto z = std::make_shared<NpzWriter>();
        const int64_t counts[] = {epoch_, averaged_, version_, exports_, trainer_.bn_steps, trainer_.adam_steps,
                                  next_, buffered_, ratio_.taken, ratio_.steps, int64_t(random_.state)};
        z->add("counts", "<i8", {std::size(counts)}, counts);
        z->add("credit", "<f8", {}, &ratio_.credit);
        const std::vector<int> choices = exporter_.choices;
        z->add("choices", "<i4", {int64_t(choices.size())}, choices.data());
        z->add("params", {P::size}, params_.data());
        z->add("average", {P::size}, average_.data());
        for (const auto& [name, from, size] : trainer_arrays()) z->add(name, {size}, to_host(from, size).data());
        string covered;
        for (const string& path : covered_) covered += path + "\n";
        z->add("covered", "|u1", {int64_t(covered.size())}, covered.data());
        const int64_t n = buffered_;
        z->add("buffer.me", "<u8", {n}, to_host(buffer_.me, n).data());
        z->add("buffer.opp", "<u8", {n}, to_host(buffer_.opp, n).data());
        z->add("buffer.legal", "<u8", {n}, to_host(buffer_.legal, n).data());
        z->add("buffer.pass", "|u1", {n}, to_host(buffer_.pass, n).data());
        z->add("buffer.policy", {n, ACTIONS}, to_host(buffer_.policy, n * ACTIONS).data());
        z->add("buffer.value", {n}, to_host(buffer_.value, n).data());
        std::vector<string> done = std::exchange(covered_, {});
        for (const string& bad : ingestor_.take_bad()) done.push_back(bad);
        saving_ = std::async(std::launch::async, [this, z, done, path = state_path(epoch_)] {
            const std::vector<uint8_t> file = z->finish();
            write_atomic(path, file.data(), file.size());
            const std::vector<int> states = numbered(checkpoints_, "state-", ".npz");
            for (int i = 0; i + s_.states_kept < int(states.size()); i++) fs::remove(state_path(states[i]));
            for (const string& shard : done) fs::remove(shards_ / shard);
        });
    }

    std::vector<std::tuple<string, float*, int64_t>> trainer_arrays() {
        return {{"mu", trainer_.mu, P::size}, {"nu", trainer_.nu, P::size},
                {"running_mean", trainer_.running_mean, N::size}, {"running_var", trainer_.running_var, N::size}};
    }

    void load_state(const string& path) {
        const auto a = read_npz(path);
        auto host = [&](const string& name) {
            const Array& x = a.at(name);
            return std::vector<float>(x.f32(), x.f32() + x.size());
        };
        params_ = host("params"), average_ = host("average");
        if (params_.size() != P::size) throw std::runtime_error(path + " is of another network");
        to_device(trainer_.params, params_.data(), P::size);
        for (const auto& [name, to, size] : trainer_arrays()) to_device(to, host(name).data(), size);
        const int64_t* c = a.at("counts").as<int64_t>();
        epoch_ = c[0], averaged_ = c[1], version_ = c[2], exports_ = c[3];
        trainer_.bn_steps = c[4], trainer_.adam_steps = c[5];
        next_ = c[6], buffered_ = c[7], ratio_.taken = c[8], ratio_.steps = c[9], random_.state = c[10];
        ratio_.credit = *a.at("credit").as<double>();
        const Array& choices = a.at("choices");
        exporter_.choices.assign(choices.as<int>(), choices.as<int>() + choices.size());
        const int n = buffered_;
        if (n > s_.buffer || (n < s_.buffer && next_ != n))
            throw std::runtime_error(path + "'s replay buffer was of another size");
        to_device(buffer_.me, a.at("buffer.me").as<uint64_t>(), n);
        to_device(buffer_.opp, a.at("buffer.opp").as<uint64_t>(), n);
        to_device(buffer_.legal, a.at("buffer.legal").as<uint64_t>(), n);
        to_device(buffer_.pass, a.at("buffer.pass").as<uint8_t>(), n);
        to_device(buffer_.policy, a.at("buffer.policy").f32(), size_t(n) * ACTIONS);
        to_device(buffer_.value, a.at("buffer.value").f32(), n);
        // the shards it covers, in case it stopped before it had deleted them
        const Array& covered = a.at("covered");
        const string list(covered.as<char>(), covered.as<char>() + covered.size());
        for (size_t at = 0, end; (end = list.find('\n', at)) != string::npos; at = end + 1)
            fs::remove(shards_ / list.substr(at, end - at));
        printf("resuming from %s: %d epochs, weights v%d, %ld positions taken\n", path.c_str(), epoch_, version_,
               long(ratio_.taken));
    }

    const Settings s_;
    const fs::path weights_, shards_, checkpoints_;
    Ingestor ingestor_;
    Trainer trainer_;
    Exporter exporter_;
    Positions buffer_;
    int next_ = 0, buffered_ = 0;  // the row the next position goes to, and how many there are
    Random random_;
    Sampler sampler_;
    Ratio ratio_;
    int* rows_;
    uint8_t* symmetries_;
    float *weights_on_gpu_, *mean_, *var_;
    std::vector<float> params_, average_, average_mean_, average_var_;
    int epoch_ = 0, averaged_ = 0, version_ = 0, exports_ = 0;
    int64_t taken_ = 0;
    bool stepped_ = false;
    std::vector<string> covered_;  // shards in the buffer that no saved state covers yet
    std::future<void> saving_;
};
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    for (int s : {SIGTERM, SIGINT}) std::signal(s, [](int) { signalled = 1; });
    try {
        const Settings settings = parse(argc, argv);
        Trainer::set_symmetries();
        Learner(settings).run();
    } catch (const std::exception& e) {
        fprintf(stderr, "learner: %s\n", e.what());
        return 1;
    }
}
