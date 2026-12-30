// precision: float64 bf16
// The checks pass on the toy game, and each of them catches a mistake made on purpose.
#include "../checks.cuh"
#include "toy/toy.cuh"

// The mistake being made, NONE at first: a switch and not a template, so that each check is built
// once. Kernels read it too
enum Mistake {
    NONE,
    // of the rules
    STUCK, ENDLESS, BOTH_WIN, HALF_POINT, MOVES_AGAIN, OWN_RANDOM, FORGETS,
    // of the symmetries
    TURNS_AT_0, COLLIDES, SIX_TURNS, WRONG_MOVE, SAME_INPUT, WRONG_LABELS, OTHER_ON_GPU,
    // of the heads
    NO_TANH, LARGE_POLICY, UNBOUNDED, JAGGED,
    // of the network's gradient; the first is none, by the copy the others are made from
    COPY, NO_MEAN, NO_VARIANCE, NO_RELU, TOO_LARGE, ONE_WEIGHT, UNWRITTEN,
    // of its modes
    OWN_STATISTICS, KEEPS_STATISTICS, SAMPLE_VARIANCE, WHOLE_ROOM, NEVER_THE_SAME, MOVES_AVERAGES, NEEDS_OUTPUTS,
    OTHER_PLAYER, STALE_PREPARE, WAITS, FIRST_CALL, FIRST_PLAY,
    // of the names in its files
    NO_NAME, SAME_CHANNELS, SAME_NAME,
    // of a precision
    OUTPUTS_OFF, GRADIENT_OFF,
};
__managed__ Mistake made = NONE;

namespace {
int missed = 0, tried = 0;
void caught(Mistake mistake, const char* what, const std::string& by, void (*check)(Report&)) {
    Report report{true};
    made = mistake;
    check(report);
    CHECK_CUDA(cudaDeviceSynchronize());
    made = NONE;
    tried++;
    for (const std::string& f : report.failures)
        if (f.find(by) != std::string::npos) {
            printf("caught  %-56s by %s\n", what, f.c_str());
            return;
        }
    missed++;
    printf("MISSED  %s: expected of \"%s\"\n", what, by.c_str());
}

// ---- the network ----
__global__ void k_multiply(real_t* v, int n, real_t by) {
    for (int i = 0; i < n; i++) v[i] *= by;
}
__global__ void k_move(real_t* v, const real_t* to, int n) {
    for (int i = 0; i < n; i++) v[i] += (to[i] - v[i]) / 10;
}

// nim::k_back with a mistake
__global__ void k_wrong_back(const Nim::Input* x, int count, const compute_t* h, const real_t* w, Statistics s,
                             nim::Outputs<const real_t> output_grads, real_t* g) {
    using namespace nim;
    const int c = threadIdx.x;
    const Normal norm(w, s, c);
    real_t in[INPUTS] = {}, out[OUT] = {}, sum = 0, product = 0;
    auto of_y = [&](int n) {
        real_t v = 0;
        if (made == NO_RELU || norm.y(h[n * HIDDEN + c]) > 0)
            for (int j = 0; j < OUT; j++) v += output_grads(n, j) * w[W2 + j * HIDDEN + c];
        return v;
    };
    for (int n = 0; n < count; n++) {
        const real_t gy = of_y(n), y = norm.y(h[n * HIDDEN + c]);
        sum += gy, product += gy * norm.z(h[n * HIDDEN + c]);
        if (y > 0)
            for (int j = 0; j < OUT; j++) out[j] += output_grads(n, j) * y;
    }
    for (int n = 0; n < count; n++) {
        real_t v = of_y(n);
        if (made != NO_MEAN) v -= sum / count;
        if (made != NO_VARIANCE) v -= norm.z(h[n * HIDDEN + c]) * product / count;
        v *= norm.scale * norm.rsq;
        in[x[n].piles[0]] += v, in[8 + x[n].piles[1]] += v;
    }
    g[SCALE + c] = product, g[OFFSET + c] = made == TOO_LARGE ? sum * real_t(1.0001) : sum;
    for (int i = 0; i < INPUTS; i++) g[W1 + c * INPUTS + i] = made == ONE_WEIGHT && c == 5 && i == x[0].piles[0] ? 0 : in[i];
    for (int j = 0; j < OUT; j++) g[W2 + j * HIDDEN + c] = out[j];
    if (c >= OUT || made == UNWRITTEN) return;
    real_t offset = 0;
    for (int n = 0; n < count; n++) offset += output_grads(n, c);
    g[B2 + c] = offset;
}

struct WrongNetwork : NimNetwork {
    static std::vector<Param> params() {
        std::vector<Param> all = NimNetwork::params();
        if (made == NO_NAME) all[1].statistics = -1;
        if (made == SAME_CHANNELS) all[1].statistics = 1;
        if (made == SAME_NAME) all[4].name = "norm.mean";
        return all;
    }
    WrongNetwork(int room, Mode mode)
        : NimNetwork(room, mode), room(room), player(mode == Mode::PLAY), h(device<compute_t>(room * nim::HIDDEN)) {}

    void prepare(const real_t* weights) {
        if (made == STALE_PREPARE && prepared++) return;
        NimNetwork::prepare(weights);
    }

    void forward(Mode mode, const real_t* weights, Statistics s, const Nim::Input* x, int count, real_t* const* outputs) {
        used = s;
        if (made == NEEDS_OUTPUTS && !outputs) return;
        if (made == WHOLE_ROOM) count = room;
        if (made == KEEPS_STATISTICS) mode = Mode::TRAIN;
        if (made == OWN_STATISTICS && mode == Mode::PLAY) mode = Mode::TRAIN, s = spare;
        if (made == MOVES_AVERAGES)
            CHECK_CUDA(cudaMemcpy(spare.mean, s.mean, STATISTICS * sizeof(real_t), cudaMemcpyDeviceToDevice));
        NimNetwork::forward(mode, weights, s, x, count, outputs);
        if (made == MOVES_AVERAGES && mode == Mode::TRAIN) LAUNCH(1, 1, k_move, s.mean, spare.mean, STATISTICS);
        if (made == SAMPLE_VARIANCE && mode == Mode::TRAIN) LAUNCH(1, 1, k_multiply, s.var, STATISTICS, real_t(count) / (count - 1));
        if (made == NEVER_THE_SAME && outputs) LAUNCH(1, 1, k_multiply, outputs[1], count, 1 + ++calls * (sizeof(real_t) == 8 ? 1e-15 : 1e-6));
        if (made == OUTPUTS_OFF) LAUNCH(1, 1, k_multiply, outputs[1], count, sizeof(real_t) == 8 ? 1 : 1.1);
        if (made == OTHER_PLAYER && player) LAUNCH(1, 1, k_multiply, outputs[1], count, 1.1);
        if (made == WAITS) CHECK_CUDA(cudaDeviceSynchronize());
        if (made == FIRST_CALL && !calls++) LAUNCH(1, 1, k_multiply, outputs[1], count, 1.1);
        if (made == FIRST_PLAY && mode == Mode::PLAY && !calls++) LAUNCH(1, 1, k_multiply, outputs[1], count, 1.1);
    }
    void backward(const real_t* weights, const Nim::Input* x, int count, const real_t* const* output_grads, real_t* grads) {
        if (made < COPY || made > UNWRITTEN) {
            NimNetwork::backward(weights, x, count, output_grads, grads);
            if (made == GRADIENT_OFF) LAUNCH(1, 1, k_multiply, grads + nim::SCALE, nim::HIDDEN, sizeof(real_t) == 8 ? 1 : 2);
            return;
        }
        LAUNCH(1, nim::HIDDEN, nim::k_hidden, x, count, weights + nim::W1, false, used, h);
        LAUNCH(1, nim::HIDDEN, k_wrong_back, x, count, h, weights, used, nim::Outputs(output_grads), grads);
    }

  private:
    int room, calls = 0, prepared = 0;
    bool player;
    compute_t* h;
    Statistics used{}, spare{device<real_t>(STATISTICS), device<real_t>(STATISTICS)};
};

// ---- the heads ----
struct WrongPolicy : Policy<Nim> {
    __device__ static real_t loss(const real_t* out, const Sample<Nim>& s, real_t* grad) {
        real_t loss = Policy<Nim>::loss(out, s, grad);
        if (made == LARGE_POLICY)
            for (int a = 0; a < OUTPUTS; a++) grad[a] *= 1.0001;
        if (made != JAGGED) return loss;
        loss = 0;  // each output's part goes up and down, with a corner every 2.5e-6
        for (int a = 0; a < OUTPUTS; a++) {
            const real_t v = out[a] * 4e5, part = v - 2 * floor(v / 2);
            loss += part < 1 ? part : 2 - part, grad[a] = part < 1 ? 4e5 : -4e5;
        }
        return loss;
    }
};
struct WrongValue : Value<Nim> {
    __device__ static real_t value(const real_t* out) { return made == UNBOUNDED ? *out : Value<Nim>::value(out); }
    __device__ static real_t loss(const real_t* out, const Sample<Nim>& s, real_t* grad) {
        const real_t loss = Value<Nim>::loss(out, s, grad);
        if (made == NO_TANH) *grad = value(out) - s.result;  // without tanh's slope
        return loss;
    }
};
using WrongHeads = Heads<WrongPolicy, WrongValue, Length>;

// ---- the rules and symmetries ----
struct WrongNim : Nim {
    static State start(Random& random) {
        static Random own{7};
        return Nim::start(made == OWN_RANDOM ? own : random);
    }
    static bool legal(const State& s, int a) {
        return Nim::legal(s, a) && !(made == STUCK && s.piles[0] + s.piles[1] == 1);
    }
    static void play(State& s, int a) {
        static int calls = 0;
        if (made == ENDLESS && s.moves % 2) s.player ^= 1, s.moves++;
        else Nim::play(s, a);
        if (made == MOVES_AGAIN) s.player ^= a % 3 == 2;
        if (made == FORGETS) s.moves += ++calls % 5 == 0;  // only the labels tell
    }
    static float result(const State& s, int player) {
        return made == BOTH_WIN ? 1 : Nim::result(s, player) / (made == HALF_POINT ? 2 : 1);
    }
    HD static Input turn(const Input& x, int s) {
#ifdef __CUDA_ARCH__
        if (made == OTHER_ON_GPU) return x;
#endif
        return made == SAME_INPUT ? x : Nim::turn(x, s);
    }
    HD static int turn_action(int a, int s) {
        if (made == TURNS_AT_0) return (a + 3) % 6;
        if (made == COLLIDES && s) return a / 3;
        if (made == SIX_TURNS && s) return (a + 1) % 6;
        if (made == WRONG_MOVE && s) return 5 - a;
        return Nim::turn_action(a, s);
    }
    HD static void turn_labels(const float* in, int s, float* out) { *out = made == WRONG_LABELS && s ? -*in : *in; }
};

[[maybe_unused]] void rules(Report& report) { check_rules<WrongNim>(report); }
[[maybe_unused]] void symmetries(Report& report) { check_symmetries<WrongNim>(report); }
[[maybe_unused]] void heads(Report& report) { check_heads<Nim>(report, WrongHeads{}); }
[[maybe_unused]] void gradients(Report& report) { check_gradients<Nim, WrongNetwork, WrongHeads>(report); }
[[maybe_unused]] void modes(Report& report) { check_modes<Nim, WrongNetwork, WrongHeads>(report); }
#ifdef __CUDACC__
[[maybe_unused]] void waits(Report& report) { check_waits<Nim, WrongNetwork, WrongHeads>(report); }
[[maybe_unused]] void recording(Report& report) { check_recording<Nim, WrongNetwork, WrongHeads>(report); }
#endif
[[maybe_unused]] void names(Report& report) { check_names<WrongNetwork>(report); }
[[maybe_unused]] void precision(Report& report) { check_precision<Nim, WrongNetwork, WrongHeads>(report, "toy"); }
}  // namespace

int main() {
    // the toy itself, as no mistake is made yet
    if (check_game<Nim, WrongNetwork, WrongHeads>("toy")) return 1;
#if defined(PRECISION_FLOAT64)
    caught(STUCK, "a position with no legal move", "stuck", rules);
    caught(ENDLESS, "moves that take nothing", "longer than MAX_MOVES", rules);
    caught(BOTH_WIN, "both players win", "results", rules);
    caught(HALF_POINT, "a win worth a half", "results", rules);
    caught(MOVES_AGAIN, "a player who moves twice", "pass the turn", rules);
    caught(OWN_RANDOM, "a start from a generator of its own", "replayed", rules);
    caught(FORGETS, "a move count that depends on earlier games", "replayed", rules);

    caught(TURNS_AT_0, "symmetry 0 turns the moves", "number 0", symmetries);
    caught(COLLIDES, "two moves turned onto one", "another's place", symmetries);
    caught(SIX_TURNS, "a turn of six in a game of two", "a third", symmetries);
    caught(WRONG_MOVE, "the wrong move turned", "go otherwise", symmetries);
    caught(SAME_INPUT, "moves turned, the input not", "go otherwise", symmetries);
    caught(WRONG_LABELS, "labels turned wrongly", "go otherwise", symmetries);
#ifdef __CUDACC__
    caught(OTHER_ON_GPU, "the GPU turns otherwise than the CPU", "the GPU's", symmetries);
#endif

    caught(NO_TANH, "a value's loss without tanh's slope", "of value", heads);
    caught(LARGE_POLICY, "a policy's gradient 0.01% too large", "of policy", heads);
    caught(UNBOUNDED, "a value beyond 1", "size of the value", heads);
    caught(JAGGED, "a loss with corners everywhere", "met a corner", heads);

    caught(NO_MEAN, "normalization's gradient without the mean's part", "of hidden.w", gradients);
    caught(NO_VARIANCE, "normalization's gradient without the variance's", "of hidden.w", gradients);
    caught(NO_RELU, "a ReLU ignored", "of norm.scale", gradients);
    caught(TOO_LARGE, "one tensor's gradient 0.01% too large", "of norm.offset", gradients);
    caught(ONE_WEIGHT, "one weight of 512 without a gradient", "of hidden.w", gradients);
    caught(UNWRITTEN, "a gradient never written", "of out.b", gradients);

    caught(NO_NAME, "a normalization's statistics without a name", "not in one tensor", names);
    caught(SAME_CHANNELS, "statistics one channel further on", "not in one tensor", names);
    caught(SAME_NAME, "a tensor named as another's means", "another's name", names);

    caught(OWN_STATISTICS, "PLAY normalizes by its own batch", "PLAY of fewer", modes);
    caught(KEEPS_STATISTICS, "PLAY writes the statistics", "PLAY changed", modes);
    caught(SAMPLE_VARIANCE, "the variance divided by count - 1", "PLAY by the batch's", modes);
    caught(WHOLE_ROOM, "all of the room computed, not the count", "written past", modes);
    caught(MOVES_AVERAGES, "the network moves the averages itself", "other running statistics", modes);
    caught(NEEDS_OUTPUTS, "no statistics without outputs", "statistics alone", modes);
    caught(OTHER_PLAYER, "a network made for PLAY that answers otherwise", "made for PLAY", modes);
    caught(STALE_PREPARE, "prepare() keeps the first weights", "weights change", modes);
#ifdef __CUDACC__
    caught(WAITS, "forward waits for the GPU", "waited", waits);
    caught(FIRST_CALL, "forward launches more in its first call", "a step differs", recording);
    caught(FIRST_PLAY, "forward launches more in its first call to play", "PLAY differs", recording);
#endif

    Report copy;
    made = COPY;
    gradients(copy);
    missed += copy.failures.size();
#else
    caught(OUTPUTS_OFF, "outputs a tenth too large in this precision", "outputs off float64's, worst of value", precision);
    caught(GRADIENT_OFF, "a gradient doubled in this precision", "gradients off float64's, worst of norm.scale", precision);
#endif
    caught(NEVER_THE_SAME, "outputs that drift from call to call", "the same call twice", modes);

    if (missed) printf("%d of %d mistakes MISSED\n", missed, tried);
    else printf("all checks passed, %d mistakes caught\n", tried);
    return missed != 0;
}
