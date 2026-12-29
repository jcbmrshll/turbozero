// precision: float64 float32 bf16
// The checks pass on the toy game, and each of them catches a mistake made on purpose.
#include "../checks.cuh"
#include "toy/toy.cuh"

namespace {
int missed = 0, made = 0;
template <class F>
void caught(const char* mistake, const std::string& by, F check) {
    Report report{true};
    check(report);
    made++;
    for (const std::string& f : report.failures)
        if (f.find(by) != std::string::npos) {
            printf("caught  %-56s by %s\n", mistake, f.c_str());
            return;
        }
    missed++;
    printf("MISSED  %s: expected of \"%s\"\n", mistake, by.c_str());
}

// ---- the network ----
enum Mistake {
    NONE,
    // of the gradient
    NO_MEAN, NO_VARIANCE, NO_RELU, TOO_LARGE, ONE_WEIGHT, UNWRITTEN,
    // of the modes
    OWN_STATISTICS, KEEPS_STATISTICS, SAMPLE_VARIANCE, WHOLE_ROOM, NEVER_THE_SAME, MOVES_AVERAGES, NEEDS_OUTPUTS, WAITS,
    // of a precision
    OUTPUTS_OFF, GRADIENT_OFF,
};

__global__ void k_multiply(real_t* v, int n, real_t by) {
    for (int i = 0; i < n; i++) v[i] *= by;
}
__global__ void k_move(real_t* v, const real_t* to, int n) {
    for (int i = 0; i < n; i++) v[i] += (to[i] - v[i]) / 10;
}

// nim::k_back with a mistake
template <Mistake M>
__global__ void k_wrong_back(const Nim::Input* x, int count, const compute_t* h, const real_t* w, Statistics s,
                             nim::Outputs<const real_t> output_grads, real_t* g) {
    using namespace nim;
    const int c = threadIdx.x;
    const Normal norm(w, s, c);
    real_t in[INPUTS] = {}, out[OUT] = {}, sum = 0, product = 0;
    auto of_y = [&](int n) {
        real_t v = 0;
        if (M == NO_RELU || norm.y(h[n * HIDDEN + c]) > 0)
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
        if (M != NO_MEAN) v -= sum / count;
        if (M != NO_VARIANCE) v -= norm.z(h[n * HIDDEN + c]) * product / count;
        v *= norm.scale * norm.rsq;
        in[x[n].piles[0]] += v, in[8 + x[n].piles[1]] += v;
    }
    g[SCALE + c] = product, g[OFFSET + c] = M == TOO_LARGE ? sum * real_t(1.0001) : sum;
    for (int i = 0; i < INPUTS; i++) g[W1 + c * INPUTS + i] = M == ONE_WEIGHT && c == 5 && i == 3 ? 0 : in[i];
    for (int j = 0; j < OUT; j++) g[W2 + j * HIDDEN + c] = out[j];
    if (c >= OUT || M == UNWRITTEN) return;
    real_t offset = 0;
    for (int n = 0; n < count; n++) offset += output_grads(n, c);
    g[B2 + c] = offset;
}

template <Mistake M>
struct Wrong : NimNetwork {
    explicit Wrong(int room) : NimNetwork(room), room(room), h(device<compute_t>(room * nim::HIDDEN)) {}

    void forward(Mode mode, const real_t* weights, Statistics s, const Nim::Input* x, int count, real_t* const* outputs) {
        used = s;
        if (M == NEEDS_OUTPUTS && !outputs) return;
        if (M == WHOLE_ROOM) count = room;
        if (M == KEEPS_STATISTICS) mode = Mode::TRAIN;
        if (M == OWN_STATISTICS && mode == Mode::PLAY) mode = Mode::TRAIN, s = spare;
        if (M == MOVES_AVERAGES) CHECK_CUDA(cudaMemcpy(spare.mean, s.mean, STATISTICS * sizeof(real_t), cudaMemcpyDeviceToDevice));
        NimNetwork::forward(mode, weights, s, x, count, outputs);
        if (M == MOVES_AVERAGES && mode == Mode::TRAIN) LAUNCH(1, 1, k_move, s.mean, spare.mean, STATISTICS);
        if (M == SAMPLE_VARIANCE && mode == Mode::TRAIN) LAUNCH(1, 1, k_multiply, s.var, STATISTICS, real_t(count) / (count - 1));
        if (M == NEVER_THE_SAME && outputs) LAUNCH(1, 1, k_multiply, outputs[1], count, 1 + ++calls * (sizeof(real_t) == 8 ? 1e-15 : 1e-6));
        if (M == OUTPUTS_OFF) LAUNCH(1, 1, k_multiply, outputs[1], count, sizeof(real_t) == 8 ? 1 : 1.1);
        if (M == WAITS) CHECK_CUDA(cudaDeviceSynchronize());
    }
    void backward(const real_t* weights, const Nim::Input* x, int count, const real_t* const* output_grads, real_t* grads) {
        LAUNCH(1, nim::HIDDEN, nim::k_hidden, x, count, weights, false, used, h);
        LAUNCH(1, nim::HIDDEN, k_wrong_back<M>, x, count, h, weights, used, nim::Outputs(output_grads), grads);
        if (M == GRADIENT_OFF) LAUNCH(1, 1, k_multiply, grads + nim::SCALE, nim::HIDDEN, sizeof(real_t) == 8 ? 1 : 2);
    }

  private:
    int room, calls = 0;
    compute_t* h;
    Statistics used{}, spare{device<real_t>(STATISTICS), device<real_t>(STATISTICS)};
};

template <Mistake M>
void modes(Report& report) { check_modes<Nim, Wrong<M>, NimHeads>(report); }
template <Mistake M>
void gradients(Report& report) { check_gradients<Nim, Wrong<M>, NimHeads>(report); }
template <Mistake M>
void precision(Report& report) { check_precision<Nim, Wrong<M>, NimHeads>(report, "toy"); }

#if defined(PRECISION_FLOAT64)
// ---- the rules ----
struct Stuck : Nim {
    static bool legal(const State& s, int a) { return s.piles[0] + s.piles[1] > 1 && Nim::legal(s, a); }
};
struct Endless : Nim {
    static void play(State& s, int a) {
        if (s.moves % 2) Nim::play(s, a);
        else s.player ^= 1, s.moves++;
    }
};
struct BothWin : Nim {
    static float result(const State&, int) { return 1; }
};
struct HalfPoint : Nim {
    static float result(const State& s, int player) { return Nim::result(s, player) / 2; }
};
struct MovesAgain : Nim {
    static void play(State& s, int a) { Nim::play(s, a), s.player ^= a % 3 == 2; }
};
struct OwnRandom : Nim {
    static State start(Random&) {
        static Random own{7};
        return Nim::start(own);
    }
};
struct Forgets : Nim {  // only the labels tell
    static void play(State& s, int a) {
        static int calls = 0;
        Nim::play(s, a), s.moves += ++calls % 5 == 0;
    }
};

// ---- the symmetries ----
struct FirstMoves : Nim {
    HD static int turn_action(int a, int) { return (a + 3) % 6; }
};
struct Collides : Nim {
    HD static int turn_action(int a, int s) { return s ? a / 3 : a; }
};
struct SixTurns : Nim {
    HD static int turn_action(int a, int s) { return s ? (a + 1) % 6 : a; }
};
struct WrongMove : Nim {
    HD static int turn_action(int a, int s) { return s ? 5 - a : a; }
};
struct SameInput : Nim {
    HD static Input turn(const Input& x, int) { return x; }
};
struct WrongLabels : Nim {
    HD static void turn_labels(const float* in, int s, float* out) { *out = s ? -*in : *in; }
};
struct OtherOnGpu : Nim {
    HD static Input turn(const Input& x, int s) {
#ifdef __CUDA_ARCH__
        return x;
#else
        return Nim::turn(x, s);
#endif
    }
};

// ---- the heads ----
struct SlopeOfSquare : Value<Nim> {
    __device__ static real_t loss(const real_t* out, const Sample<Nim>& s, real_t* grad) {
        const real_t loss = Value<Nim>::loss(out, s, grad);
        *grad = value(out) - s.result;  // without tanh's slope
        return loss;
    }
};
struct Unbounded : Value<Nim> {
    __device__ static real_t value(const real_t* out) { return *out; }
};
struct LargePolicy : Policy<Nim> {
    __device__ static real_t loss(const real_t* out, const Sample<Nim>& s, real_t* grad) {
        const real_t loss = Policy<Nim>::loss(out, s, grad);
        for (int a = 0; a < OUTPUTS; a++) grad[a] *= 1.0001;
        return loss;
    }
};
struct Jagged : Policy<Nim> {  // each output's part goes up and down, with a corner every 2.5e-6
    __device__ static real_t loss(const real_t* out, const Sample<Nim>&, real_t* grad) {
        real_t loss = 0;
        for (int a = 0; a < OUTPUTS; a++) {
            const real_t v = out[a] * 4e5, part = v - 2 * floor(v / 2);
            loss += part < 1 ? part : 2 - part, grad[a] = part < 1 ? 4e5 : -4e5;
        }
        return loss;
    }
};
#endif
}  // namespace

int main() {
    if (check_game<Game, GameNetwork, GameHeads>("toy")) return 1;
#if defined(PRECISION_FLOAT64)
    caught("a position with no legal move", "stuck", check_rules<Stuck>);
    caught("moves that take nothing", "longer than MAX_MOVES", check_rules<Endless>);
    caught("both players win", "results", check_rules<BothWin>);
    caught("a win worth a half", "results", check_rules<HalfPoint>);
    caught("a player who moves twice", "pass the turn", check_rules<MovesAgain>);
    caught("a start from a generator of its own", "replayed", check_rules<OwnRandom>);
    caught("a move count that depends on earlier games", "replayed", check_rules<Forgets>);

    caught("symmetry 0 turns the moves", "number 0", check_symmetries<FirstMoves>);
    caught("two moves turned onto one", "another's place", check_symmetries<Collides>);
    caught("a turn of six in a game of two", "a third", check_symmetries<SixTurns>);
    caught("the wrong move turned", "go otherwise", check_symmetries<WrongMove>);
    caught("moves turned, the input not", "go otherwise", check_symmetries<SameInput>);
    caught("labels turned wrongly", "go otherwise", check_symmetries<WrongLabels>);
    caught("the GPU turns otherwise than the CPU", "the GPU's", check_symmetries<OtherOnGpu>);

    caught("a value's loss without tanh's slope", "of value", [](Report& r) { check_heads<Nim>(r, Heads<Policy<Nim>, SlopeOfSquare>{}); });
    caught("a policy's gradient 0.01% too large", "of policy", [](Report& r) { check_heads<Nim>(r, Heads<LargePolicy, Value<Nim>>{}); });
    caught("a value beyond 1", "size of the value", [](Report& r) { check_heads<Nim>(r, Heads<Policy<Nim>, Unbounded>{}); });
    caught("a loss with corners everywhere", "met a corner", [](Report& r) { check_heads<Nim>(r, Heads<Jagged, Value<Nim>>{}); });

    caught("normalization's gradient without the mean's part", "of hidden.w", gradients<NO_MEAN>);
    caught("normalization's gradient without the variance's", "of hidden.w", gradients<NO_VARIANCE>);
    caught("a ReLU ignored", "of norm.scale", gradients<NO_RELU>);
    caught("one tensor's gradient 0.01% too large", "of norm.offset", gradients<TOO_LARGE>);
    caught("one weight of 512 without a gradient", "of hidden.w", gradients<ONE_WEIGHT>);
    caught("a gradient never written", "of out.b", gradients<UNWRITTEN>);

    caught("PLAY normalizes by its own batch", "PLAY of fewer", modes<OWN_STATISTICS>);
    caught("PLAY writes the statistics", "PLAY changed", modes<KEEPS_STATISTICS>);
    caught("the variance divided by count - 1", "PLAY by the batch's", modes<SAMPLE_VARIANCE>);
    caught("all of the room computed, not the count", "written past", modes<WHOLE_ROOM>);
    caught("the network moves the averages itself", "other running statistics", modes<MOVES_AVERAGES>);
    caught("no statistics without outputs", "statistics alone", modes<NEEDS_OUTPUTS>);
    caught("forward waits for the GPU", "waited", modes<WAITS>);
#else
    caught("outputs a tenth too large in this precision", "outputs off float64's, worst of value", precision<OUTPUTS_OFF>);
    caught("a gradient doubled in this precision", "gradients off float64's, worst of norm.scale", precision<GRADIENT_OFF>);
#endif
    caught("outputs that drift from call to call", "the same call twice", modes<NEVER_THE_SAME>);

    // and the copy those are made from is right
    Report right{true};
    modes<NONE>(right);
#if defined(PRECISION_FLOAT64)
    gradients<NONE>(right);
#endif
    for (const std::string& f : right.failures) printf("FAILED without a mistake: %s\n", f.c_str());
    missed += right.failures.size();
    if (missed) printf("%d of %d mistakes MISSED\n", missed, made);
    else printf("all checks passed, %d mistakes caught\n", made);
    return missed != 0;
}
