// What a ray network learns in self-play's training beside its heads' outputs: the heads of ../distill_aux.cuh whose
// targets a position of self-play has in it. They read the trunk and the pooled features, and go on from there:
//
//     aux_soft_policy    the search's visits to the power of 1 / aux_soft_temp, so that the lesser moves count too
//     aux_short_value    what the search thought the position was worth. Positions without that are left out
//     aux_wdl            a loss, a draw or a win
//
// Each has its weight in the loss, and does nothing at 0. A new head's gradients are noise to a network that is trained
// already. So for the first aux_warmup_steps of its own it learns alone, by aux_warmup_lr, and gives the network none.
// The steps are saved with it: one that comes with a save has had them. The metrics have each one's loss, and aux_total_loss, their
// sum by weight, which isn't in `loss`.
#pragma once
#include <memory>

#include "../../../core/trainer.cuh"
#include "../distill_aux.cuh"

namespace othello {
__global__ void k_aux_targets(const Sample<Othello>* samples, int count, real_t power, distill::AuxTargets* targets) {
    const int n = blockIdx.x * trainer::THREADS + threadIdx.x;
    if (n >= count) return;
    const Sample<Othello>& s = samples[n];
    distill::AuxTargets& t = targets[n];
    t.legal = 0, t.is_pass = s.is_legal(Othello::PASS);
    real_t soft[Othello::ACTIONS], sum = 0;
    for (int a = 0; a < Othello::ACTIONS; a++) {
        const bool legal = s.is_legal(a);
        if (a < 64) t.legal |= uint64_t(legal) << a;
        sum += soft[a] = legal && s.policy[a] > 0 ? pow(real_t(s.policy[a]), power) : real_t(0);
    }
    for (int a = 0; a < Othello::ACTIONS; a++) t.soft_policy[a] = sum > 0 ? soft[a] / sum : real_t(0);
    t.short_value = s.search_value;
    t.margin = (s.result > 0) - (s.result < 0);
}
static __global__ void k_add_losses(const double* losses, double* sums) {
    sums[threadIdx.x] += losses[threadIdx.x];
}

template <class N>
class Auxiliary {
    using Bank = distill::AuxHeadBank<N::AUX_CHANNELS, N::AUX_POOLED>;
    static constexpr int LOSSES = distill::detail::NUM_LOSS_SLOTS + 1;  // the last is the total

  public:
    struct Options {
        float soft_weight = 0, soft_temp = 4, short_value_weight = 0, wdl_weight = 0;
        int warmup_steps = 256;
        float warmup_lr = 1e-3f;
        bool operator==(const Options&) const = default;
        std::vector<Setting> list() {
            return {{"aux_soft_weight", &soft_weight, 0, 1e6, true},
                    {"aux_soft_temp", &soft_temp, 0.01, 1000, true},
                    {"aux_short_value_weight", &short_value_weight, 0, 1e6, true},
                    {"aux_wdl_weight", &wdl_weight, 0, 1e6, true},
                    {"aux_warmup_steps", &warmup_steps, 0, 1e9, true},
                    {"aux_warmup_lr", &warmup_lr, 0, 1, true}};
        }
        bool any() const { return soft_weight > 0 || short_value_weight > 0 || wdl_weight > 0; }
    } options;

    explicit Auxiliary(int batch) : batch(batch) {}

    bool prepare(N& net) {
        const uint8_t warming = used.any() ? bank->younger_than(used.warmup_steps) : 0;
        if (options == used && (!used.any() || warming == bank->config().warming)) return false;
        used = options, spatial = pooled = nullptr;
        if (options.any()) {
            distill::AuxConfig config;
            config.w_soft_policy = options.soft_weight, config.soft_policy_temp = options.soft_temp;
            config.w_short_value = options.short_value_weight, config.w_wdl = options.wdl_weight;
            make_bank(), bank->set_config(config);
            config.warming = bank->younger_than(options.warmup_steps), config.warmup_lr = options.warmup_lr;
            bank->set_config(config);
            if (!targets) targets = device<distill::AuxTargets>(batch);
            // the soft policy alone reads the trunk
            if (options.soft_weight > 0 && !(config.warming & distill::detail::BIT_SOFT_POLICY)) {
                if (!spatial_grads) spatial_grads = device<real_t>(spatial_size);
                spatial = spatial_grads;
            }
            if (bank->younger_than(INT64_MAX) & ~config.warming) {
                if (!pooled_grads) pooled_grads = device<real_t>(pooled_size);
                pooled = pooled_grads;
            }
        }
        net.set_aux_grads(spatial, pooled);
        return true;
    }
    void launch(const N& net, const Sample<Othello>* samples) {
        if (!used.any()) return;
        LAUNCH(blocks_of(batch, trainer::THREADS), trainer::THREADS, k_aux_targets, samples, batch, 1 / real_t(used.soft_temp), targets);
        if (spatial) CHECK_CUDA(cudaMemsetAsync(spatial, 0, spatial_size * sizeof(real_t), stream()));
        if (pooled) CHECK_CUDA(cudaMemsetAsync(pooled, 0, pooled_size * sizeof(real_t), stream()));
        bank->forward_backward(batch, net.aux_spatial_features(), net.aux_pooled_features(), nullptr, nullptr, targets, spatial,
                               pooled, nullptr, nullptr);
        LAUNCH(1, LOSSES, k_add_losses, bank->device_losses(), sums);
    }
    void step(float learning_rate, float head_weight_decay) {
        if (!used.any()) return;
        distill::AuxConfig config = bank->config();
        config.weight_decay = head_weight_decay;
        bank->set_config(config), bank->step(learning_rate);
        steps++;
    }
    void report(Metrics& metrics) {
        if (!steps) return;
        const std::vector<double> sum = to_host(sums, LOSSES);
        auto add = [&](const char* name, int slot, bool on) {
            if (!std::isfinite(sum[slot])) throw std::runtime_error(std::string(name) + " isn't finite");
            if (on) metrics[name] = sum[slot] / steps;
        };
        add("aux_total_loss", LOSSES - 1, true);
        add("aux_soft_policy_loss", distill::detail::SLOT_SOFT_POLICY, used.soft_weight > 0);
        add("aux_short_value_loss", distill::detail::SLOT_SHORT_VALUE, used.short_value_weight > 0);
        add("aux_wdl_loss", distill::detail::SLOT_WDL, used.wdl_weight > 0);
        steps = 0;
        CHECK_CUDA(cudaMemset(sums, 0, LOSSES * sizeof(double)));
    }

    static constexpr const char* KEPT = "auxiliary heads' steps";
    bool learned() const { return bool(bank); }
    void keep(StateFile& file) {
        make_bank(), bank->keep(file, KEPT);
        file("steps of this epoch", &steps, 1), file.on_gpu("their losses' sums", sums, LOSSES);
        if (!file.saving) used = {};  // the bank is there, but not by any options yet
    }

  private:
    // Its first weights are always the same. They take no draw from the run's random numbers, so a run with these heads
    // and one without see the same batches
    void make_bank() {
        if (!bank) bank = std::make_unique<Bank>(batch, distill::AuxConfig{}), sums = device<double>(LOSSES);
    }

    const int batch;
    const size_t spatial_size = size_t(batch) * 64 * N::AUX_CHANNELS, pooled_size = size_t(batch) * N::AUX_POOLED;
    Options used;  // as prepared
    std::unique_ptr<Bank> bank;  // made when first asked for, as what follows is
    distill::AuxTargets* targets = nullptr;
    real_t *spatial_grads = nullptr, *pooled_grads = nullptr;
    real_t *spatial = nullptr, *pooled = nullptr;  // those, or null while no head gives the network any
    double* sums = nullptr;  // of each loss over `steps`, those since the last report
    int steps = 0;
};
}  // namespace othello
