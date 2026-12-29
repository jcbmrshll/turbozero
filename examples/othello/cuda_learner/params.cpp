#include "layout.h"

#include <cstdio>
#include <cstring>

int tensors(const Tensor** out) {
    static Tensor all[64];
    static int n = 0;
    if (n == 0) {
        int k = 0;
        auto add = [&](const char* name, int offset, int dims, int a, int b = 1, int c = 1, int d = 1,
                       bool frozen = false) {
            Tensor& t = all[k++];
            snprintf(t.name, sizeof t.name, "%s", name);
            t.offset = offset;
            t.size = a * b * c * d;
            const int shape[4] = {a, b, c, d};
            memcpy(t.shape, shape, sizeof shape);
            t.dims = dims;
            t.decayed = dims >= 2;
            t.frozen = frozen;
        };
        add("stem.w", P::stem, 4, C, 2, 3, 3);
        add("stem.a", P::stem_a, 1, C);
        add("stem.b", P::stem_b, 1, C);
        for (int i = 0; i < BLOCKS; i++) {
            const int o = P::block(i);
            char s[28];
            auto name = [&](const char* part) {
                snprintf(s, sizeof s, "b%d.%s", i, part);
                return s;
            };
            add(name("dw.w"), o + P::dw, 2, C, TAPS);
            add(name("dw.a"), o + P::dw_a, 1, C);
            add(name("dw.b"), o + P::dw_b, 1, C, 1, 1, 1, true);
            add(name("expand.w"), o + P::expand, 4, H, C);
            add(name("expand.a"), o + P::expand_a, 1, H);
            add(name("expand.b"), o + P::expand_b, 1, H);
            add(name("project.w"), o + P::project, 4, C, H);
            add(name("project.a"), o + P::project_a, 1, C);
            add(name("project.b"), o + P::project_b, 1, C, 1, 1, 1, i == BLOCKS - 1);
        }
        add("final.a", P::final_a, 1, C);
        add("final.b", P::final_b, 1, C);
        const char* heads[3] = {"policy", "pool", "value"};
        for (int h = 0; h < 3; h++) {
            char s[28];
            snprintf(s, sizeof s, "%s.w", heads[h]);
            add(s, P::heads + h * HEAD * C, 4, HEAD, C);
            snprintf(s, sizeof s, "%s.a", heads[h]);
            add(s, P::heads_a + h * HEAD, 1, HEAD);
            snprintf(s, sizeof s, "%s.b", heads[h]);
            add(s, P::heads_b + h * HEAD, 1, HEAD);
        }
        add("pool_linear.w", P::pool_linear, 2, HEAD, POOLED);
        add("square.w", P::square, 4, 1, HEAD);
        add("pass.w", P::pass_w, 2, 1, POOLED);
        add("pass.b", P::pass_b, 1, 1);
        add("hidden.w", P::hidden_w, 2, HIDDEN, POOLED);
        add("hidden.b", P::hidden_b, 1, HIDDEN);
        add("value_out.w", P::value_w, 2, 1, HIDDEN);
        add("value_out.b", P::value_b, 1, 1);
        n = k;
    }
    *out = all;
    return n;
}
