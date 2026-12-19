// Host arithmetic check only. No device or CANN dependencies.
#include <cassert>
#include <initializer_list>
#include <cmath>
#include <cstdint>
#include <cstdio>
#define __aicore__
#include "../trilinear_v05_fraction.h"
int main() {
    int checks = 0;
    for (int n : {1, 33, 64, 65, 127, 192, 384, 4095}) {
        for (int i = -2*n; i < 2*n; ++i) {
            const float c = (i + 0.5f) / n;
            for (float u : {std::nextafter(c, -2.f), c, std::nextafter(c, 2.f)}) {
                const double exact = double(u) * n - 0.5;
                const float s = u * n - 0.5f;
                const int idx = v05_base(u,n,s);
                if (idx != std::floor(exact)) { std::printf("n=%d u=%.12g s=%.12g exact=%.15g idx=%d\n",n,u,s,exact,idx); return 1; }
                assert(std::abs(v05_fraction(u,n,idx,s) - (exact-idx)) < 3e-7);
                const float f = v05_fraction(u, n, idx, s);
                const float g = v05_complement(u, n, idx, s, f);
                assert(std::abs(g - (idx + 1 - exact)) < 3e-7);
                assert(std::abs(double(g) + f - 1.0) < 3e-7);
                if (n == 65 && u == -0.1f) assert(g > 0);
                ++checks;
            }
        }
    }
    const float u = -0.1f;
    const float s = u * 65 - 0.5f;
    assert(s == -7 && v05_base(u,65,s) == -8);
    if (v05_complement(u,65,-8,s,v05_fraction(u,65,-8,s)) != float(-6.5-double(u)*65)) return 1;
    assert(v05_base(1.1f,65,1.1f*65-0.5f) == 71);
    // Regression checks for the three npot1517_mixed float32 texel-center kinks.
    const struct { float val; int n; int left_idx; int right_idx; } kinks[] = {
        {0.9f, 15, 12, 13},
        {0.7f, 15, 9, 10},
        {0.7f, 5, 2, 3},
    };
    for (const auto& k : kinks) {
        const float sk = k.val * k.n - 0.5f;
        assert(sk == float(k.right_idx));
        assert(v05_base(k.val, k.n, sk) == k.left_idx);
        const float fk = v05_fraction(k.val, k.n, k.left_idx, sk);
        const float gk = v05_complement(k.val, k.n, k.left_idx, sk, fk);
        assert(std::abs(double(fk) + gk - 1.0) < 3e-7);
        const float prev = std::nextafter(k.val, -2.0f);
        const float sp = prev * k.n - 0.5f;
        assert(v05_base(prev, k.n, sp) == k.left_idx);
        const float next = std::nextafter(k.val, 2.0f);
        const float sn = next * k.n - 0.5f;
        assert(v05_base(next, k.n, sn) == k.right_idx);
        ++checks;
    }
    std::printf("%d center checks passed, wrap base corrected from -7 to -8\n", checks);
}
