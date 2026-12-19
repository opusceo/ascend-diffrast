#pragma once

// Share the base index with binning. For NPOT dimensions, rounding u*n
// before subtracting the base loses low bits that can dominate a small
// accumulated gradient. Split u so the high product is exact (<= 2^24
// units of 1/2048) and subtract the texel center before adding the tail.
__aicore__ inline float v05_residual(float u, int32_t n, int32_t base, float shifted) {
    if (((n & (n - 1)) == 0 && u >= 0.0f) || n > 4096 || !(u >= -2.0f && u <= 2.0f)) {
        return shifted - static_cast<float>(base);
    }
    const float hi = static_cast<float>(static_cast<int32_t>(u * 2048.0f)) / 2048.0f;
    const float center = static_cast<float>(base) + 0.5f;
    const float f = (hi * static_cast<float>(n) - center) + (u - hi) * static_cast<float>(n);
    return f;
}

// At a rounded center the two one-sided UV derivatives can differ.
// Resolve the sign before selecting the tile, including the wrap seam.
__aicore__ inline int32_t v05_base(float u, int32_t n, float shifted) {
    const int32_t i = static_cast<int32_t>(shifted);
    const float integral = static_cast<float>(i);
    if (integral > shifted) return i - 1;
    if (integral == shifted && n <= 4096 && u >= -2.0f && u <= 2.0f) {
        // At a candidate center |u| >= 2^-13 up to one rounding step.
        // Use two bounded int32 conversions. The device gave the wrong
        // side at u=1.1f with a direct conversion of u*2^37 to int64.
        const int32_t hi = static_cast<int32_t>(u * 262144.0f);
        const float tail = u - static_cast<float>(hi) / 262144.0f;
        const int32_t lo = static_cast<int32_t>(tail * 137438953472.0f);
        const int64_t gap = (static_cast<int64_t>(i) * 2 + 1) * 131072 -
                            static_cast<int64_t>(hi) * n;
        if (static_cast<int64_t>(lo) * n < gap * 524288) return i - 1;
    }
    return i;
}

__aicore__ inline float v05_fraction(float u, int32_t n, int32_t base, float shifted) {
    const float f = v05_residual(u, n, base, shifted);
    return f < 0.0f ? 0.0f : (f > 1.0f ? 1.0f : f);
}

// Compute the left weight directly near a right texel centre. Subtracting
// a rounded fraction near one can destroy the entire texture gradient.
__aicore__ inline float v05_complement(float u, int32_t n, int32_t base, float shifted, float f) {
    if (n > 4096 || !(u >= -2.0f && u <= 2.0f) || ((n & (n - 1)) == 0 && u >= 0.0f)) {
        return 1.0f - f;
    }
    const float g = -v05_residual(u, n, base + 1, shifted);
    return g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
}
