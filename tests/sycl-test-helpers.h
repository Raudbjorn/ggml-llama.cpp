#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace sycl_test {

// Exact match against "1": values like "0", "", "false", or "off" must never
// enable hang-prone or opt-in SYCL test paths.
inline bool env_is_one(const char * name) {
    const char * value = std::getenv(name);
    return value != nullptr && std::strcmp(value, "1") == 0;
}

inline int set_env_var(const char * name, const char * value) {
#if defined(_WIN32)
    return _putenv_s(name, value != nullptr ? value : "");
#else
    if (value == nullptr) {
        return unsetenv(name);
    }
    return setenv(name, value, 1);
#endif
}

inline int unset_env_var(const char * name) {
    return set_env_var(name, nullptr);
}

struct compare_metrics {
    double mse        = 0.0;  // mean((test - ref)^2)
    double nmse       = 0.0;  // ||test - ref||^2 / ||ref||^2 (or ||test - ref||^2 if ||ref|| == 0)
    double max_abs    = 0.0;  // max |test - ref|
    double cosine     = 0.0;  // <test, ref> / (||test|| * ||ref||)
    double norm_ratio = 0.0;  // ||test|| / ||ref||
    bool   finite     = true; // false if any input or derived metric is NaN/Inf
};

// Compare `test` against `ref` element-by-element. Non-finite inputs or derived
// values mark `finite = false` so callers never silently pass on NaN/Inf.
inline compare_metrics compare_f32(const float * test, const float * ref, size_t n) {
    double se         = 0.0;
    double sref       = 0.0;
    double stest      = 0.0;
    double dot        = 0.0;
    double maxa       = 0.0;
    bool   all_finite = true;

    for (size_t i = 0; i < n; ++i) {
        const double tv = static_cast<double>(test[i]);
        const double rv = static_cast<double>(ref[i]);
        if (!std::isfinite(tv) || !std::isfinite(rv)) {
            all_finite = false;
        }
        const double diff = tv - rv;
        const double ad   = std::fabs(diff);
        if (std::isnan(ad) || (!std::isnan(maxa) && ad > maxa)) {
            maxa = ad;
        }
        se    += diff * diff;
        sref  += rv * rv;
        stest += tv * tv;
        dot   += tv * rv;
    }

    compare_metrics m;
    m.mse        = n > 0 ? (se / static_cast<double>(n)) : 0.0;
    m.nmse       = sref > 0.0 ? (se / sref) : se;
    m.max_abs    = maxa;
    m.cosine     = (sref > 0.0 && stest > 0.0) ? (dot / (std::sqrt(sref) * std::sqrt(stest))) : 0.0;
    m.norm_ratio = (sref > 0.0 && stest > 0.0) ? std::sqrt(stest / sref) : 0.0;
    m.finite     = all_finite &&
                   std::isfinite(m.mse) &&
                   std::isfinite(m.nmse) &&
                   std::isfinite(m.max_abs) &&
                   std::isfinite(m.cosine) &&
                   std::isfinite(m.norm_ratio);
    return m;
}

inline compare_metrics compare_f32(const std::vector<float> & test, const std::vector<float> & ref) {
    if (test.size() != ref.size()) {
        compare_metrics m;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        m.mse        = nan;
        m.nmse       = nan;
        m.max_abs    = nan;
        m.cosine     = nan;
        m.norm_ratio = nan;
        m.finite     = false;
        return m;
    }
    return compare_f32(test.data(), ref.data(), test.size());
}

} // namespace sycl_test
