// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace slako {

// A confidence interval for the median, and how much confidence it really has.
struct MedianInterval {
  double lo = 0.0, hi = 0.0;
  double coverage = 0.0;  // 0 when there are too few samples to say anything
};

struct Samples {
  std::vector<double> t;  // seconds

  void add(double s) { t.push_back(s); }
  std::size_t n() const { return t.size(); }
  bool empty() const { return t.empty(); }

  double min() const { return *std::min_element(t.begin(), t.end()); }
  double max() const { return *std::max_element(t.begin(), t.end()); }

  double median() const {
    std::vector<double> c = t;
    std::sort(c.begin(), c.end());
    const std::size_t m = c.size() / 2;
    return (c.size() % 2) ? c[m] : 0.5 * (c[m - 1] + c[m]);
  }

  // A confidence interval for the median that assumes nothing about the
  // distribution of the times (which are skewed, and have outliers): the interval
  // between two order statistics, x(l) and x(n+1-l), whose coverage is exact and
  // comes from the binomial distribution -- the median is below x(l) only if at most
  // l-1 of the n samples are, which for a true median has probability
  // P(Bin(n, 1/2) <= l-1). The widest l with that probability at most (1-confidence)/2
  // is taken. With fewer than six samples even [min, max] does not reach 95%:
  // `coverage` then says what it does reach (n=5: 93.75%) instead of pretending.
  MedianInterval median_interval(double confidence = 0.95) const {
    MedianInterval out;
    const std::size_t n = t.size();
    if (n < 2) return out;
    std::vector<double> c = t;
    std::sort(c.begin(), c.end());

    const double alpha_half = (1.0 - confidence) / 2.0;
    // P(Bin(n, 1/2) <= k), accumulated term by term in log space (n can be large).
    const double log_n_fact = std::lgamma(static_cast<double>(n) + 1.0);
    const double ln2n = static_cast<double>(n) * std::log(2.0);
    auto pmf = [&](std::size_t k) {
      return std::exp(log_n_fact - std::lgamma(static_cast<double>(k) + 1.0) -
                      std::lgamma(static_cast<double>(n - k) + 1.0) - ln2n);
    };
    std::size_t l = 1;    // 1-based rank of the lower end
    double cdf = pmf(0);  // P(Bin <= l-1), for l = 1
    for (std::size_t k = 1; k < n / 2; ++k) {
      const double next = cdf + pmf(k);  // P(Bin <= k): l = k+1
      if (next > alpha_half) break;
      cdf = next;
      l = k + 1;
    }
    out.lo = c[l - 1];
    out.hi = c[n - l];
    out.coverage = 1.0 - 2.0 * cdf;
    return out;
  }

  double mad() const {
    const double med = median();
    std::vector<double> d;
    d.reserve(t.size());
    for (double x : t) d.push_back(std::fabs(x - med));
    Samples s{d};
    return s.median();
  }
};

}  // namespace slako