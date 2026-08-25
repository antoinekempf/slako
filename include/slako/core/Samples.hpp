// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace slako {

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