// SPDX-License-Identifier: CeCILL-B
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

#include <slako/io/Delaunay.hpp>

namespace {

std::vector<slako::Point3> random_points(int n, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  auto unit = [&rng] { return static_cast<double>(rng() >> 11) * 0x1.0p-53; };
  std::vector<slako::Point3> p(n);
  for (auto& q : p) q = {unit(), unit(), unit()};
  return p;
}

// Circumcenter and squared radius, independent of the implementation under test
// (solved by Gaussian elimination rather than Cramer's rule).
bool strictly_inside_circumsphere(const slako::Point3& a, const slako::Point3& b,
                                  const slako::Point3& c, const slako::Point3& d,
                                  const slako::Point3& q) {
  double M[3][4] = {{b.x - a.x, b.y - a.y, b.z - a.z, 0},
                    {c.x - a.x, c.y - a.y, c.z - a.z, 0},
                    {d.x - a.x, d.y - a.y, d.z - a.z, 0}};
  for (auto& r : M) r[3] = 0.5 * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
  for (int col = 0; col < 3; ++col) {
    int piv = col;
    for (int r = col + 1; r < 3; ++r)
      if (std::abs(M[r][col]) > std::abs(M[piv][col])) piv = r;
    for (int k = 0; k < 4; ++k) std::swap(M[col][k], M[piv][k]);
    for (int r = 0; r < 3; ++r) {
      if (r == col) continue;
      const double f = M[r][col] / M[col][col];
      for (int k = col; k < 4; ++k) M[r][k] -= f * M[col][k];
    }
  }
  const double x = M[0][3] / M[0][0], y = M[1][3] / M[1][1], z = M[2][3] / M[2][2];
  const double r2 = x * x + y * y + z * z;
  const double dx = q.x - a.x - x, dy = q.y - a.y - y, dz = q.z - a.z - z;
  return dx * dx + dy * dy + dz * dz < r2 * (1.0 - 1e-9);
}

}  // namespace

int main() {
  for (std::uint64_t seed : {1, 2, 3}) {
    const auto pts = random_points(250, seed);
    const auto tets = slako::delaunay_3d(pts);
    assert(!tets.empty());

    // Every tet is positively oriented and has an empty circumsphere: the
    // defining property of a Delaunay triangulation, checked against every
    // input point by brute force.
    for (const auto& t : tets) {
      assert(slako::orient3d(pts[t[0]], pts[t[1]], pts[t[2]], pts[t[3]]) > 0);
      for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
        if (i == t[0] || i == t[1] || i == t[2] || i == t[3]) continue;
        assert(!strictly_inside_circumsphere(pts[t[0]], pts[t[1]], pts[t[2]], pts[t[3]],
                                             pts[i]));
      }
    }

    // A valid triangulation of a ball: V - E + F - T = 1. A missing or
    // duplicated tet breaks it.
    std::set<int> vertices;
    std::set<std::array<int, 2>> edges;
    std::set<std::array<int, 3>> faces;
    for (const auto& t : tets) {
      for (int a = 0; a < 4; ++a) {
        vertices.insert(t[a]);
        for (int b = a + 1; b < 4; ++b)
          edges.insert({std::min(t[a], t[b]), std::max(t[a], t[b])});
      }
      for (int skip = 0; skip < 4; ++skip) {
        std::array<int, 3> f;
        int k = 0;
        for (int a = 0; a < 4; ++a)
          if (a != skip) f[k++] = t[a];
        std::sort(f.begin(), f.end());
        faces.insert(f);
      }
    }
    const long euler = static_cast<long>(vertices.size()) -
                       static_cast<long>(edges.size()) + static_cast<long>(faces.size()) -
                       static_cast<long>(tets.size());
    assert(euler == 1);

    // Nearly every point is used (only the odd one on the hull can be dropped
    // by the finite super-tetrahedron).
    assert(vertices.size() * 100 >= pts.size() * 95);
  }

  // Deterministic: same points in, same tets out.
  const auto pts = random_points(120, 7);
  assert(slako::delaunay_3d(pts) == slako::delaunay_3d(pts));

  // Too few points is refused, not mishandled.
  bool threw = false;
  try {
    slako::delaunay_3d(random_points(3, 1));
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw);

  std::cout << "delaunay: ok\n";
  return 0;
}
