// SPDX-License-Identifier: CeCILL-B
#include <slako/io/Delaunay.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace slako {

double orient3d(const Point3& a, const Point3& b, const Point3& c, const Point3& d) {
  const double bx = b.x - a.x, by = b.y - a.y, bz = b.z - a.z;
  const double cx = c.x - a.x, cy = c.y - a.y, cz = c.z - a.z;
  const double dx = d.x - a.x, dy = d.y - a.y, dz = d.z - a.z;
  return bx * (cy * dz - cz * dy) - by * (cx * dz - cz * dx) + bz * (cx * dy - cy * dx);
}

namespace {

struct Cell {
  std::array<int, 4> v;   // positively oriented
  std::array<int, 4> nb;  // nb[i]: cell across the face opposite v[i]
  Point3 center;          // circumsphere, cached: the cavity search tests many cells
  double r2 = 0;
  bool alive = false;
};

// Circumsphere of (a, b, c, d): solve 2 (b-a).x = |b-a|^2 etc. for the center
// relative to a.
void circumsphere(const Point3& a, const Point3& b, const Point3& c, const Point3& d,
                  Point3& center, double& r2) {
  const double bx = b.x - a.x, by = b.y - a.y, bz = b.z - a.z;
  const double cx = c.x - a.x, cy = c.y - a.y, cz = c.z - a.z;
  const double dx = d.x - a.x, dy = d.y - a.y, dz = d.z - a.z;
  const double rb = 0.5 * (bx * bx + by * by + bz * bz);
  const double rc = 0.5 * (cx * cx + cy * cy + cz * cz);
  const double rd = 0.5 * (dx * dx + dy * dy + dz * dz);

  const double det =
      bx * (cy * dz - cz * dy) - by * (cx * dz - cz * dx) + bz * (cx * dy - cy * dx);
  // Cramer's rule on [b; c; d] x = [rb; rc; rd].
  const double x =
      (rb * (cy * dz - cz * dy) - by * (rc * dz - cz * rd) + bz * (rc * dy - cy * rd)) /
      det;
  const double y =
      (bx * (rc * dz - cz * rd) - rb * (cx * dz - cz * dx) + bz * (cx * rd - rc * dx)) /
      det;
  const double z =
      (bx * (cy * rd - rc * dy) - by * (cx * rd - rc * dx) + rb * (cx * dy - cy * dx)) /
      det;
  center = {a.x + x, a.y + y, a.z + z};
  r2 = x * x + y * y + z * z;
}

class Triangulation {
 public:
  explicit Triangulation(const std::vector<Point3>& pts) : p_(pts), n_(pts.size()) {
    // Super-tetrahedron: a regular tetrahedron centred on the bounding box,
    // large enough that every real point is well inside it.
    Point3 lo = pts[0], hi = pts[0];
    for (const auto& q : pts) {
      lo = {std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z)};
      hi = {std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
    }
    const Point3 c{0.5 * (lo.x + hi.x), 0.5 * (lo.y + hi.y), 0.5 * (lo.z + hi.z)};
    const double ext = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
    if (!(ext > 0)) throw std::runtime_error("slako: delaunay_3d: all points coincide");
    const double R = 8.0 * ext;
    p_.push_back({c.x + R, c.y + R, c.z + R});
    p_.push_back({c.x + R, c.y - R, c.z - R});
    p_.push_back({c.x - R, c.y + R, c.z - R});
    p_.push_back({c.x - R, c.y - R, c.z + R});

    std::array<int, 4> sv = {static_cast<int>(n_), static_cast<int>(n_) + 1,
                             static_cast<int>(n_) + 2, static_cast<int>(n_) + 3};
    if (orient3d(p_[sv[0]], p_[sv[1]], p_[sv[2]], p_[sv[3]]) < 0) std::swap(sv[2], sv[3]);
    last_ = make_cell(sv, {-1, -1, -1, -1});
  }

  void insert_all() {
    for (std::size_t i = 0; i < n_; ++i) insert(static_cast<int>(i));
  }

  std::vector<Tet> result() const {
    std::vector<Tet> out;
    for (const auto& c : cells_) {
      if (!c.alive) continue;
      bool real = true;
      for (int v : c.v) real = real && v < static_cast<int>(n_);
      if (real) out.push_back(c.v);
    }
    return out;
  }

 private:
  int make_cell(const std::array<int, 4>& v, const std::array<int, 4>& nb) {
    int id;
    if (!free_.empty()) {
      id = free_.back();
      free_.pop_back();
    } else {
      id = static_cast<int>(cells_.size());
      cells_.emplace_back();
      stamp_.push_back(0);
    }
    Cell& c = cells_[id];
    c.v = v;
    c.nb = nb;
    c.alive = true;
    circumsphere(p_[v[0]], p_[v[1]], p_[v[2]], p_[v[3]], c.center, c.r2);
    return id;
  }

  bool in_circumsphere(int cell, const Point3& q) const {
    const Cell& c = cells_[cell];
    const double dx = q.x - c.center.x, dy = q.y - c.center.y, dz = q.z - c.center.z;
    return dx * dx + dy * dy + dz * dz < c.r2;
  }

  // A cell whose circumsphere contains q. Visibility walk first (cheap, and
  // guaranteed to terminate on a Delaunay triangulation in exact arithmetic);
  // a scan of every live cell if rounding sends it astray.
  int locate(const Point3& q) {
    int t = last_;
    if (!cells_[t].alive) t = first_alive();
    for (std::size_t step = 0; step < cells_.size() + 8; ++step) {
      const Cell& c = cells_[t];
      int next = -1;
      for (int k = 0; k < 4 && next < 0; ++k) {
        const int i = (k + static_cast<int>(step)) & 3;
        const Point3* pt[4];
        for (int j = 0; j < 4; ++j) pt[j] = (j == i) ? &q : &p_[c.v[j]];
        if (orient3d(*pt[0], *pt[1], *pt[2], *pt[3]) < 0 && c.nb[i] >= 0) next = c.nb[i];
      }
      if (next < 0) {
        if (in_circumsphere(t, q)) return t;
        break;
      }
      t = next;
    }
    for (std::size_t i = 0; i < cells_.size(); ++i)
      if (cells_[i].alive && in_circumsphere(static_cast<int>(i), q))
        return static_cast<int>(i);
    throw std::runtime_error("slako: delaunay_3d: could not locate a point");
  }

  int first_alive() const {
    for (std::size_t i = 0; i < cells_.size(); ++i)
      if (cells_[i].alive) return static_cast<int>(i);
    throw std::runtime_error("slako: delaunay_3d: empty triangulation");
  }

  struct BoundaryFace {
    std::array<int, 4>
        v;             // the new cell: the old cell with the face's apex replaced by p
    int slot;          // index of p in v (also the face's slot in the new cell)
    int outside;       // cell across the face
    int outside_slot;  // which neighbour entry of `outside` pointed at the old cell
  };

  void insert(int pi) {
    const Point3& q = p_[pi];
    ++epoch_;

    // --- cavity: connected set of cells whose circumsphere contains q -------
    std::vector<int> cavity;
    std::vector<int> stack;
    const int seed = locate(q);
    stamp_[seed] = epoch_;
    stack.push_back(seed);
    while (!stack.empty()) {
      const int t = stack.back();
      stack.pop_back();
      cavity.push_back(t);
      for (int i = 0; i < 4; ++i) {
        const int o = cells_[t].nb[i];
        if (o >= 0 && stamp_[o] != epoch_ && in_circumsphere(o, q)) {
          stamp_[o] = epoch_;
          stack.push_back(o);
        }
      }
    }

    // --- boundary of the cavity ---------------------------------------------
    std::vector<BoundaryFace> faces;
    for (int t : cavity)
      for (int i = 0; i < 4; ++i) {
        const int o = cells_[t].nb[i];
        if (o >= 0 && stamp_[o] == epoch_) continue;  // interior face
        BoundaryFace f;
        f.v = cells_[t].v;
        f.v[i] = pi;
        f.slot = i;
        f.outside = o;
        f.outside_slot = -1;
        if (o >= 0)
          for (int s = 0; s < 4; ++s)
            if (cells_[o].nb[s] == t) f.outside_slot = s;
        // Star-shapedness check: p must see every boundary face from the same
        // side as the apex it replaces, i.e. the new cell keeps its orientation.
        if (!(orient3d(p_[f.v[0]], p_[f.v[1]], p_[f.v[2]], p_[f.v[3]]) > 0))
          throw std::runtime_error(
              "slako: delaunay_3d: degenerate insertion cavity at point " +
              std::to_string(pi) +
              " (nearly cospherical or coplanar points); use "
              "another seed");
        faces.push_back(f);
      }

    for (int t : cavity) {
      cells_[t].alive = false;
      free_.push_back(t);
    }

    // --- retriangulate: one new cell per boundary face ---------------------
    // Faces of a new cell that contain p are shared with another new cell
    // along an edge; pair them up through that edge.
    std::unordered_map<std::uint64_t, std::pair<int, int>> edge_to_face;
    edge_to_face.reserve(faces.size() * 2);
    for (const auto& f : faces) {
      const int id = make_cell(f.v, {-1, -1, -1, -1});
      cells_[id].nb[f.slot] = f.outside;
      if (f.outside >= 0) cells_[f.outside].nb[f.outside_slot] = id;

      for (int j = 0; j < 4; ++j) {
        if (j == f.slot) continue;
        int a = -1, b = -1;  // the two non-p vertices of the face opposite v[j]
        for (int k = 0; k < 4; ++k) {
          if (k == j || k == f.slot) continue;
          (a < 0 ? a : b) = f.v[k];
        }
        if (a > b) std::swap(a, b);
        const std::uint64_t key = (static_cast<std::uint64_t>(a) << 32) | b;
        auto it = edge_to_face.find(key);
        if (it == edge_to_face.end()) {
          edge_to_face.emplace(key, std::make_pair(id, j));
        } else {
          cells_[id].nb[j] = it->second.first;
          cells_[it->second.first].nb[it->second.second] = id;
          edge_to_face.erase(it);
        }
      }
      last_ = id;
    }
  }

  std::vector<Point3> p_;  // real points, then the four super-tetrahedron vertices
  std::size_t n_;          // number of real points
  std::vector<Cell> cells_;
  std::vector<int> free_;
  std::vector<std::uint32_t> stamp_;
  std::uint32_t epoch_ = 0;
  int last_ = 0;
};

}  // namespace

std::vector<Tet> delaunay_3d(const std::vector<Point3>& points) {
  if (points.size() < 4) throw std::runtime_error("slako: delaunay_3d needs >= 4 points");
  Triangulation t(points);
  t.insert_all();
  return t.result();
}

}  // namespace slako
