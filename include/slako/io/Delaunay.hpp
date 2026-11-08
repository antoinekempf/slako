// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <array>
#include <vector>

namespace slako {

struct Point3 {
  double x = 0, y = 0, z = 0;
};

// Four vertex indices into the point array, ordered so that orient3d(a,b,c,d)
// is positive.
using Tet = std::array<int, 4>;

// Signed volume * 6 of the tetrahedron (a, b, c, d): det[b-a; c-a; d-a].
// Positive for the orientation every Tet returned below has.
double orient3d(const Point3& a, const Point3& b, const Point3& c, const Point3& d);

// Delaunay tetrahedralization of a 3D point set by incremental Bowyer-Watson,
// written here so the project needs no mesh-generation dependency (the
// fetch-at-configure policy would otherwise need yet another tarball on an
// offline cluster).
//
// Inserts the points in the order given: a random order keeps point location
// cheap, so callers should not pass points sorted along an axis.
//
// The point set is enclosed in a finite super-tetrahedron whose vertices are
// dropped at the end, together with every tet touching one. The result is the
// Delaunay triangulation of the points *and* those four far vertices restricted
// to the real ones: every returned tet has an empty circumsphere (no input
// point strictly inside), but the region covered can fall slightly short of the
// convex hull near its boundary. Fine for generating a test operator, not a
// substitute for a meshing library.
//
// Throws std::runtime_error, never returns a corrupt mesh, if floating-point
// error makes an insertion cavity non star-shaped (points nearly cospherical or
// coplanar); another seed fixes it. Needs at least 4 points not all coplanar.
std::vector<Tet> delaunay_3d(const std::vector<Point3>& points);

}  // namespace slako
