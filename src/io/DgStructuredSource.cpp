// SPDX-License-Identifier: CeCILL-B
#include <stdexcept>
#include <string>

#include <Kokkos_Core.hpp>

#include <slako/io/MatrixBundle.hpp>

namespace slako {
namespace {

int param_int(const std::map<std::string, std::string>& p, const std::string& key,
              const std::string& id) {
  auto it = p.find(key);
  if (it == p.end())
    throw std::runtime_error("slako: matrix '" + id + "': missing '" + key +
                             "' parameter");
  return std::stoi(it->second);
}

// Generates the sparsity structure of a discontinuous-Galerkin operator on a
// structured hexahedral grid, without going through a file.
//
// Why this exists: a MatrixMarket export of a realistic DG operator runs to
// several gigabytes of text, cannot be committed, and takes minutes to parse
// on every run. SpMV performance depends on the *structure* -- sparsity
// pattern, block size, density, DOF ordering -- not on the values, so a
// generated operator with the same structure measures the same thing while
// being reproducible by anyone from ten lines of YAML.
//
// What it does NOT replace: anything sensitive to the actual coefficients. A
// solver's iteration count is a property of the physics, so convergence
// studies still need the real matrices.
//
// Structure, matching a standard DG assembler's layout (and this project's
// driving use case, the neutron-diffusion operator -- see data/README.md):
//   - cells numbered lexicographically, ic = i + nx*(j + ny*k)
//   - n_basis DOFs per cell, contiguous: dof = ic * n_basis + local, with
//     n_basis = (p+1)^3 for the tensor basis Q_p (`basis: qk`, the default) and
//     (p+1)(p+2)(p+3)/6 for the full-degree basis P_p (`basis: pk`): 4 for P1, 10 for P2
//   - coupling to face neighbours only (6 in 3D), no edges or corners
//   - every block is dense n_basis x n_basis, column indices sorted by cell
//
// Note that with lexicographic numbering, face neighbours emitted in the order
// -nxy, -nx, -1, ic, +1, +nx, +nxy are already ascending, so column indices
// come out sorted without an explicit sort.
//
// Built in the host execution space: the bundle is the host-side reference
// truth, and the device transfer belongs to Operator::build.
class DgStructuredSource final : public MatrixSource {
 public:
  using host_exec = Kokkos::DefaultHostExecutionSpace;
  using graph_t = typename MatrixBundle::host_crs_t::staticcrsgraph_type;
  using row_map_t = typename graph_t::row_map_type::non_const_type;
  using entries_t = typename graph_t::entries_type::non_const_type;
  using values_t = typename MatrixBundle::host_crs_t::values_type::non_const_type;

  MatrixBundle load(const std::string& id,
                    const std::map<std::string, std::string>& params) override {
    const int nx = param_int(params, "nx", id);
    const int ny = param_int(params, "ny", id);
    const int nz = param_int(params, "nz", id);
    const int p = param_int(params, "p", id);
    if (nx <= 0 || ny <= 0 || nz <= 0 || p < 0)
      throw std::runtime_error("slako: matrix '" + id + "': nx, ny, nz must be > 0");

    const auto it = params.find("basis");
    const std::string basis = it == params.end() ? "qk" : it->second;
    if (basis != "qk" && basis != "pk")
      throw std::runtime_error("slako: matrix '" + id +
                               "': basis must be 'qk' or 'pk' (got '" + basis + "')");

    // DOFs per cell, 3D.
    const int nb =
        basis == "pk" ? (p + 1) * (p + 2) * (p + 3) / 6 : (p + 1) * (p + 1) * (p + 1);
    const ordinal_t n_cells = static_cast<ordinal_t>(nx) * ny * nz;
    const ordinal_t n_rows = n_cells * nb;
    const ordinal_t nxy = static_cast<ordinal_t>(nx) * ny;

    // --- Count non-zeros per row ----------------------------------------
    Kokkos::View<int*, Kokkos::HostSpace> nnz_per_row(
        Kokkos::view_alloc("slako::gen_nnz_per_row", Kokkos::WithoutInitializing),
        n_rows);

    Kokkos::parallel_for(
        "slako::gen_count", Kokkos::RangePolicy<host_exec>(0, n_cells),
        KOKKOS_LAMBDA(const ordinal_t ic) {
          const int i = ic % nx;
          const int j = (ic / nx) % ny;
          const int k = ic / nxy;
          const int n_blocks = 1 + (i > 0) + (i < nx - 1) + (j > 0) + (j < ny - 1) +
                               (k > 0) + (k < nz - 1);
          for (int a = 0; a < nb; ++a) nnz_per_row(ic * nb + a) = n_blocks * nb;
        });

    // --- Row map by prefix sum ------------------------------------------
    row_map_t row_map(
        Kokkos::view_alloc("slako::gen_rowmap", Kokkos::WithoutInitializing), n_rows + 1);

    Kokkos::parallel_scan(
        "slako::gen_rowmap", Kokkos::RangePolicy<host_exec>(0, n_rows + 1),
        KOKKOS_LAMBDA(const ordinal_t i, size_type& update, const bool final) {
          if (final) row_map(i) = update;
          if (i < n_rows) update += nnz_per_row(i);
        });

    size_type total_nnz = 0;
    Kokkos::deep_copy(total_nnz, Kokkos::subview(row_map, n_rows));

    entries_t entries(
        Kokkos::view_alloc("slako::gen_entries", Kokkos::WithoutInitializing), total_nnz);
    values_t values(Kokkos::view_alloc("slako::gen_values", Kokkos::WithoutInitializing),
                    total_nnz);

    // --- Fill entries and values ----------------------------------------
    Kokkos::parallel_for(
        "slako::gen_fill", Kokkos::RangePolicy<host_exec>(0, n_cells),
        KOKKOS_LAMBDA(const ordinal_t ic) {
          const int i = ic % nx;
          const int j = (ic / nx) % ny;
          const int k = ic / nxy;

          ordinal_t blocks[7];
          int nblk = 0;
          if (k > 0) blocks[nblk++] = ic - nxy;
          if (j > 0) blocks[nblk++] = ic - nx;
          if (i > 0) blocks[nblk++] = ic - 1;
          blocks[nblk++] = ic;
          if (i < nx - 1) blocks[nblk++] = ic + 1;
          if (j < ny - 1) blocks[nblk++] = ic + nx;
          if (k < nz - 1) blocks[nblk++] = ic + nxy;

          for (int a = 0; a < nb; ++a) {
            const size_type row_start = row_map(ic * nb + a);
            for (int blk = 0; blk < nblk; ++blk) {
              const ordinal_t col_base = blocks[blk] * nb;
              const bool diagonal_block = (blocks[blk] == ic);
              for (int b = 0; b < nb; ++b) {
                const size_type pos = row_start + blk * nb + b;
                entries(pos) = col_base + b;
                // Values are arbitrary but deterministic, and shaped like a
                // diffusion operator: a dominant diagonal, lighter face
                // coupling. Irrelevant to SpMV timings, but it means the
                // generated operator is already usable the day a solver kernel
                // needs one that converges.
                if (diagonal_block)
                  values(pos) = (a == b) ? 8.0 + 0.25 * a : -0.15;
                else
                  values(pos) = -0.05;
              }
            }
          }
        });

    Kokkos::fence();

    MatrixBundle bundle;
    bundle.id = id;
    bundle.A = MatrixBundle::host_crs_t("slako::generated", n_rows, n_rows, total_nnz,
                                        values, row_map, entries);
    return bundle;
  }
};

}  // namespace

SLAKO_REGISTER(MatrixSourceRegistry, "dg_structured",
               "structured DG operator, params: nx ny nz p basis=qk|pk",
               [] { return std::unique_ptr<MatrixSource>(new DgStructuredSource()); })

}  // namespace slako