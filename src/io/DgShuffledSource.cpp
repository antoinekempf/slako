// SPDX-License-Identifier: CeCILL-B
#include <cstdint>
#include <stdexcept>
#include <string>

#include <slako/io/MatrixBundle.hpp>
#include <slako/io/Permutation.hpp>

namespace slako {
namespace {

// The `dg_structured` operator with its cells renumbered at random.
//
// Why this exists: on a structured grid numbered lexicographically the natural
// ordering is already close to the best a bandwidth-reducing reordering can
// do, so a reordering axis would show nothing. Real DG meshes come out of a
// mesh generator with an arbitrary numbering. This source reproduces that one
// property -- an arbitrary cell numbering -- on top of a known connectivity.
//
// What it is NOT: an unstructured mesh. Connectivity is still the 6-face
// stencil of a hexahedral grid, so degree and block structure are those of
// `dg_structured`. A tetrahedral or polyhedral mesh has a different degree
// distribution; do not read a result obtained here as one for such a mesh.
//
// Cells move as whole blocks (all (p+1)^3 DOFs of a cell stay contiguous and in
// order), the same way a DG assembler numbers them, so block formats keep their
// dense blocks.
//
// params: nx ny nz p [seed]. `seed` defaults to 1 and is part of the matrix
// identity: the permutation is a pure function of it and of the grid.
class DgShuffledSource final : public MatrixSource {
 public:
  MatrixBundle load(const std::string& id,
                    const std::map<std::string, std::string>& params) override {
    auto structured = MatrixSourceRegistry::instance().create("dg_structured");
    MatrixBundle b = structured->load(id, params);

    auto get = [&](const char* key) {
      auto it = params.find(key);
      if (it == params.end())
        throw std::runtime_error("slako: matrix '" + id + "': missing '" + key +
                                 "' parameter");
      return std::stoi(it->second);
    };
    const int p = get("p");
    const ordinal_t nb = (p + 1) * (p + 1) * (p + 1);

    std::uint64_t seed = 1;
    if (auto it = params.find("seed"); it != params.end())
      seed = static_cast<std::uint64_t>(std::stoull(it->second));

    const ordinal_t n_cells = b.A.numRows() / nb;
    b.A = permute_symmetric(b.A, shuffled_cell_permutation(n_cells, nb, seed));
    return b;
  }
};

}  // namespace

SLAKO_REGISTER(MatrixSourceRegistry, "dg_shuffled",
               "dg_structured with cells renumbered at random, params: nx ny nz p [seed]",
               [] { return std::unique_ptr<MatrixSource>(new DgShuffledSource()); })

}  // namespace slako
