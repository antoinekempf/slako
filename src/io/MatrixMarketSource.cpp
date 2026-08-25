// SPDX-License-Identifier: BSD-3-Clause
#include <stdexcept>

#include <KokkosSparse_IOUtils.hpp>
#include <slako/io/MatrixBundle.hpp>

namespace slako {
namespace {

// The reader lives in KokkosSparse::Impl: not a public API, and it may change
// between versions. It is still worth using rather than reimplementing a
// MatrixMarket parser, but the call is confined to this single file so a
// breakage touches one point of the project.
//
// Checked against KokkosKernels 5.2.1:
//   template <typename crsMat_t>
//   crsMat_t KokkosSparse::Impl::read_kokkos_crst_matrix(const char* filename);
class MatrixMarketSource final : public MatrixSource {
 public:
  MatrixBundle load(const std::string& id,
                    const std::map<std::string, std::string>& params) override {
    auto it = params.find("path");
    if (it == params.end())
      throw std::runtime_error("slako: matrix '" + id + "': missing 'path' parameter");

    MatrixBundle b;
    b.id = id;
    // Read straight into HostSpace: the reference truth stays on the host and
    // the device transfer is charged to Operator::build, not to loading.
    b.A = KokkosSparse::Impl::read_kokkos_crst_matrix<MatrixBundle::host_crs_t>(
        it->second.c_str());

    if (b.A.numRows() != b.A.numCols())
      throw std::runtime_error("slako: matrix '" + id + "' is not square (" +
                               std::to_string(b.A.numRows()) + "x" +
                               std::to_string(b.A.numCols()) +
                               "): SpMV and BSR assume a square operator");
    return b;
  }
};

}  // namespace

SLAKO_REGISTER(MatrixSourceRegistry, "matrix_market", "MatrixMarket .mtx / .mm",
               [] { return std::unique_ptr<MatrixSource>(new MatrixMarketSource()); })

}  // namespace slako