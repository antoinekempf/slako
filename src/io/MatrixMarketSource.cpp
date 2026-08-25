// SPDX-License-Identifier: BSD-3-Clause
#include <stdexcept>

#include <KokkosSparse_IOUtils.hpp>
#include <slako/io/MatrixBundle.hpp>

namespace slako {
namespace {

// Le lecteur vit dans KokkosSparse::Impl : ce n'est pas une API publique et
// elle peut changer d'une version à l'autre. On l'utilise quand même plutôt
// que de réécrire un parseur MatrixMarket, mais l'appel est confiné à ce
// seul fichier pour qu'une rupture ne touche qu'un point du projet.
//
// Vérifié contre KokkosKernels 5.2.1 :
//   template <typename crsMat_t>
//   crsMat_t KokkosSparse::Impl::read_kokkos_crst_matrix(const char* filename);
class MatrixMarketSource final : public MatrixSource {
 public:
  MatrixBundle load(const std::string& id,
                    const std::map<std::string, std::string>& params) override {
    auto it = params.find("path");
    if (it == params.end())
      throw std::runtime_error("slako: matrice '" + id + "' : paramètre 'path' manquant");

    MatrixBundle b;
    b.id = id;
    // Lu directement en HostSpace : la vérité de référence reste sur l'hôte et
    // le transfert device est facturé à Operator::build, pas au chargement.
    b.A = KokkosSparse::Impl::read_kokkos_crst_matrix<MatrixBundle::host_crs_t>(
        it->second.c_str());

    if (b.A.numRows() != b.A.numCols())
      throw std::runtime_error("slako: matrice '" + id + "' non carrée (" +
                               std::to_string(b.A.numRows()) + "x" +
                               std::to_string(b.A.numCols()) +
                               ") : SpMV et BSR supposent un opérateur carré");
    return b;
  }
};

}  // namespace

SLAKO_REGISTER(MatrixSourceRegistry, "matrix_market", "MatrixMarket .mtx / .mm",
               [] { return std::unique_ptr<MatrixSource>(new MatrixMarketSource()); })

}  // namespace slako