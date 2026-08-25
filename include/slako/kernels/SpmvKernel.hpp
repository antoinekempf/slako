// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <memory>

#include <KokkosSparse_spmv.hpp>

#include <slako/format/Operator.hpp>
#include <slako/kernels/Kernel.hpp>

namespace slako {

// y <- A*x, implémentation de référence du contrat Kernel.
//
// Noter à quel point il y a peu de code ici : KokkosSparse::spmv dispatche sur
// le type de matrice, donc les chemins CSR et BSR partagent un seul corps. Le
// travail du framework est le protocole de mesure autour de l'appel, pas
// l'appel lui-même.
class SpmvKernel final : public Kernel {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using vec_t = Kokkos::View<scalar_t*, exec_space>;

  std::string name() const override { return "spmv"; }

  void setup(const RunContext&) override;
  void run() override;
  Cost cost() const override { return cost_; }
  result_view_t result() const override { return y_; }
  std::map<std::string, std::string> metadata() const override;

 private:
  RunContext ctx_;
  Operator   op_;
  vec_t      x_, y_;
  Cost       cost_;

  // Les handles mettent en cache le setup TPL et portent le choix
  // d'algorithme. Ils sont construits dans setup() : en créer un dans run()
  // placerait la construction du handle dans la zone chronométrée -- bug de
  // benchmark classique et très trompeur. Un handle par type de matrice,
  // leurs paramètres template différant.
  std::unique_ptr<KokkosSparse::SPMVHandle<exec_space, Operator::crs_t, vec_t, vec_t>> h_csr_;
  std::unique_ptr<KokkosSparse::SPMVHandle<exec_space, Operator::bsr_t, vec_t, vec_t>> h_bsr_;
};

}  // namespace slako