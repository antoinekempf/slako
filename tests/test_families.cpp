// SPDX-License-Identifier: CeCILL-B
// The generated matrix families: stencil, rmat, block_random. Their structure is what is
// reproduced, so that is what is checked, and then that every format copes with it.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <slako/core/Types.hpp>
#include <slako/format/Operator.hpp>
#include <slako/io/MatrixBundle.hpp>
#include <slako/kernels/Kernel.hpp>

namespace {

using Params = std::map<std::string, std::string>;
using slako::Format;

const slako::MatrixBundle& make(const std::string& id, const std::string& source,
                                const Params& p) {
  return slako::load_matrix_cached(id, source, p);
}

bool rejects(const std::string& source, const Params& p) {
  try {
    slako::load_matrix_cached("bad_" + source + std::to_string(p.size()), source, p);
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

// (row, col) -> value, for symmetry and duplicate checks.
std::map<std::pair<int, int>, double> entries_of(const slako::MatrixBundle& m) {
  std::map<std::pair<int, int>, double> out;
  for (int i = 0; i < m.rows; ++i)
    for (auto k = m.A.graph.row_map(i); k < m.A.graph.row_map(i + 1); ++k)
      out[{i, m.A.graph.entries(k)}] = m.A.values(k);
  return out;
}

bool sorted_distinct_rows(const slako::MatrixBundle& m) {
  for (int i = 0; i < m.rows; ++i)
    for (auto k = m.A.graph.row_map(i) + 1; k < m.A.graph.row_map(i + 1); ++k)
      if (m.A.graph.entries(k - 1) >= m.A.graph.entries(k)) return false;
  return true;
}

bool symmetric(const slako::MatrixBundle& m) {
  const auto e = entries_of(m);
  for (const auto& kv : e) {
    const auto t = e.find({kv.first.second, kv.first.first});
    if (t == e.end() || t->second != kv.second) return false;
  }
  return true;
}

int row_length(const slako::MatrixBundle& m, int i) {
  return static_cast<int>(m.A.graph.row_map(i + 1) - m.A.graph.row_map(i));
}

std::unique_ptr<slako::Kernel> run_point(const char* name, const slako::RunContext& ctx) {
  auto k = slako::KernelRegistry::instance().create(name);
  k->setup(ctx);
  k->run();
  Kokkos::fence();
  return k;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // --- stencil ------------------------------------------------------------
    // 3D face stencil on 4 x 3 x 2: each node and its axis neighbours. Edges between
    // neighbours: 3*3*2 + 4*2*2 + 4*3*1 = 46, each in two rows: 24 + 92.
    const auto& face = make("face", "stencil", {{"nx", "4"}, {"ny", "3"}, {"nz", "2"}});
    assert(face.rows == 24 && face.nnz == 24 + 2 * 46);
    assert(sorted_distinct_rows(face) && symmetric(face));
    // box: pairs (i, i') of a line with |i - i'| <= 1 number 3n - 2: 10 * 7 * 4.
    const auto& box = make("box", "stencil",
                           {{"nx", "4"}, {"ny", "3"}, {"nz", "2"}, {"stencil", "box"}});
    assert(box.nnz == 10 * 7 * 4);
    assert(sorted_distinct_rows(box) && symmetric(box));
    // 2D and 1D: the same generator with the extra sizes left at 1.
    const auto& flat = make("flat", "stencil", {{"nx", "5"}, {"ny", "4"}});
    assert(flat.rows == 20 && flat.nnz == 20 + 2 * (4 * 4 + 5 * 3));
    const auto& line = make("line", "stencil", {{"nx", "6"}});
    assert(line.rows == 6 && line.nnz == 6 + 2 * 5);
    // The most regular structure there is: interior rows all alike.
    const auto& big =
        make("big_face", "stencil", {{"nx", "8"}, {"ny", "8"}, {"nz", "8"}});
    assert(big.nnz_per_row_max == 7 && big.nnz_per_row_min == 4);  // corners have 4
    int seven = 0;
    for (int i = 0; i < big.rows; ++i) seven += row_length(big, i) == 7;
    assert(seven == 6 * 6 * 6);
    // Values: a Laplacian with Dirichlet boundaries, the same diagonal everywhere.
    assert(big.A.values(big.A.graph.row_map(0)) ==
           6.0);  // row 0 starts with its diagonal
    assert(rejects("stencil", {{"nx", "0"}}));
    assert(rejects("stencil", {{"ny", "3"}}));  // nx is required
    assert(rejects("stencil", {{"nx", "3"}, {"stencil", "star"}}));

    // --- rmat ---------------------------------------------------------------
    const Params rp = {{"scale", "12"}, {"edge_factor", "8"}, {"seed", "5"}};
    const auto& g = make("rmat", "rmat", rp);
    assert(g.rows == 4096 && g.nnz > 0 && g.nnz <= 2 * 8 * 4096);
    assert(sorted_distinct_rows(g) && symmetric(g));  // merged repeats, undirected
    for (int i = 0; i < g.rows; ++i)
      for (auto k = g.A.graph.row_map(i); k < g.A.graph.row_map(i + 1); ++k)
        assert(g.A.graph.entries(k) != i);  // no self-loops
    // Power law: a few rows hold a great deal, and some hold nothing.
    assert(g.nnz_per_row_max > 8 * g.nnz_per_row_mean);
    assert(g.nnz_per_row_min == 0);
    // Reproducible, and the seed matters.
    const auto& same = make("rmat_same", "rmat", rp);
    assert(entries_of(g) == entries_of(same));
    Params other = rp;
    other["seed"] = "6";
    assert(entries_of(g) != entries_of(make("rmat_other", "rmat", other)));
    // Scrambling spreads the hubs over the rows; without it they sit in the first rows.
    Params unscrambled = rp;
    unscrambled["scramble"] = "false";
    const auto& u = make("rmat_u", "rmat", unscrambled);
    long first = 0, all = 0;
    for (int i = 0; i < u.rows; ++i) {
      all += row_length(u, i);
      if (i < u.rows / 16) first += row_length(u, i);
    }
    assert(first >
           all / 4);  // a sixteenth of the rows holds more than a quarter of the entries
    long first_s = 0, all_s = 0;
    for (int i = 0; i < g.rows; ++i) {
      all_s += row_length(g, i);
      if (i < g.rows / 16) first_s += row_length(g, i);
    }
    assert(first_s < all_s / 8);  // scrambled: about a sixteenth
    // Directed, if asked.
    Params directed = rp;
    directed["symmetric"] = "false";
    assert(!symmetric(make("rmat_dir", "rmat", directed)));
    assert(rejects("rmat", {{"scale", "0"}}));
    assert(rejects("rmat", {{"scale", "27"}}));
    assert(rejects("rmat", {{"scale", "8"}, {"a", "0.6"}, {"b", "0.3"}, {"c", "0.2"}}));
    assert(rejects("rmat", {{"edge_factor", "8"}}));  // scale is required
    assert(rejects("rmat", {{"scale", "x"}}));

    // --- block_random -------------------------------------------------------
    const Params bp = {{"nb", "300"}, {"b", "4"}, {"k", "3"}, {"seed", "2"}};
    const auto& bk = make("blocks", "block_random", bp);
    assert(bk.rows == 1200 && bk.nnz % 16 == 0);
    assert(sorted_distinct_rows(bk) && symmetric(bk));
    // Dense blocks, aligned: every row of a block row has the same columns, in runs of b.
    for (int I = 0; I < 300; ++I)
      for (int r = 1; r < 4; ++r) {
        assert(row_length(bk, I * 4 + r) == row_length(bk, I * 4));
        for (auto k = 0; k < row_length(bk, I * 4); ++k)
          assert(bk.A.graph.entries(bk.A.graph.row_map(I * 4 + r) + k) ==
                 bk.A.graph.entries(bk.A.graph.row_map(I * 4) + k));
      }
    for (int i = 0; i < bk.rows; ++i) assert(row_length(bk, i) % 4 == 0);
    assert(entries_of(bk) == entries_of(make("blocks_same", "block_random", bp)));
    Params bother = bp;
    bother["seed"] = "3";
    assert(entries_of(bk) != entries_of(make("blocks_other", "block_random", bother)));
    // BSR at the block size stores exactly what there is, and at a divisor too.
    for (int bs : {4, 2, 1}) {
      const auto op = slako::Operator::build(bk, Format::Bsr, bs);
      assert(std::abs(op.fill_ratio() - 1.0) < 1e-12);
    }
    assert(rejects("block_random", {{"nb", "0"}, {"b", "4"}}));
    assert(rejects("block_random", {{"nb", "10"}}));  // b is required

    // --- every format copes -------------------------------------------------
    // The irregular one is the demanding case: empty rows, enormous rows.
    for (const auto* mat : {&g, &big, &bk}) {
      slako::RunContext base;
      base.matrix = mat;
      const auto ref_y = run_point("spmv", base)->result();
      for (const auto fmt : {Format::Ell, Format::Sell}) {
        slako::RunContext ctx = base;
        ctx.format = fmt;
        for (const int sigma : {1, 256}) {
          ctx.sell_sigma = sigma;
          for (const char* kernel : {"spmv", "spmv_sell", "spmv_sell_simd"}) {
            const bool sell_kernel = std::string(kernel) != "spmv";
            if (sell_kernel != (fmt == Format::Sell)) continue;
            if (fmt == Format::Ell && sigma != 1) continue;
            const auto v = slako::compare(run_point(kernel, ctx)->result(), ref_y);
            assert(v.performed && v.rel_2norm < 1e-12);
          }
        }
      }
    }
    // Their padding says what each family is: ELLPACK pads the power-law graph to the
    // longest row and the grid hardly at all.
    const auto ell_graph = slako::Operator::build(g, Format::Ell, 1);
    const auto ell_grid = slako::Operator::build(big, Format::Ell, 1);
    assert(ell_graph.fill_ratio() > 10.0);
    assert(ell_grid.fill_ratio() < 1.5);
    // A padded format that would not fit is refused with the numbers, not attempted:
    // ELLPACK on a power-law graph can ask for many times the matrix, and a machine that
    // swaps measures nothing. The limit is the environment's to tighten.
    {
      setenv("SLAKO_MAX_STORAGE_BYTES", "1000000", 1);
      bool refused = false;
      std::string why;
      try {
        slako::Operator::build(g, Format::Ell, 1);
      } catch (const std::exception& e) {
        refused = true;
        why = e.what();
      }
      assert(refused);
      assert(why.find("fill ratio") != std::string::npos &&
             why.find("use sell") != std::string::npos);
      assert(why.find("SLAKO_MAX_STORAGE_BYTES") != std::string::npos);
      // ...for SELL too, with a hint toward sorting; CSR is not padded and is not
      // refused.
      bool sell_refused = false;
      try {
        slako::Operator::build(g, Format::Sell, 1, slako::Reorder::Natural, 1,
                               slako::SellParams{8, 1});
      } catch (const std::exception& e) {
        sell_refused = std::string(e.what()).find("larger sigma") != std::string::npos;
      }
      assert(sell_refused);
      assert(slako::Operator::build(g, Format::Csr, 1).num_rows() == g.rows);
      unsetenv("SLAKO_MAX_STORAGE_BYTES");
      // Back to the default limit (80% of memory): the same build is fine.
      assert(slako::Operator::build(g, Format::Ell, 1).fill_ratio() > 10.0);
    }

    // ...and sorting inside the slices is what saves SELL on the graph.
    const auto sell_plain = slako::Operator::build(
        g, Format::Sell, 1, slako::Reorder::Natural, 1, slako::SellParams{8, 1});
    const auto sell_sorted = slako::Operator::build(
        g, Format::Sell, 1, slako::Reorder::Natural, 1, slako::SellParams{8, 4096});
    assert(sell_sorted.fill_ratio() < sell_plain.fill_ratio());
    assert(sell_sorted.fill_ratio() < ell_graph.fill_ratio() / 5.0);
  }
  slako::clear_matrix_cache();
  std::cout << "families: ok\n";
  return 0;
}
