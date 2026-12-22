// SPDX-License-Identifier: CeCILL-B
#include <slako/format/Operator.hpp>

#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <slako/io/Permutation.hpp>

namespace slako {
namespace {

// Host view of the ground truth -> device view of the target element type. When
// the types already match this is a plain deep_copy; otherwise the narrowing or
// widening happens on the host first (setup, untimed by contract, but counted
// in conversion_time_s).
template <class DeviceView, class HostView>
DeviceView to_device(const char* label, const HostView& src) {
  using T = typename DeviceView::non_const_value_type;
  using SrcT = typename HostView::non_const_value_type;
  DeviceView out(Kokkos::view_alloc(std::string(label), Kokkos::WithoutInitializing),
                 src.extent(0));
  if constexpr (std::is_same_v<T, SrcT>) {
    Kokkos::deep_copy(out, src);
  } else {
    Kokkos::View<T*, Kokkos::HostSpace> tmp(
        Kokkos::view_alloc("slako::convert_tmp", Kokkos::WithoutInitializing),
        src.extent(0));
    for (std::size_t i = 0; i < src.extent(0); ++i) tmp(i) = static_cast<T>(src(i));
    Kokkos::deep_copy(out, tmp);
  }
  return out;
}

// How much memory a padded format may take: 80% of the physical memory, or what
// SLAKO_MAX_STORAGE_BYTES says (a tight value is how the refusal is tested, and a way to
// leave headroom on a shared machine). A padded format on an irregular matrix can ask for
// many times the memory of the matrix -- ELLPACK stores every row at the length of the
// longest -- and a machine that starts swapping is not benchmarking anything.
std::uint64_t storage_limit_bytes() {
  if (const char* v = std::getenv("SLAKO_MAX_STORAGE_BYTES")) {
    try {
      return std::stoull(v);
    } catch (...) {
    }
  }
  const long pages = sysconf(_SC_PHYS_PAGES);
  const long page_size = sysconf(_SC_PAGESIZE);
  if (pages <= 0 || page_size <= 0) return std::numeric_limits<std::uint64_t>::max();
  return static_cast<std::uint64_t>(0.8 * static_cast<double>(pages) *
                                    static_cast<double>(page_size));
}

// Refuses, with the numbers, a padded storage that would not fit.
void check_padded_storage(const char* format, std::int64_t stored, std::int64_t nnz,
                          std::size_t bytes_per_entry, const std::string& hint) {
  const std::uint64_t need = static_cast<std::uint64_t>(stored) * bytes_per_entry;
  const std::uint64_t limit = storage_limit_bytes();
  if (need <= limit) return;
  const double mib = 1.0 / (1024.0 * 1024.0);
  throw std::runtime_error(
      "slako: " + std::string(format) + " storage would need " +
      std::to_string(static_cast<long long>(static_cast<double>(need) * mib)) + " MiB (" +
      std::to_string(stored) + " stored entries for " + std::to_string(nnz) +
      " nonzeros: a fill ratio of " +
      std::to_string(nnz ? static_cast<double>(stored) / static_cast<double>(nnz) : 0.0) +
      "), more than the " +
      std::to_string(static_cast<long long>(static_cast<double>(limit) * mib)) +
      " MiB allowed (80% of the physical memory; SLAKO_MAX_STORAGE_BYTES overrides). " +
      hint);
}

// SELL-C-sigma from the host CSR (after any reordering). See
// OperatorT::sell_t for the layout.
template <class S, class I, class V>
typename OperatorT<S, I, V>::sell_t build_sell(const MatrixBundle::host_crs_t& A, int c,
                                               int sigma) {
  using sell_t = typename OperatorT<S, I, V>::sell_t;
  const std::int64_t n = A.numRows();
  const auto row_map = A.graph.row_map;
  const auto cols = A.graph.entries;
  const auto vals = A.values;
  auto len = [&](std::int64_t i) {
    return static_cast<std::int64_t>(row_map(i + 1) - row_map(i));
  };

  // sigma-sort: inside each window of sigma consecutive rows, longest first
  // (stable, so equal lengths keep their order).
  std::vector<std::int64_t> order(n);
  for (std::int64_t i = 0; i < n; ++i) order[i] = i;
  if (sigma > 1)
    for (std::int64_t w = 0; w < n; w += sigma)
      std::stable_sort(order.begin() + w,
                       order.begin() + std::min<std::int64_t>(w + sigma, n),
                       [&](std::int64_t a, std::int64_t b) { return len(a) > len(b); });

  const std::int64_t ns = (n + c - 1) / c;
  std::vector<std::int64_t> offsets(ns + 1, 0);
  for (std::int64_t s = 0; s < ns; ++s) {
    std::int64_t width = 0;
    for (int r = 0; r < c; ++r) {
      const std::int64_t slot = s * c + r;
      if (slot < n) width = std::max(width, len(order[slot]));
    }
    offsets[s + 1] = offsets[s] + c * width;
  }
  const std::int64_t total = offsets[ns];
  check_padded_storage(
      "SELL", total, static_cast<std::int64_t>(A.nnz()), sizeof(V) + sizeof(I),
      "A larger sigma sorts the rows by length inside bigger windows and "
      "pads less.");
  if (total > static_cast<std::int64_t>(std::numeric_limits<I>::max()))
    throw std::runtime_error("slako: SELL storage (" + std::to_string(total) +
                             " entries with padding) does not fit the index type; use "
                             "index_type int64");

  Kokkos::View<I*, Kokkos::HostSpace> h_off(
      Kokkos::view_alloc(std::string("slako::sell_off_h"), Kokkos::WithoutInitializing),
      ns + 1);
  Kokkos::View<I*, Kokkos::HostSpace> h_ent(
      Kokkos::view_alloc(std::string("slako::sell_ent_h"), Kokkos::WithoutInitializing),
      total);
  Kokkos::View<V*, Kokkos::HostSpace> h_val(
      Kokkos::view_alloc(std::string("slako::sell_val_h"), Kokkos::WithoutInitializing),
      total);
  for (std::int64_t s = 0; s <= ns; ++s) h_off(s) = static_cast<I>(offsets[s]);

  for (std::int64_t s = 0; s < ns; ++s) {
    const std::int64_t base = offsets[s];
    const std::int64_t width = (offsets[s + 1] - base) / c;
    for (int r = 0; r < c; ++r) {
      const std::int64_t slot = s * c + r;
      const std::int64_t row = slot < n ? order[slot] : -1;
      const std::int64_t l = row >= 0 ? len(row) : 0;
      I last_col = 0;
      for (std::int64_t j = 0; j < width; ++j) {
        const std::int64_t idx = base + j * c + r;
        if (j < l) {
          const auto k = row_map(row) + j;
          last_col = static_cast<I>(cols(k));
          h_ent(idx) = last_col;
          h_val(idx) = static_cast<V>(vals(k));
        } else {
          h_ent(idx) = last_col;  // padding: reads the same x entry, adds 0
          h_val(idx) = V{0};
        }
      }
    }
  }

  sell_t out;
  out.num_rows = static_cast<I>(n);
  out.c = c;
  out.sigma = sigma;
  out.num_slices = static_cast<I>(ns);
  out.sell_nnz = static_cast<I>(total);
  auto to_dev = [](const char* label, const auto& host) {
    using T = typename std::remove_reference_t<decltype(host)>::non_const_value_type;
    Kokkos::View<T*, Kokkos::DefaultExecutionSpace> dev(
        Kokkos::view_alloc(std::string(label), Kokkos::WithoutInitializing),
        host.extent(0));
    Kokkos::deep_copy(dev, host);
    return dev;
  };
  out.slice_offsets = to_dev("slako::sell_offsets", h_off);
  out.entries = to_dev("slako::sell_entries", h_ent);
  out.values = to_dev("slako::sell_values", h_val);

  if (sigma > 1) {
    Kokkos::View<I*, Kokkos::HostSpace> h_row(
        Kokkos::view_alloc(std::string("slako::sell_row_h"), Kokkos::WithoutInitializing),
        n);
    for (std::int64_t i = 0; i < n; ++i) h_row(i) = static_cast<I>(order[i]);
    out.row_of_slot = to_dev("slako::sell_row_of_slot", h_row);
  }
  return out;
}

// ELLPACK from the host CSR (after any reordering), in KokkosKernels' SellMatrix
// with a single slice. `width` receives the longest row.
template <class S, class I, class V>
typename OperatorT<S, I, V>::ell_t build_ell(const MatrixBundle::host_crs_t& A,
                                             std::int64_t nnz, I& width) {
  using ell_t = typename OperatorT<S, I, V>::ell_t;
  const std::int64_t n = A.numRows();
  const auto row_map = A.graph.row_map;
  const auto cols = A.graph.entries;
  const auto vals = A.values;

  std::int64_t w = 0;
  for (std::int64_t i = 0; i < n; ++i)
    w = std::max<std::int64_t>(w, row_map(i + 1) - row_map(i));
  const std::int64_t total = n * w;
  check_padded_storage(
      "ELLPACK", total, nnz, sizeof(V) + sizeof(I),
      "ELLPACK pads every row to the longest one (" + std::to_string(w) +
          " entries here): on a matrix this irregular use sell, which pads "
          "per slice.");
  if (total > static_cast<std::int64_t>(std::numeric_limits<I>::max()))
    throw std::runtime_error("slako: ELLPACK storage (" + std::to_string(total) +
                             " entries with padding) does not fit the index type; use "
                             "index_type int64");
  width = static_cast<I>(w);

  typename ell_t::offsets_type offsets(
      Kokkos::view_alloc(std::string("slako::ell_offsets"), Kokkos::WithoutInitializing),
      2);
  typename ell_t::entries_type entries(
      Kokkos::view_alloc(std::string("slako::ell_entries"), Kokkos::WithoutInitializing),
      total);
  typename ell_t::values_type values(
      Kokkos::view_alloc(std::string("slako::ell_values"), Kokkos::WithoutInitializing),
      total);

  // Built on the host, then copied: -1 and 0 pad every row up to the width.
  Kokkos::View<I*, Kokkos::HostSpace> h_off(
      Kokkos::view_alloc(std::string("slako::ell_off_h"), Kokkos::WithoutInitializing),
      2);
  Kokkos::View<I*, Kokkos::HostSpace> h_ent(
      Kokkos::view_alloc(std::string("slako::ell_ent_h"), Kokkos::WithoutInitializing),
      total);
  Kokkos::View<V*, Kokkos::HostSpace> h_val(
      Kokkos::view_alloc(std::string("slako::ell_val_h"), Kokkos::WithoutInitializing),
      total);
  h_off(0) = 0;
  h_off(1) = static_cast<I>(total);
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int64_t len = row_map(i + 1) - row_map(i);
    for (std::int64_t j = 0; j < w; ++j) {
      const std::int64_t idx = i + j * n;
      if (j < len) {
        h_ent(idx) = static_cast<I>(cols(row_map(i) + j));
        h_val(idx) = static_cast<V>(vals(row_map(i) + j));
      } else {
        h_ent(idx) = static_cast<I>(-1);
        h_val(idx) = V{0};
      }
    }
  }
  Kokkos::deep_copy(offsets, h_off);
  Kokkos::deep_copy(entries, h_ent);
  Kokkos::deep_copy(values, h_val);
  return ell_t(static_cast<I>(n), static_cast<I>(A.numCols()), static_cast<I>(nnz),
               static_cast<I>(total), static_cast<I>(n), offsets, entries, values);
}

// Block ELLPACK from the host CSR (after any reordering). See OperatorT::bell_t for the
// layout. `stored` receives the number of values stored, padding included.
template <class S, class I, class V>
typename OperatorT<S, I, V>::bell_t build_bell(const MatrixBundle::host_crs_t& A,
                                               std::int64_t nnz, int b, double& stored) {
  const std::int64_t n = A.numRows();
  const std::int64_t nb = n / b;
  const auto row_map = A.graph.row_map;
  const auto cols = A.graph.entries;
  const auto vals = A.values;

  // The distinct block columns of a block row, ascending.
  auto block_cols = [&](std::int64_t ib, std::vector<std::int64_t>& out) {
    out.clear();
    for (std::int64_t k = row_map(ib * b); k < row_map((ib + 1) * b); ++k)
      out.push_back(cols(k) / b);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
  };

  std::vector<std::int64_t> bc;
  std::int64_t w = 0;
  for (std::int64_t ib = 0; ib < nb; ++ib) {
    block_cols(ib, bc);
    w = std::max<std::int64_t>(w, static_cast<std::int64_t>(bc.size()));
  }
  const std::int64_t total = n * w * b;
  check_padded_storage("block ELLPACK", total, nnz, sizeof(V),
                       "Every block row is padded to the longest one (" +
                           std::to_string(w) + " blocks here): use bsr.");
  if (total > static_cast<std::int64_t>(std::numeric_limits<I>::max()))
    throw std::runtime_error("slako: block ELLPACK storage (" + std::to_string(total) +
                             " values with padding) does not fit the index type; use "
                             "index_type int64");

  Kokkos::View<I*, Kokkos::HostSpace> h_ent(
      Kokkos::view_alloc(std::string("slako::bell_ent_h"), Kokkos::WithoutInitializing),
      nb * w);
  Kokkos::View<V*, Kokkos::HostSpace> h_val(std::string("slako::bell_val_h"), total);
  for (std::int64_t ib = 0; ib < nb; ++ib) {
    block_cols(ib, bc);
    for (std::int64_t k = 0; k < w; ++k) {
      const std::int64_t col =
          bc.empty() ? 0 : bc[std::min<std::size_t>(k, bc.size() - 1)];
      h_ent(ib + k * nb) = static_cast<I>(col);
    }
    for (std::int64_t r = ib * b; r < (ib + 1) * b; ++r)
      for (std::int64_t p = row_map(r); p < row_map(r + 1); ++p) {
        const std::int64_t k =
            std::lower_bound(bc.begin(), bc.end(), std::int64_t(cols(p) / b)) -
            bc.begin();
        h_val(r + (k * b + cols(p) % b) * n) += static_cast<V>(vals(p));
      }
  }

  typename OperatorT<S, I, V>::bell_t out;
  out.num_rows = static_cast<I>(n);
  out.num_block_rows = static_cast<I>(nb);
  out.block = b;
  out.width = static_cast<I>(w);
  using exec_space = Kokkos::DefaultExecutionSpace;
  out.entries = Kokkos::View<I*, exec_space>(
      Kokkos::view_alloc(std::string("slako::bell_entries"), Kokkos::WithoutInitializing),
      h_ent.extent(0));
  out.values = Kokkos::View<V*, exec_space>(
      Kokkos::view_alloc(std::string("slako::bell_values"), Kokkos::WithoutInitializing),
      h_val.extent(0));
  Kokkos::deep_copy(out.entries, h_ent);
  Kokkos::deep_copy(out.values, h_val);
  stored = static_cast<double>(total);
  return out;
}

}  // namespace

template <class S, class I, class V>
I OperatorT<S, I, V>::num_rows() const {
  switch (format_) {
    case Format::Csr:
      return csr_.numRows();
    case Format::Bsr:
      return bsr_.numRows() * block_size_;
    case Format::Ell:
      return ell_.num_rows;
    case Format::Bell:
      return bell_.num_rows;
    default:
      return sell_.num_rows;
  }
}

template <class S, class I, class V>
I OperatorT<S, I, V>::num_cols() const {
  switch (format_) {
    case Format::Csr:
      return csr_.numCols();
    case Format::Bsr:
      return bsr_.numCols() * block_size_;
    case Format::Ell:
      return ell_.num_cols;
    default:
      return static_cast<I>(num_cols_);
  }
}

template <class S, class I, class V>
OperatorT<S, I, V> OperatorT<S, I, V>::build(const MatrixBundle& m, Format f,
                                             int block_size, Reorder reorder,
                                             std::uint64_t reorder_seed,
                                             SellParams sell) {
  // Validated up front, before any heavy work, so the message names the
  // offending configuration rather than a failure deep inside KokkosKernels.
  if ((f == Format::Csr || f == Format::Sell || f == Format::Ell) && block_size != 1)
    throw std::runtime_error("slako: " + to_string(f) + " requires block_size=1 (got " +
                             std::to_string(block_size) + ")");
  if (f == Format::Sell) {
    if (sell.c < 1 || sell.c > kSellMaxC)
      throw std::runtime_error("slako: sell_c must be between 1 and " +
                               std::to_string(kSellMaxC) + " (got " +
                               std::to_string(sell.c) + ")");
    if (sell.sigma < 1)
      throw std::runtime_error("slako: sell_sigma must be >= 1 (got " +
                               std::to_string(sell.sigma) + ")");
  }
  if ((f == Format::Bsr || f == Format::Bell) &&
      (block_size <= 0 || m.rows % block_size != 0))
    throw std::runtime_error("slako: block_size=" + std::to_string(block_size) +
                             " does not divide the row count (" + std::to_string(m.rows) +
                             ")");

  OperatorT op;
  op.format_ = f;
  op.block_size_ = block_size;
  op.reorder_ = reorder;
  op.reorder_seed_ = reorder_seed;

  Kokkos::Timer timer;

  // Natural order: the bundle's matrix as is. Otherwise its symmetric
  // permutation P A P^T, computed on the host (the ordering algorithm is sequential in
  // KokkosKernels) and timed on its own as reorder_time_s.
  //
  // The ordering is computed on the graph of BLOCKS (one vertex per block row,
  // block_size scalar rows each) and expanded to rows, so every block moves
  // whole and stays dense and aligned: fill_ratio is the same as in natural
  // order. For CSR, block_size is 1 and this is the ordinary scalar graph.
  MatrixBundle::host_crs_t reordered;
  const MatrixBundle::host_crs_t* src = &m.A;
  if (reorder != Reorder::Natural) {
    Kokkos::Timer reorder_timer;
    perm_t perm;
    switch (reorder) {
      case Reorder::Rcm:
        perm = rcm_permutation(m.A, block_size);
        break;
      case Reorder::Random:
        perm = random_permutation(m.A, block_size, reorder_seed);
        break;
      case Reorder::Degree:
        perm = degree_permutation(m.A, block_size);
        break;
      default:
        throw std::runtime_error("slako: unhandled reorder");
    }
    reordered = permute_symmetric(m.A, perm);
    src = &reordered;
    op.reordered_bandwidth_ = profile_bandwidth(reordered);

    op.new_of_old_ = Kokkos::View<ordinal_t*, exec_space>(
        Kokkos::view_alloc("slako::new_of_old", Kokkos::WithoutInitializing),
        perm.extent(0));
    Kokkos::deep_copy(op.new_of_old_, perm);
    Kokkos::fence();
    op.reorder_time_s_ = reorder_timer.seconds();
  }

  if (f == Format::Bell) {
    op.num_cols_ = m.cols;
    op.bell_ = build_bell<S, I, V>(*src, m.nnz, block_size, op.stored_values_);
    op.fill_ratio_ = m.nnz ? op.stored_values_ / static_cast<double>(m.nnz) : 1.0;
    Kokkos::fence();
    op.conversion_time_s_ = timer.seconds();
    return op;
  }

  if (f == Format::Ell) {
    op.ell_ = build_ell<S, I, V>(*src, m.nnz, op.ell_width_);
    op.stored_values_ = static_cast<double>(op.ell_.sell_nnz);
    op.fill_ratio_ = m.nnz ? op.stored_values_ / static_cast<double>(m.nnz) : 1.0;
    Kokkos::fence();
    op.conversion_time_s_ = timer.seconds();
    return op;
  }

  if (f == Format::Sell) {
    op.num_cols_ = m.cols;
    op.sell_ = build_sell<S, I, V>(*src, sell.c, sell.sigma);
    op.stored_values_ = static_cast<double>(op.sell_.sell_nnz);
    op.fill_ratio_ = m.nnz ? op.stored_values_ / static_cast<double>(m.nnz) : 1.0;
    Kokkos::fence();
    op.conversion_time_s_ = timer.seconds();
    return op;
  }

  // Host to device copy, converting values and indices to this operator's
  // widths. The device CrsMatrix is built from device views; the copy is
  // explicit so the transfer sits in the timed setup phase rather than hidden
  // inside a constructor.
  const auto rowmap = to_device<typename crs_t::row_map_type::non_const_type>(
      "rowmap", src->graph.row_map);
  const auto entries = to_device<typename crs_t::index_type::non_const_type>(
      "entries", src->graph.entries);
  const auto values =
      to_device<typename crs_t::values_type::non_const_type>("values", src->values);

  crs_t device_csr("slako::A_csr", m.rows, m.cols, m.nnz, values, rowmap, entries);

  if (f == Format::Csr) {
    op.csr_ = device_csr;
    op.stored_values_ = static_cast<double>(m.nnz);
    op.fill_ratio_ = 1.0;
  } else {
    // The KokkosKernels BSR conversion starts from a CrsMatrix, so BSR goes
    // through the device CSR above. The cost of that detour is counted in
    // conversion_time_s, so it is visible rather than concealed.
    op.bsr_ = bsr_t(device_csr, block_size);

    // BsrMatrix::nnz() counts BLOCKS, not stored scalars. Traffic is computed
    // on scalars -- blocks * b^2, structural zeros included -- since that is
    // what crosses the bus regardless of which entries happen to be zero.
    const double b = static_cast<double>(block_size);
    op.stored_values_ = static_cast<double>(op.bsr_.nnz()) * b * b;
    op.fill_ratio_ = m.nnz ? op.stored_values_ / static_cast<double>(m.nnz) : 1.0;
  }

  Kokkos::fence();
  op.conversion_time_s_ = timer.seconds();
  return op;
}

template <class S, class I, class V>
void OperatorT<S, I, V>::to_permuted(const vec_t& x_nat, const vec_t& x_perm) const {
  const auto p = new_of_old_;
  Kokkos::parallel_for(
      "slako::to_permuted", Kokkos::RangePolicy<exec_space>(0, x_nat.extent(0)),
      KOKKOS_LAMBDA(const ordinal_t i) { x_perm(p(i)) = x_nat(i); });
  Kokkos::fence();
}

template <class S, class I, class V>
void OperatorT<S, I, V>::from_permuted(const vec_t& y_perm, const vec_t& y_nat) const {
  const auto p = new_of_old_;
  Kokkos::parallel_for(
      "slako::from_permuted", Kokkos::RangePolicy<exec_space>(0, y_nat.extent(0)),
      KOKKOS_LAMBDA(const ordinal_t i) { y_nat(i) = y_perm(p(i)); });
  Kokkos::fence();
}

template <class S, class I, class V>
std::map<std::string, std::string> OperatorT<S, I, V>::reorder_metadata() const {
  if (reorder_ == Reorder::Natural) return {};
  std::map<std::string, std::string> md = {
      {"reorder_time_s", std::to_string(reorder_time_s_)},
      {"profile_bandwidth_reordered", std::to_string(reordered_bandwidth_)}};
  if (reorder_ == Reorder::Random) md["reorder_seed"] = std::to_string(reorder_seed_);
  return md;
}

template <class S, class I, class V>
Cost OperatorT<S, I, V>::spmv_cost(const MatrixBundle& m, int num_vectors) const {
  const double nv = static_cast<double>(num_vectors);
  const double nnz_useful = static_cast<double>(m.nnz);
  const double rows = static_cast<double>(m.rows);
  const double cols = static_cast<double>(m.cols);
  // Widths of THIS operator, not of the host ground truth: fp32 or 64-bit
  // indices change the traffic, and that is what the model must show.
  const double sv = sizeof(S);  // a vector entry (x, y)
  const double sa = sizeof(V);  // a matrix value: smaller than sv in mixed precision
  const double si = sizeof(I);  // column index
  const double so = sizeof(I);  // row offset

  Cost c;
  // USEFUL work, identical for CSR and BSR on the same matrix: a BSR run that
  // pads its blocks with structural zeros is therefore penalised, never
  // credited for arithmetic on zeros.
  c.flops = 2.0 * nnz_useful * nv;

  if (format_ == Format::Ell) {
    // One slice: every stored entry is read, padding included, plus the two
    // offsets, and x either once or once per stored entry.
    c.bytes_min = stored_values_ * (sa + si) + 2 * so + nv * (rows * sv + cols * sv);
    c.bytes_max =
        stored_values_ * (sa + si) + 2 * so + nv * (stored_values_ * sv + rows * sv);
  } else if (format_ == Format::Bell) {
    // One column index per block, no offsets; padding blocks are read like the others.
    const double b = static_cast<double>(block_size_);
    const double blocks = stored_values_ / (b * b);
    c.bytes_min = stored_values_ * sa + blocks * si + nv * (rows * sv + cols * sv);
    c.bytes_max = stored_values_ * sa + blocks * si + nv * (rows * sv + blocks * b * sv);
  } else if (format_ == Format::Sell) {
    // Padding is real traffic: every stored entry is read, zeros included. The
    // slice offsets are per slice, and the row permutation (only when sigma
    // sorts) is read once per row to place y.
    const double slices = static_cast<double>(sell_.num_slices);
    const double perm = sell_.sigma > 1 ? rows * si : 0.0;
    c.bytes_min = stored_values_ * (sa + si) + (slices + 1) * so + perm +
                  nv * (rows * sv + cols * sv);
    c.bytes_max = stored_values_ * (sa + si) + (slices + 1) * so + perm +
                  nv * (stored_values_ * sv + rows * sv);
  } else if (format_ == Format::Csr) {
    // Compulsory traffic: values + column indices + rowmap + writing y + one
    // full read of x (perfect reuse).
    c.bytes_min =
        stored_values_ * (sa + si) + (rows + 1) * so + nv * (rows * sv + cols * sv);
    // Worst case: one read of x per nonzero, no reuse at all.
    c.bytes_max = stored_values_ * (sa + si) + (rows + 1) * so +
                  nv * (stored_values_ * sv + rows * sv);
  } else {
    const double b = static_cast<double>(block_size_);
    const double blocks = stored_values_ / (b * b);
    const double block_rows = rows / b;
    // BSR: one column index and one rowmap entry per BLOCK, not per nonzero.
    // That is precisely the metadata saving the format brings, and it must
    // appear in the model or the bandwidth comparison becomes meaningless.
    c.bytes_min = stored_values_ * sa + blocks * si + (block_rows + 1) * so +
                  nv * (rows * sv + cols * sv);
    // Worst case: x reloaded per block, i.e. b values per block. Note that
    // this bound converges toward bytes_min as b grows, because a wide block
    // mechanically reuses x -- that is the expected behaviour, not a bug.
    c.bytes_max = stored_values_ * sa + blocks * si + (block_rows + 1) * so +
                  nv * (rows * sv + blocks * b * sv);
  }
  return c;
}

template class OperatorT<double, std::int32_t>;
template class OperatorT<float, std::int32_t>;
template class OperatorT<double, std::int64_t>;
template class OperatorT<float, std::int64_t>;
template class OperatorT<double, std::int32_t, float>;
template class OperatorT<double, std::int64_t, float>;

}  // namespace slako