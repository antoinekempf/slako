// SPDX-License-Identifier: BSD-3-Clause
#include <slako/engine/Runner.hpp>

#include <unistd.h>
#include <iostream>
#include <stdexcept>

#include <Kokkos_Core.hpp>

namespace slako {

// Taille du buffer de vidage : 4x le LLC détecté. Une constante en dur
// suffirait sur cette machine mais pas sur les puces à très gros cache, et un
// flush plus petit que le LLC donne l'illusion d'avoir purgé.
std::size_t flush_buffer_bytes() {
  const long llc = sysconf(_SC_LEVEL3_CACHE_SIZE);
  return (llc > 0) ? static_cast<std::size_t>(llc) * 4 : (256u << 20);
}

namespace {

// Vide le dernier niveau de cache entre les répétitions. Sans ça, une matrice
// qui tient dans le LLC affiche une bande passante qu'aucune application ne
// verra jamais, et tout l'intérêt de l'exercice -- fournir un chiffre auquel
// un développeur de bibliothèque peut se fier -- disparaît.
//
// Le buffer est un static local : il doit être libéré avant Kokkos::finalize,
// d'où clear_flush_buffer() appelé par le driver.
Kokkos::View<char*, Kokkos::DefaultExecutionSpace>& flush_buffer() {
  static Kokkos::View<char*, Kokkos::DefaultExecutionSpace> buf("slako::flush",
                                                                flush_buffer_bytes());
  return buf;
}

// Le flush lit et réduit plutôt qu'il n'écrit : sur x86 les écritures dans un
// buffer jamais relu peuvent être compilées en stores non temporels, qui
// contournent le cache sans l'évincer -- le buffer serait parcouru sans rien
// purger. Une réduction dont le résultat est consommé ne peut pas être
// éliminée, et force le remplissage du cache par des lignes inutiles.
void flush_cache() {
  auto& buf = flush_buffer();
  double sink = 0;
  Kokkos::parallel_reduce(
      "slako::flush_cache",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, buf.extent(0)),
      KOKKOS_LAMBDA(const int i, double& acc) { acc += static_cast<double>(buf(i)); },
      sink);
  Kokkos::fence();
  static volatile double keep;
  keep = sink;
}

template <class E>
E parse_axis(const std::map<std::string, std::string>& cfg, const char* key, E fallback) {
  auto it = cfg.find(key);
  if (it == cfg.end()) return fallback;
  E out;
  if (!from_string(it->second, out))
    throw std::runtime_error(std::string("slako: valeur inattendue pour '") + key +
                             "' : " + it->second);
  return out;
}

}  // namespace

void clear_flush_buffer() { flush_buffer() = {}; }

RunContext build_context(const ExperimentSpec& spec, const RunSpec& rs) {
  const ExperimentSpec::MatrixEntry* entry = nullptr;
  for (const auto& m : spec.matrices)
    if (m.id == rs.matrix_id) entry = &m;
  if (!entry) throw std::runtime_error("slako: matrice inconnue : " + rs.matrix_id);

  RunContext ctx;
  ctx.matrix = &load_matrix_cached(entry->id, entry->source, entry->params);
  ctx.format = parse_axis(rs.config, "format", Format::Csr);
  ctx.arith = parse_axis(rs.config, "arith", Arith::Fp64);
  ctx.reorder = parse_axis(rs.config, "reorder", Reorder::Natural);
  ctx.algo = parse_axis(rs.config, "spmv_algorithm", SpmvAlgo::Default);

  auto bs = rs.config.find("block_size");
  ctx.block_size = (bs == rs.config.end()) ? 1 : std::stoi(bs->second);
  return ctx;
}

Runner::Runner(const ExperimentSpec& spec, std::function<void(const RunRecord&)> sink)
    : spec_(spec), sink_(std::move(sink)) {
  on_begin = [](std::size_t i, std::size_t n, const RunSpec& rs) {
    std::cerr << "[slako] " << (i + 1) << '/' << n << "  " << rs.describe() << std::endl;
  };
}

RunRecord Runner::execute_one(const RunSpec& rs, const result_view_t& reference) {
  RunRecord rec;
  rec.experiment = spec_.name;
  rec.run_id = rs.run_id(spec_.name);
  rec.matrix_id = rs.matrix_id;
  rec.kernel = rs.kernel;
  rec.config = rs.config;

  try {
    const RunContext ctx = build_context(spec_, rs);
    auto kernel = KernelRegistry::instance().create(rs.kernel);

    Kokkos::Timer timer;
    kernel->setup(ctx);
    Kokkos::fence();
    rec.setup_time_s = timer.seconds();

    for (int i = 0; i < spec_.measure.warmup; ++i) kernel->warmup();
    Kokkos::fence();

    // Les deux conditions doivent être remplies : `repetitions` garantit la
    // validité statistique, `min_time_s` protège contre un noyau si rapide que
    // la résolution du chronomètre domine. Celle qui contraint, contraint.
    Kokkos::Timer budget;
    int rep = 0;
    while (rep < spec_.measure.repetitions ||
           budget.seconds() < spec_.measure.min_time_s) {
      if (spec_.measure.flush_cache) flush_cache();
      Kokkos::Timer t;
      kernel->run();
      Kokkos::fence();
      rec.samples.add(t.seconds());
      ++rep;
      if (budget.seconds() > spec_.measure.timeout_s) {
        rec.notes["truncated"] = "timeout après " + std::to_string(rep) + " répétitions";
        break;
      }
    }

    rec.cost = kernel->cost();
    rec.matrix_stats = ctx.matrix->stats_map();
    for (const auto& kv : kernel->metadata()) rec.notes[kv.first] = kv.second;

    if (spec_.verify.enabled && reference.size() > 0) {
      rec.verification = compare(kernel->result(), reference);
      rec.verification.passed = rec.verification.rel_2norm <= spec_.verify.rel_2norm_tol;
    }
    rec.ok = true;
  } catch (const std::exception& e) {
    rec.ok = false;
    rec.error = e.what();
  }
  return rec;
}

void Runner::run(const std::vector<RunSpec>& sweep) {
  const auto refs = reference_indices(spec_, sweep);

  std::string current_matrix;
  result_view_t reference;

  for (std::size_t i = 0; i < sweep.size(); ++i) {
    // L'ordre matrice-majeur garantit que la référence n'est construite
    // qu'une fois par matrice.
    if (sweep[i].matrix_id != current_matrix) {
      current_matrix = sweep[i].matrix_id;
      reference = result_view_t();
      auto it = refs.find(current_matrix);
      if (spec_.verify.enabled && it != refs.end() && it->second >= 0) {
        const auto ctx = build_context(spec_, sweep[it->second]);
        auto ref_kernel = KernelRegistry::instance().create(sweep[it->second].kernel);
        ref_kernel->setup(ctx);
        ref_kernel->run();
        Kokkos::fence();
        // Copie profonde : le noyau de référence meurt à la fin du bloc, sa
        // vue serait libérée avec lui.
        reference =
            result_view_t(Kokkos::view_alloc("slako::ref", Kokkos::WithoutInitializing),
                          ref_kernel->result().size());
        Kokkos::deep_copy(reference, ref_kernel->result());
      }
    }

    if (on_begin) on_begin(i, sweep.size(), sweep[i]);
    sink_(execute_one(sweep[i], reference));
  }
}

}  // namespace slako