// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace slako {

template <class Base, class... Args>
class Registry {
 public:
  using creator_t = std::function<std::unique_ptr<Base>(Args...)>;

  static Registry& instance() {
    static Registry r;
    return r;
  }

  bool add(std::string key, std::string description, creator_t c) {
    entries_.emplace(std::move(key), Entry{std::move(description), std::move(c)});
    return true;
  }

  std::unique_ptr<Base> create(const std::string& key, Args... args) const {
    auto it = entries_.find(key);
    if (it == entries_.end())
      throw std::runtime_error("slako: '" + key + "' non enregistré. " + available());
    return it->second.creator(args...);
  }

  bool has(const std::string& key) const { return entries_.count(key) > 0; }

  std::vector<std::string> keys() const {
    std::vector<std::string> k;
    for (const auto& e : entries_) k.push_back(e.first);
    return k;
  }

  std::string available() const {
    std::string s = "Disponibles : ";
    for (const auto& e : entries_) s += e.first + " (" + e.second.description + ") ";
    return s;
  }

 private:
  struct Entry {
    std::string description;
    creator_t creator;
  };
  std::map<std::string, Entry> entries_;
};

}  // namespace slako

#define SLAKO_CONCAT_(a, b) a##b
#define SLAKO_CONCAT(a, b) SLAKO_CONCAT_(a, b)
#define SLAKO_REGISTER(REGISTRY_T, KEY, DESC, LAMBDA)                                   \
  namespace {                                                                           \
  const bool SLAKO_CONCAT(slako_reg_, __LINE__) = REGISTRY_T::instance().add(KEY, DESC, \
                                                                             LAMBDA);   \
  }
