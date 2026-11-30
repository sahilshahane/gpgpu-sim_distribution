#ifndef CACHE_LINE_COUNTER_H
#define CACHE_LINE_COUNTER_H

#include <cassert>
#include <climits>
#include <cstddef>
#include <cstdio>
#include <unordered_map>
#include <vector>

#include "../abstract_hardware_model.h"

// Tracks a saturating counter per cache line, identified by (set index, tag).
// In GPGPU-Sim, cache_config::tag() returns the full block address, so the tag
// alone uniquely identifies a line; lines are keyed by tag using
// std::hash<new_addr_type>. The set index is stored alongside the count only
// to assert that assumption (a tag must always map to the same set).
// Counters live in [0, max_value]; a line with no entry has an implicit
// counter of 0. Used e.g. by AFM-style migration (3-bit counter: +1 on remote
// access, -2 on local access, migrate when it saturates).
class cache_line_counter {
 public:
  explicit cache_line_counter(unsigned max_value = 7) {
    assert(max_value >= 1 && "saturating counter needs max_value >= 1");
    assert(max_value <= (unsigned)INT_MAX && "max_value must fit in int");
    m_max_value = max_value;
    m_update_hist.assign(max_value + 1, 0);
    m_removed_hist.assign(max_value + 1, 0);
  }

  // Add delta (may be negative), saturating at [0, max_value].
  // Returns the new counter value. An entry that drops to 0 is removed.
  // Arithmetic is done in signed 64-bit so 0 + (-1) clamps to 0 instead of
  // wrapping to UINT_MAX.
  unsigned update(unsigned set_index, new_addr_type tag, int delta) {
    auto it = m_counters.find(tag);
    long long v = 0;
    if (it != m_counters.end()) {
      check_entry(it->second, set_index);
      v = it->second.count;
    }
    v += delta;
    if (v < 0) v = 0;
    if (v > (long long)m_max_value) v = m_max_value;
    assert(v >= 0 && v <= (long long)m_max_value);
    assert(m_update_hist.size() == m_max_value + 1);
    m_update_hist[v]++;

    if (v == 0) {
      if (it != m_counters.end()) m_counters.erase(it);
    } else if (it == m_counters.end()) {
      m_counters.emplace(tag, entry_t{(unsigned)v, set_index});
    } else {
      it->second.count = (unsigned)v;
    }
    return (unsigned)v;
  }

  unsigned increment(unsigned set_index, new_addr_type tag,
                     unsigned amount = 1) {
    assert(amount <= (unsigned)INT_MAX && "amount overflows int delta");
    return update(set_index, tag, (int)amount);
  }
  unsigned decrement(unsigned set_index, new_addr_type tag,
                     unsigned amount = 1) {
    assert(amount <= (unsigned)INT_MAX && "amount overflows int delta");
    return update(set_index, tag, -(int)amount);
  }

  unsigned get(unsigned set_index, new_addr_type tag) const {
    auto it = m_counters.find(tag);
    if (it == m_counters.end()) return 0;
    check_entry(it->second, set_index);
    return it->second.count;
  }

  bool is_saturated(unsigned set_index, new_addr_type tag) const {
    return get(set_index, tag) == m_max_value;
  }

  bool contains(unsigned set_index, new_addr_type tag) const {
    auto it = m_counters.find(tag);
    if (it == m_counters.end()) return false;
    check_entry(it->second, set_index);
    return true;
  }

  // Reset a line's counter to 0 (removes its entry). The value it held is
  // recorded in the removed histogram (e.g. the count lost on an eviction).
  void reset(unsigned set_index, new_addr_type tag) {
    auto it = m_counters.find(tag);
    if (it == m_counters.end()) return;
    check_entry(it->second, set_index);
    record_removed(it->second.count);
    m_counters.erase(it);
  }

  void clear() {
    for (const auto &e : m_counters) record_removed(e.second.count);
    m_counters.clear();
  }
  std::size_t size() const { return m_counters.size(); }
  unsigned max_value() const { return m_max_value; }

  void print(FILE *fp) const {
    fprintf(fp, "cache_line_counter: %zu entries (max=%u)\n", size(),
            m_max_value);
    for (const auto &e : m_counters)
      fprintf(fp, "  set=%u tag=0x%llx count=%u\n", e.second.set_index,
              (unsigned long long)e.first, e.second.count);
  }

  // Statistics. Index = counter value, size max_value() + 1.
  // update_hist[v]: updates that left the counter at v.
  // removed_hist[v]: entries removed by reset()/clear() while holding v
  //   (v >= 1; an entry that decays to 0 in update() is not a removal).
  // live_hist[v]: entries currently holding v (v >= 1).
  const std::vector<unsigned long long> &update_hist() const {
    return m_update_hist;
  }
  const std::vector<unsigned long long> &removed_hist() const {
    return m_removed_hist;
  }
  std::vector<unsigned long long> live_hist() const {
    std::vector<unsigned long long> h(m_max_value + 1, 0);
    for (const auto &e : m_counters) {
      assert(e.second.count >= 1 && e.second.count <= m_max_value);
      h[e.second.count]++;
    }
    return h;
  }

 private:
  void record_removed(unsigned count) {
    assert(count >= 1 && count <= m_max_value);
    assert(m_removed_hist.size() == m_max_value + 1);
    m_removed_hist[count]++;
  }

  struct entry_t {
    unsigned count;      // invariant: 1 <= count <= m_max_value
    unsigned set_index;  // set this tag was first seen in
  };

  void check_entry(const entry_t &e, unsigned set_index) const {
    // Stored entries are never 0 (zeros are erased) and never exceed max.
    assert(e.count >= 1 && e.count <= m_max_value);
    // A tag (full block address) must always map to the same set; if this
    // fires, tag() no longer includes the index bits and the key must become
    // (set_index, tag).
    assert(e.set_index == set_index && "tag seen with a different set index");
    (void)e;
    (void)set_index;
  }

  unsigned m_max_value;
  std::unordered_map<new_addr_type, entry_t> m_counters;  // tag -> entry
  std::vector<unsigned long long> m_update_hist;
  std::vector<unsigned long long> m_removed_hist;
};

#endif
