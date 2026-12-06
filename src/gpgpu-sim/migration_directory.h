#ifndef MIGRATION_DIRECTORY_H
#define MIGRATION_DIRECTORY_H

#include <cassert>
#include <cstddef>
#include <vector>

#include "../abstract_hardware_model.h"

// AFM migration directory (Yoon et al., "Boosting LLC Bandwidth Utilization in
// GPUs through Adaptive Fine-Grained Data Migration", Sec. III-B, Table I).
//
// One directory sits at every L2 bank and tracks the lines homed at that bank
// that have migrated to another chiplet. Migration keeps a single on-chip copy
// of a line, so an entry needs no coherence state or sharer list: only the
// line's block address (its tag), its current owner chiplet and a valid bit.
//
// Organisation: n_sets x assoc, LRU replacement within a set. The set is the
// line number (block address / line size) modulo n_sets.
//
// With -l2_replication_enabled an entry also carries the state of a read-only
// replica of the line kept at home (see memory_sub_partition): home's SMs
// read it locally while the owner stays the line's only writer.
//
// The two invalidations of Sec. III-B map onto this API:
//  (1) the owner evicts the migrated line   -> invalidate() at the home bank;
//  (2) insert() evicts a valid entry        -> the caller must invalidate the
//      line at the victim's owner (insert() hands back the victim).
class migration_directory {
 public:
  // Home's replica of a migrated line (-l2_replication_enabled).
  enum replica_state {
    REPLICA_NONE = 0,  // home holds no replica
    REPLICA_PENDING,   // a forwarded read asked the owner for one; its reply
                       // installs it unless a store cancelled it first
    REPLICA_PRESENT,   // home's L2 holds a clean, up-to-date replica
  };

  struct entry_t {
    new_addr_type block_addr;
    unsigned owner;  // chiplet that holds the migrated line
    bool valid;
    unsigned long long last_use;  // LRU timestamp
    // Replication trigger: home reads forwarded to the owner in the window
    // that started at window_start.
    unsigned fwd_reads;
    unsigned long long window_start;
    enum replica_state replica;
    // Forwarded reads sent with a replica request whose replies have not
    // come back (each may install sectors in the replica).
    unsigned replica_fills_inflight;
    // No new replica before this time (after one was dropped).
    unsigned long long replica_cooldown_until;
    // Reads the present replica served at home (statistics only).
    unsigned long long replica_hits;
    // Unique per insert(): a replica fill names the entry that asked for it,
    // so a fill for an entry since dropped never lands in a newer one.
    unsigned long long id;
  };

  migration_directory() {
    m_n_sets = 0;
    m_assoc = 0;
    m_line_size = 0;
    m_n_owners = 0;
    m_n_valid = 0;
    m_next_id = 1;
  }

  migration_directory(unsigned n_sets, unsigned assoc, unsigned line_size,
                      unsigned n_owners) {
    assert(n_sets >= 1 && "migration directory needs at least one set");
    assert(assoc >= 1 && "migration directory needs associativity >= 1");
    assert(line_size >= 1 && "migration directory needs a line size");
    assert(n_owners >= 2 && "migration needs at least two chiplets");
    m_n_sets = n_sets;
    m_assoc = assoc;
    m_line_size = line_size;
    m_n_owners = n_owners;
    m_n_valid = 0;
    m_next_id = 1;
    entry_t invalid_entry;
    invalid_entry.block_addr = 0;
    invalid_entry.owner = 0;
    invalid_entry.valid = false;
    invalid_entry.last_use = 0;
    invalid_entry.id = 0;
    reset_replication(&invalid_entry, 0);
    m_entries.assign((std::size_t)n_sets * assoc, invalid_entry);
  }

  // Looks up block_addr without changing LRU state. On a hit, *owner gets the
  // chiplet that holds the line.
  bool probe(new_addr_type block_addr, unsigned *owner) const {
    assert(owner);
    const entry_t *e = find(block_addr);
    if (!e) return false;
    *owner = e->owner;
    return true;
  }

  // Like probe(), but a hit also refreshes the entry's LRU position.
  bool lookup(new_addr_type block_addr, unsigned *owner,
              unsigned long long time) {
    assert(owner);
    entry_t *e = find(block_addr);
    if (!e) return false;
    assert(time >= e->last_use && "migration directory LRU time went back");
    e->last_use = time;
    *owner = e->owner;
    return true;
  }

  bool contains(new_addr_type block_addr) const {
    return find(block_addr) != nullptr;
  }

  // The valid entry of block_addr for reading or updating its replication
  // fields (no LRU change), or nullptr.
  entry_t *entry(new_addr_type block_addr) { return find(block_addr); }
  const entry_t *entry(new_addr_type block_addr) const {
    return find(block_addr);
  }

  // Records that block_addr migrated to owner. The line must have no entry
  // (single-copy invariant: a migrated line is no longer at home, so it cannot
  // migrate from home again). Fills an invalid way if there is one, else
  // evicts the set's LRU entry: then *victim gets it, true is returned, and
  // the caller must invalidate the victim line at victim->owner.
  bool insert(new_addr_type block_addr, unsigned owner, unsigned long long time,
              entry_t *victim) {
    assert(victim);
    assert(owner < m_n_owners && "migration directory owner out of range");
    assert(block_addr % m_line_size == 0 && "not a block address");
    assert(!contains(block_addr) &&
           "line migrated while it already has a directory entry");
    const unsigned set = set_index(block_addr);
    entry_t *slot = nullptr;
    entry_t *lru = nullptr;
    for (unsigned way = 0; way < m_assoc; way++) {
      entry_t *e = way_entry(set, way);
      if (!e->valid) {
        slot = e;
        break;
      }
      if (!lru || e->last_use < lru->last_use) lru = e;
    }

    bool evicted = false;
    if (!slot) {
      // Every way is valid, so an LRU way was found.
      assert(lru && lru->valid);
      *victim = *lru;
      evicted = true;
      slot = lru;
      assert(m_n_valid > 0);
      m_n_valid--;
    }
    slot->block_addr = block_addr;
    slot->owner = owner;
    slot->valid = true;
    slot->last_use = time;
    slot->id = m_next_id++;
    reset_replication(slot, time);
    m_n_valid++;
    assert(m_n_valid <= m_entries.size());
    return evicted;
  }

  // Drops block_addr's entry. If owner is non-null it gets the owner the entry
  // recorded. Returns false if there was no entry.
  bool invalidate(new_addr_type block_addr, unsigned *owner) {
    entry_t *e = find(block_addr);
    if (!e) return false;
    if (owner) *owner = e->owner;
    e->valid = false;
    assert(m_n_valid > 0);
    m_n_valid--;
    return true;
  }

  // Drops every entry (e.g. on a full L2 invalidation).
  void clear() {
    for (entry_t &e : m_entries) e.valid = false;
    m_n_valid = 0;
  }

  // Every way, valid or not (for consistency checks).
  const std::vector<entry_t> &all_entries() const { return m_entries; }

  std::size_t size() const { return m_n_valid; }
  std::size_t capacity() const { return m_entries.size(); }
  unsigned n_sets() const { return m_n_sets; }
  unsigned assoc() const { return m_assoc; }

 private:
  static void reset_replication(entry_t *e, unsigned long long time) {
    e->fwd_reads = 0;
    e->window_start = time;
    e->replica = REPLICA_NONE;
    e->replica_fills_inflight = 0;
    e->replica_cooldown_until = 0;
    e->replica_hits = 0;
  }

  unsigned set_index(new_addr_type block_addr) const {
    assert(m_n_sets > 0 && "migration directory used before construction");
    return (unsigned)((block_addr / m_line_size) % m_n_sets);
  }
  entry_t *way_entry(unsigned set, unsigned way) {
    assert(set < m_n_sets && way < m_assoc);
    return &m_entries[(std::size_t)set * m_assoc + way];
  }
  const entry_t *way_entry(unsigned set, unsigned way) const {
    assert(set < m_n_sets && way < m_assoc);
    return &m_entries[(std::size_t)set * m_assoc + way];
  }

  // The valid entry for block_addr, or nullptr. At most one way may hold it.
  entry_t *find(new_addr_type block_addr) {
    return const_cast<entry_t *>(
        static_cast<const migration_directory *>(this)->find(block_addr));
  }
  const entry_t *find(new_addr_type block_addr) const {
    const unsigned set = set_index(block_addr);
    const entry_t *found = nullptr;
    for (unsigned way = 0; way < m_assoc; way++) {
      const entry_t *e = way_entry(set, way);
      if (e->valid && e->block_addr == block_addr) {
        assert(!found && "block held by two ways of one directory set");
        found = e;
      }
    }
    return found;
  }

  unsigned m_n_sets;
  unsigned m_assoc;
  unsigned m_line_size;
  unsigned m_n_owners;
  std::size_t m_n_valid;
  unsigned long long m_next_id;
  std::vector<entry_t> m_entries;
};

#endif
