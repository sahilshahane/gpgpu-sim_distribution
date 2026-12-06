// Copyright (c) 2009-2021, Tor M. Aamodt, Vijay Kandiah, Nikos Hardavellas,
// Mahmoud Khairy, Junrui Pan, Timothy G. Rogers
// The University of British Columbia, Northwestern University, Purdue
// University All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
// this
//    list of conditions and the following disclaimer;
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution;
// 3. Neither the names of The University of British Columbia, Northwestern
//    University nor the names of their contributors may be used to
//    endorse or promote products derived from this software without specific
//    prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#ifndef MC_PARTITION_INCLUDED
#define MC_PARTITION_INCLUDED

#include <algorithm>
#include <cstdint>
#include <deque>
#include <list>
#include <map>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include "../abstract_hardware_model.h"
#include "cache_line_counter.h"
#include "dram.h"
#include "gpu-cache.h"
#include "mem_latency_stat.h"
#include "migration_directory.h"

// std::pair<mem_fetch *, bool>: mf, reply_sent
typedef std::vector<std::pair<mem_fetch *, bool>> LRCEntry;
class mem_fetch;
class L2RequestCoalescer;

// FIFO queue with latency modeling - elements have a ready cycle.
// sim_cycle and tot_sim_cycle are non-owning references to gpgpu_sim's
// cycle counters, which outlive this queue.
template <typename T>
class LatencyQueue {
 public:
  struct entry_t {
    uint64_t ready_cycle;
    T data;
  };

  LatencyQueue(const std::string &name, unsigned max_size, unsigned latency,
               const unsigned long long &sim_cycle,
               const unsigned long long &tot_sim_cycle)
      : m_name(name),
        m_max_size(max_size),
        m_latency(latency),
        m_sim_cycle(sim_cycle),
        m_tot_sim_cycle(tot_sim_cycle) {}
  ~LatencyQueue() = default;

  // Check if queue is full
  bool full() const { return m_queue.size() >= m_max_size; }

  // Check if queue is empty
  bool empty() const { return m_queue.empty(); }

  // Get current queue size
  unsigned size() const { return m_queue.size(); }

  // Get max queue size
  unsigned max_size() const { return m_max_size; }

  // Get latency
  unsigned latency() const { return m_latency; }

  // Get name
  const std::string &name() const { return m_name; }

  // Push data - ready_cycle is automatically calculated from cycle reference
  void push(T data) {
    entry_t entry;
    entry.ready_cycle = m_sim_cycle + m_tot_sim_cycle + m_latency;
    entry.data = data;
    m_queue.push_back(entry);
  }

  // Get the front element (for inspection)
  const entry_t &front() const { return m_queue.front(); }

  // Get the front element (mutable)
  entry_t &front() { return m_queue.front(); }

  // Pop the front element
  void pop() { m_queue.pop_front(); }

  // Check if the front element is ready to be popped
  bool front_ready() const {
    if (m_queue.empty()) return false;
    return m_queue.front().ready_cycle <= m_sim_cycle + m_tot_sim_cycle;
  }

  // Pop and return the front element if ready, otherwise return default T
  // T pop_ready() {
  //   if (!front_ready()) return T();
  //   T data = m_queue.front().data;
  //   m_queue.pop_front();
  //   return data;
  // }

 private:
  std::string m_name;
  unsigned m_max_size;
  unsigned m_latency;
  const unsigned long long &m_sim_cycle;
  const unsigned long long &m_tot_sim_cycle;
  std::deque<entry_t> m_queue;
};

// Encapsulates the four queues for chiplet-to-chiplet communication
class chiplet_icnt {
 public:
  chiplet_icnt() = default;

  // Initialize the queues based on chiplet ID
  // Chiplet 0 sends to 1 via request_0_to_1/reply_0_to_1
  // Chiplet 1 sends to 0 via request_1_to_0/reply_1_to_0
  void init(uint32_t chiplet_id, uint32_t local_sub_partition_id,
            std::vector<LatencyQueue<mem_fetch *>> &request_0_to_1,
            std::vector<LatencyQueue<mem_fetch *>> &request_1_to_0,
            std::vector<LatencyQueue<mem_fetch *>> &reply_0_to_1,
            std::vector<LatencyQueue<mem_fetch *>> &reply_1_to_0) {
    if (chiplet_id == 0) {
      m_to_peer_request = &request_0_to_1[local_sub_partition_id];
      m_to_peer_reply = &reply_0_to_1[local_sub_partition_id];
      m_from_peer_request = &request_1_to_0[local_sub_partition_id];
      m_from_peer_reply = &reply_1_to_0[local_sub_partition_id];
    } else {
      m_to_peer_request = &request_1_to_0[local_sub_partition_id];
      m_to_peer_reply = &reply_1_to_0[local_sub_partition_id];
      m_from_peer_request = &request_0_to_1[local_sub_partition_id];
      m_from_peer_reply = &reply_0_to_1[local_sub_partition_id];
    }
  }

  // Accessors for the queues
  LatencyQueue<mem_fetch *> *to_peer_request() const {
    return m_to_peer_request;
  }
  LatencyQueue<mem_fetch *> *to_peer_reply() const { return m_to_peer_reply; }
  LatencyQueue<mem_fetch *> *from_peer_request() const {
    return m_from_peer_request;
  }
  LatencyQueue<mem_fetch *> *from_peer_reply() const {
    return m_from_peer_reply;
  }

 private:
  LatencyQueue<mem_fetch *> *m_to_peer_request = nullptr;
  LatencyQueue<mem_fetch *> *m_to_peer_reply = nullptr;
  LatencyQueue<mem_fetch *> *m_from_peer_request = nullptr;
  LatencyQueue<mem_fetch *> *m_from_peer_reply = nullptr;
};

/// Models second level shared cache with global write-back
/// and write-allocate policies
class l2_cache : public data_cache {
 public:
  l2_cache(const char *name, cache_config &config, int core_id, int type_id,
           mem_fetch_interface *memport, mem_fetch_interface *chiplet_port,
           mem_fetch_allocator *mfcreator, enum mem_fetch_status status,
           class gpgpu_sim *gpu, enum cache_gpu_level level,
           uint32_t sub_partition_id, uint32_t chiplet_id,
           class memory_stats_t *stats)
      : data_cache(name, config, core_id, type_id, memport, mfcreator, status,
                   L2_WR_ALLOC_R, L2_WRBK_ACC, gpu, level) {
    m_chiplet_port = chiplet_port;
    m_sub_partition_id = sub_partition_id;
    m_chiplet_id = chiplet_id;
    m_mem_stats = stats;
  }

  virtual ~l2_cache() {}

  virtual enum cache_request_status access(new_addr_type addr, mem_fetch *mf,
                                           unsigned time,
                                           std::list<cache_event> &events);
  void cycle();

  void set_line_counter(cache_line_counter *counter) {
    m_tag_array->set_line_counter(counter);
  }
  bool find_resident_line(new_addr_type addr,
                          unsigned long long *alloc_time) const {
    return m_tag_array->find_resident_line(addr, alloc_time);
  }

  // AFM migration hooks (see tag_array).
  void set_evict_hook(tag_array::evict_hook_t hook) {
    m_tag_array->set_evict_hook(hook);
  }
  // What access() would find for mf right now, without changing any state.
  enum cache_request_status probe_status(mem_fetch *mf) const {
    unsigned idx = 0;
    return m_tag_array->probe(mf->get_addr(), idx, mf, mf->is_write(), true);
  }
  enum line_invalidate_result invalidate_line(new_addr_type addr,
                                              bool allow_dirty,
                                              evicted_block_info *dirty_info) {
    return m_tag_array->invalidate_line(addr, allow_dirty, dirty_info);
  }
  // Room in the miss queue for one more request (writeback or miss)?
  bool miss_queue_has_room() { return !miss_queue_full(0); }
  // Queues a writeback built outside access() (an L2 flush) exactly as
  // access() queues a dirty victim's: cycle() sends it to DRAM.
  void queue_writeback(mem_fetch *wb, unsigned long long time) {
    assert(wb->get_access_type() == L2_WRBK_ACC);
    assert(wb->get_type() == WRITE_REQUEST);
    assert(!wb->is_home_writeback());
    assert(!miss_queue_full(0));
    m_miss_queue.push_back(wb);
    wb->set_status(m_miss_queue_status, time);
  }
  // The newest writeback of block_addr waiting in the miss queue that is not
  // yet a home writeback, or nullptr. access() queues the writeback of a
  // dirty victim it evicts, so right after access() this finds it.
  mem_fetch *find_queued_writeback(new_addr_type block_addr) const {
    for (auto it = m_miss_queue.rbegin(); it != m_miss_queue.rend(); ++it) {
      mem_fetch *mf = *it;
      if (mf->get_access_type() == L2_WRBK_ACC &&
          mf->get_addr() == block_addr && !mf->is_home_writeback()) {
        assert(mf->get_type() == WRITE_REQUEST);
        return mf;
      }
    }
    return nullptr;
  }
  // See tag_array::fill_clean().
  bool fill_clean(new_addr_type addr, unsigned long long time,
                  mem_access_sector_mask_t mask) {
    return m_tag_array->fill_clean(addr, (unsigned)time, mask);
  }
  bool is_line_busy(new_addr_type addr) const {
    return m_tag_array->is_line_busy(addr);
  }
  unsigned drop_clean_sectors(new_addr_type addr,
                              mem_access_sector_mask_t mask) {
    return m_tag_array->drop_clean_sectors(addr, mask);
  }

 private:
  mem_fetch_interface *m_chiplet_port;
  uint32_t m_sub_partition_id;
  class memory_stats_t *m_mem_stats;
};

class partition_mf_allocator : public mem_fetch_allocator {
 public:
  partition_mf_allocator(const memory_config *config) {
    m_memory_config = config;
  }
  virtual mem_fetch *alloc(const class warp_inst_t &inst,
                           const mem_access_t &access,
                           unsigned long long cycle) const {
    abort();
    return NULL;
  }
  virtual mem_fetch *alloc(new_addr_type addr, mem_access_type type,
                           unsigned size, bool wr, unsigned long long cycle,
                           unsigned long long streamID) const;
  virtual mem_fetch *alloc(new_addr_type addr, mem_access_type type,
                           const active_mask_t &active_mask,
                           const mem_access_byte_mask_t &byte_mask,
                           const mem_access_sector_mask_t &sector_mask,
                           unsigned size, bool wr, unsigned long long cycle,
                           unsigned wid, unsigned sid, unsigned tpc,
                           mem_fetch *original_mf,
                           unsigned long long streamID) const;

 private:
  const memory_config *m_memory_config;
};

// Memory partition unit contains all the units assolcated with a single DRAM
// channel.
// - It arbitrates the DRAM channel among multiple sub partitions.
// - It does not connect directly with the interconnection network.
class memory_partition_unit {
 public:
  memory_partition_unit(unsigned partition_id, const memory_config *config,
                        class memory_stats_t *stats, class gpgpu_sim *gpu,
                        std::vector<LatencyQueue<mem_fetch *>> &request_0_to_1,
                        std::vector<LatencyQueue<mem_fetch *>> &request_1_to_0,
                        std::vector<LatencyQueue<mem_fetch *>> &reply_0_to_1,
                        std::vector<LatencyQueue<mem_fetch *>> &reply_1_to_0);
  ~memory_partition_unit();

  bool busy() const;

  void cache_cycle(unsigned cycle);
  void dram_cycle();
  void simple_dram_model_cycle();

  void set_done(mem_fetch *mf);

  void visualizer_print(gzFile visualizer_file) const;
  void print_stat(FILE *fp) { m_dram->print_stat(fp); }
  void visualize() const { m_dram->visualize(); }
  void print(FILE *fp) const;
  void handle_memcpy_to_gpu(size_t dst_start_addr, unsigned subpart_id,
                            mem_access_sector_mask_t mask);

  class memory_sub_partition *get_sub_partition(int sub_partition_id) {
    return m_sub_partition[sub_partition_id];
  }

  // Power model
  void set_dram_power_stats(unsigned &n_cmd, unsigned &n_activity,
                            unsigned &n_nop, unsigned &n_act, unsigned &n_pre,
                            unsigned &n_rd, unsigned &n_wr, unsigned &n_wr_WB,
                            unsigned &n_req) const;

  int global_sub_partition_id_to_local_id(int global_sub_partition_id) const;

  unsigned get_mpid() const { return m_id; }
  unsigned get_chiplet_id() const { return m_chiplet_id; }

  class gpgpu_sim *get_mgpu() const { return m_gpu; }

 private:
  unsigned m_id;
  unsigned m_chiplet_id;
  const memory_config *m_config;
  class memory_stats_t *m_stats;
  class memory_sub_partition **m_sub_partition;
  class dram_t *m_dram;

  class arbitration_metadata {
   public:
    arbitration_metadata(const memory_config *config);

    // check if a subpartition still has credit
    bool has_credits(int inner_sub_partition_id) const;
    // borrow a credit for a subpartition
    void borrow_credit(int inner_sub_partition_id);
    // return a credit from a subpartition
    void return_credit(int inner_sub_partition_id);

    // return the last subpartition that borrowed credit
    int last_borrower() const { return m_last_borrower; }

    void print(FILE *fp) const;

   private:
    // id of the last subpartition that borrowed credit
    int m_last_borrower;

    int m_shared_credit_limit;
    int m_private_credit_limit;

    // credits borrowed by the subpartitions
    std::vector<int> m_private_credit;
    int m_shared_credit;
  };
  arbitration_metadata m_arbitration_metadata;

  // determine wheither a given subpartition can issue to DRAM
  bool can_issue_to_dram(int inner_sub_partition_id);

  // model DRAM access scheduler latency (fixed latency between L2 and DRAM)
  struct dram_delay_t {
    unsigned long long ready_cycle;
    class mem_fetch *req;
  };
  std::list<dram_delay_t> m_dram_latency_queue;

  class gpgpu_sim *m_gpu;
};

class memory_sub_partition {
 public:
  memory_sub_partition(unsigned sub_partition_id, const memory_config *config,
                       class memory_stats_t *stats, class gpgpu_sim *gpu,
                       std::vector<LatencyQueue<mem_fetch *>> &request_0_to_1,
                       std::vector<LatencyQueue<mem_fetch *>> &request_1_to_0,
                       std::vector<LatencyQueue<mem_fetch *>> &reply_0_to_1,
                       std::vector<LatencyQueue<mem_fetch *>> &reply_1_to_0);
  ~memory_sub_partition();

  unsigned get_id() const { return m_id; }
  unsigned get_chiplet_id() const { return m_chiplet_id; }

  bool busy() const;

  void cache_cycle(unsigned cycle);

  bool full() const;
  bool full(unsigned size) const;
  bool lrc_full() const;
  bool lrc_full(unsigned size) const;
  L2RequestCoalescer *get_lrc() { return m_lrc; }
  bool lrc_enabled() const { return m_lrc != nullptr; }
  void push(class mem_fetch *mf, unsigned long long clock_cycle);
  void push_direct(class mem_fetch *mf, unsigned long long clock_cycle);
  class mem_fetch *pop();
  class mem_fetch *top();
  void set_done(mem_fetch *mf);

  unsigned flushL2();
  unsigned invalidateL2();

  // interface to L2_dram_queue
  bool L2_dram_queue_empty() const;
  class mem_fetch *L2_dram_queue_top() const;
  void L2_dram_queue_pop();

  // interface to dram_L2_queue
  bool dram_L2_queue_full() const;
  void dram_L2_queue_push(class mem_fetch *mf);

  void visualizer_print(gzFile visualizer_file);
  void print_cache_stat(unsigned &accesses, unsigned &misses) const;
  void print(FILE *fp) const;

  void accumulate_L2cache_stats(class cache_stats &l2_stats) const;
  void get_L2cache_sub_stats(struct cache_sub_stats &css) const;

  // Support for getting per-window L2 stats for AerialVision
  void get_L2cache_sub_stats_pw(struct cache_sub_stats_pw &css) const;
  void clear_L2cache_stats_pw();

  void force_l2_tag_update(new_addr_type addr, unsigned time,
                           mem_access_sector_mask_t mask) {
    m_L2cache->force_tag_access(addr, m_memcpy_cycle_offset + time, mask);
    m_memcpy_cycle_offset += 1;
  }

  mem_fetch *get_chiplet_req() const;

  bool push_chiplet_reply(mem_fetch *mf);

  bool handle_chiplet_reply();

  void forward_write_to_peer_chiplet(mem_fetch *mf);

  cache_line_counter &get_line_counter() { return m_line_counter; }
  const cache_line_counter &get_line_counter() const { return m_line_counter; }

  // AFM migration (-l2_migration_enabled): the directory of lines homed at
  // this bank that now live in the peer chiplet's L2, and the number of
  // peer-homed lines this bank holds as their migrated owner.
  const migration_directory &get_migration_dir() const;
  std::size_t n_owned_migrated_lines() const { return m_owned_migrated.size(); }
  // True if this L2 holds the line of addr as its migrated owner.
  bool owns_migrated_line(new_addr_type addr) const;
  // At home (-l2_replication_enabled): drops the replica of block, if any
  // (a memcpy wrote the line).
  void drop_replica_of(new_addr_type block);
  // At the owner: whether this L2 updates home before writing block.
  bool believes_replicated(new_addr_type block) const {
    return m_owned_replicated.count(block) > 0;
  }
  // -l2_replication_check: cross-chiplet invariants of the replicas homed
  // here, against the owner's bank.
  void check_replication_invariants() const;

 private:
  // data
  unsigned m_id;  //< the global sub partition ID
  unsigned m_chiplet_id;
  const memory_config *m_config;
  class l2_cache *m_L2cache;
  class L2interface *m_L2interface;
  class Chipletinterface *m_chiplet_interface;
  class gpgpu_sim *m_gpu;
  partition_mf_allocator *m_mf_allocator;

  // model delay of ROP units with a fixed latency
  struct rop_delay_t {
    unsigned long long ready_cycle;
    class mem_fetch *req;
  };
  std::queue<rop_delay_t> m_rop;

  // these are various FIFOs between units within a memory partition
  fifo_pipeline<mem_fetch> *m_icnt_L2_queue;
  fifo_pipeline<mem_fetch> *m_L2_dram_queue;
  fifo_pipeline<mem_fetch> *m_dram_L2_queue;
  fifo_pipeline<mem_fetch> *m_L2_icnt_queue;  // L2 cache hit response queue
  chiplet_icnt m_chiplet_icnt;

  class mem_fetch *L2dramout;
  unsigned long long int wb_addr;

  class memory_stats_t *m_stats;

  std::unordered_set<mem_fetch *> m_request_tracker;

  friend class L2interface;
  friend class Chipletinterface;

  std::vector<mem_fetch *> breakdown_request_to_sector_requests(mem_fetch *mf);

  // If mf is a read the per-line counter tracks at this bank, sets *delta to
  // the configured local/remote read delta and returns true.
  bool line_counter_read_delta(mem_fetch *mf, bool from_icnt, int *delta) const;
  // Called for every read the L2 accepts (hit or miss): if it is counted at
  // this bank, records on mf the delta it owes and its line's alloc time.
  void record_line_counter_read(mem_fetch *mf, bool from_icnt);
  // Applies the counter update a read reply owes, now that it is leaving the
  // bank, provided the line it read is still resident. Returns true if a
  // remote read left the counter saturated (the AFM migration trigger).
  bool apply_line_counter_read(mem_fetch *mf);

  // ---- AFM migration (-l2_migration_enabled) ----
  // How cache_cycle() should treat a read after route_migration_read().
  enum migration_route {
    MIGRATION_NOT_HANDLED,  // take the ordinary L2 access path
    MIGRATION_CONSUMED,     // sent elsewhere: pop it from its input queue
    MIGRATION_STALL,        // needs a queue that is full: retry next cycle
  };
  // Sends mf down the migration-aware path when it needs one (a read or
  // store of a migrated line, or a home writeback), else MIGRATION_NOT_HANDLED.
  enum migration_route route_migration_access(mem_fetch *mf, bool from_icnt);
  // Reads whose line has migrated bypass this L2: a home-chiplet read is
  // forwarded to the owner, the owner's own read goes to home DRAM, and a
  // forwarded read the owner cannot serve is bounced back to home.
  enum migration_route route_migration_read(mem_fetch *mf, bool from_icnt);
  // Stores of a migrated line: a home-chiplet store is forwarded to the
  // owner, which writes it into its copy; one the owner no longer holds is
  // bounced back to home, which writes home DRAM.
  enum migration_route route_migration_write(mem_fetch *mf, bool from_icnt);
  // A store or atomic from this chiplet's SMs to a peer-homed line this L2
  // does not own: sent to the line's home bank, bypassing this L2.
  enum migration_route send_to_home(mem_fetch *mf, bool from_icnt);
  // At home: a dirty migrated line's writeback from the owner goes straight
  // to home DRAM.
  enum migration_route accept_home_writeback(mem_fetch *mf, bool from_icnt);
  // Right after an L2 access: turns the writebacks of owned lines it evicted
  // into home writebacks, so the dirty data goes to home DRAM.
  void redirect_owned_writebacks_home();
  // A home writeback carrying the dirty data of an owned line that left this
  // L2 without the cache writing it back, for the caller to send to home.
  mem_fetch *new_home_writeback(const evicted_block_info &dirty);
  // Applies a migration control message from the peer chiplet. Returns false
  // (message left at the queue head) if it cannot be applied this cycle.
  bool apply_migration_message(mem_fetch *mf);
  // At a home bank, as a remote read's reply leaves with the line's counter
  // saturated: moves the line to the requester (Sec. III-D, Fig. 6).
  void try_migrate_line(mem_fetch *mf);
  // Called by the L2 tag array for every line it evicts or invalidates, with
  // its dirty data if it held any.
  void on_l2_line_evicted(new_addr_type block_addr,
                          const evicted_block_info *dirty);
  // True if a store mf accepted here must not send a write forward to the
  // peer under AFM migration (see cache_cycle()).
  bool write_forward_suppressed(mem_fetch *mf, bool owned_store) const;
  // Runs after a fill from the peer chiplet: installs a migrated line as
  // owned, or drops a non-migrated remote line (no replication).
  void after_remote_fill(new_addr_type addr, mem_access_sector_mask_t mask,
                         bool migrated);

  // ---- Read-only replicas at home (-l2_replication_enabled) ----
  // At home, as a read from home's SMs is forwarded to the owner: counts it
  // towards replicating the line, and flags it to bring a replica back once
  // the line qualifies.
  void count_forward_for_replica(mem_fetch *mf, unsigned long long now);
  // At home, as a forwarded read's reply (or nack) comes back: installs its
  // sectors in the replica if the replica is still wanted.
  void on_replica_fill_reply(mem_fetch *mf, bool nacked);
  // At the owner: true if a write (store or atomic) to an owned line must
  // wait for home to ack a replica update first.
  bool replica_write_must_wait(mem_fetch *mf) const;
  // At the owner: holds the write until home acks; the first write held for
  // a line sends the update.
  void park_replica_write(mem_fetch *mf, bool from_icnt);
  mem_fetch *new_replica_update(const mem_fetch *write);
  // At home: applies a replica update, and acks it.
  void apply_replica_update(mem_fetch *msg);
  // At the owner: releases the write the ack is for.
  void apply_replica_ack(mem_fetch *msg);
  // Why a replica is dropped (for the l2_replica_drops_* / cancels split).
  enum replica_drop_reason {
    REPLICA_DROP_HOME_WRITE,   // home DRAM took a kernel's write or atomic
    REPLICA_DROP_MEMCPY,       // a memcpy wrote the line
    REPLICA_DROP_OWNER_WRITE,  // the owner's update says drop
    REPLICA_DROP_FILL_RACE,    // the owner's update found fills in flight
    REPLICA_DROP_TEST,         // -l2_replication_test_drop_period
  };
  // Counts a message on the peer reply queue as it is popped.
  void record_peer_reply_arrival(const mem_fetch *mf);
  // At home: drops the replica of the directory entry e (block).
  void drop_replica(migration_directory::entry_t *e, new_addr_type block,
                    enum replica_drop_reason reason);
  // At home: a present replica of e leaves home's L2; counts it if it never
  // served a read.
  void note_replica_gone(const migration_directory::entry_t *e);
  // After a read from this chiplet's SMs was accepted by this L2 (status is
  // not RESERVATION_FAIL): records its read path and counts a replica hit.
  // pre_probe is the tag probe just before the access.
  void note_sm_read_access(mem_fetch *mf, enum cache_request_status pre_probe,
                           enum cache_request_status status);
  // At the owner: forgets block's replica state as its ownership ends.
  void forget_owned_replica(new_addr_type block);
  // -l2_replication_check: the owner is about to perform write mf on an
  // owned line; home must not hold a replica its update did not reach.
  void check_owner_write(const mem_fetch *mf) const;
  // Builds a data-less migration control message for block_addr's bank on
  // dest_chiplet.
  mem_fetch *new_migration_message(enum mf_type type, new_addr_type block_addr,
                                   unsigned dest_chiplet);
  // Global id of the L2 bank with this bank's local index on chiplet.
  unsigned bank_on_chiplet(unsigned chiplet) const;
  // Points mf at this chiplet's copy of its L2 bank (and memory channel).
  void retarget_to_bank(mem_fetch *mf, unsigned bank) const;

  // This is a cycle offset that has to be applied to the l2 accesses to account
  // for the cudamemcpy read/writes. We want GPGPU-Sim to only count cycles for
  // kernel execution but we want cudamemcpy to go through the L2. Everytime an
  // access is made from cudamemcpy this counter is incremented, and when the l2
  // is accessed (in both cudamemcpyies and otherwise) this value is added to
  // the gpgpu-sim cycle counters.
  unsigned m_memcpy_cycle_offset;

  // Load request coalescer
  L2RequestCoalescer *m_lrc;

  bool m_chiplet_disabled;

  // Per-line (set index, tag) saturating counters
  cache_line_counter m_line_counter;

  // AFM migration state. m_migration_dir: lines homed here that migrated to
  // the peer. m_owned_migrated: block addresses of peer-homed lines this L2
  // holds as their migrated owner. m_migration_msg_queue: directory
  // invalidations (owner evicted a line) and home writebacks of owned lines
  // evicted outside an L2 access, waiting for room in the peer queue.
  migration_directory m_migration_dir;
  std::unordered_set<new_addr_type> m_owned_migrated;
  std::deque<mem_fetch *> m_migration_msg_queue;
  // Owner invalidations that could not apply yet (a fill is pending on the
  // line, or no room for its home writeback), taken off the peer request
  // queue so they do not block the requests behind them. Retried each cycle,
  // oldest first.
  std::deque<mem_fetch *> m_deferred_owner_invs;
  // Writebacks of the dirty lines flushL2() invalidated, waiting for room in
  // the L2 miss queue (from there they go to DRAM like eviction writebacks).
  std::deque<mem_fetch *> m_flush_writebacks;
  bool owner_inv_deferred_for(new_addr_type block) const;
  // Set while cache_cycle() runs m_L2cache->access(): owned lines evicted by
  // that access (block address, dirty), for redirect_owned_writebacks_home().
  bool m_in_l2_access;
  std::vector<std::pair<new_addr_type, bool>> m_owned_evicted_in_access;
  // Set while on_replica_fill_reply() installs a replica: lines evicted then
  // were pushed out by the replica (l2_replica_fill_evictions).
  bool m_in_replica_fill;
  // Replication, owner side. m_owned_replicated: owned lines this L2 believes
  // home holds a replica of (an ack saying otherwise clears it).
  // m_replica_pending: per line, writes held for a replica ack, oldest first;
  // the oldest one's update is in flight (a line has a queue only while an
  // update is in flight). m_replica_replay: released writes, re-entering the
  // L2 input ahead of new requests, in order.
  struct replica_write_t {
    mem_fetch *mf;
    bool from_icnt;
  };
  std::unordered_set<new_addr_type> m_owned_replicated;
  // An ack saying home has no replica may have been sent before home asked
  // for a new one this owner since served: m_replica_serve_stamp is the
  // sequence number of the last replica request served per line,
  // m_replica_update_stamp its value when the line's update in flight was
  // sent. The flag is cleared only if no request was served in between.
  unsigned long long m_replica_serve_seq;
  std::unordered_map<new_addr_type, unsigned long long> m_replica_serve_stamp;
  std::unordered_map<new_addr_type, unsigned long long> m_replica_update_stamp;
  std::unordered_map<new_addr_type, std::deque<replica_write_t>>
      m_replica_pending;
  std::deque<replica_write_t> m_replica_replay;
};

class L2interface : public mem_fetch_interface {
 public:
  L2interface(memory_sub_partition *unit) { m_unit = unit; }
  virtual ~L2interface() {}
  virtual bool full(unsigned size, bool write) const {
    // assume read and write packets all same size
    return m_unit->m_L2_dram_queue->full();
  }
  virtual void push(mem_fetch *mf);

 private:
  memory_sub_partition *m_unit;
};

class Chipletinterface : public mem_fetch_interface {
 public:
  Chipletinterface(memory_sub_partition *unit) { m_unit = unit; }
  virtual ~Chipletinterface() {}
  virtual bool full(unsigned size, bool write) const {
    // assume read and write packets all same size
    return m_unit->m_chiplet_icnt.to_peer_request()->full();
  }
  virtual void push(mem_fetch *mf);

 private:
  memory_sub_partition *m_unit;
};

class L2RequestCoalescer {
 public:
  L2RequestCoalescer(unsigned max_entries, unsigned max_merged)
      : m_max_entries(max_entries),
        m_max_merged(max_merged),
        m_total_coalesced_count(0) {}
  ~L2RequestCoalescer() = default;

  // Insert a mem_fetch assuming there is space left in the queue
  // Either in a new entry or merge with existing entry
  // Return true if a new entry is allocated, false if merged with existing
  // entry
  bool insert(new_addr_type sector_addr, mem_fetch *mf);

  // Check if there is still space left in the queue
  bool full() { return m_lrc_queue.size() >= m_max_entries; }
  // Check if there is still space left in the queue to allocate several entries
  bool full(unsigned size) {
    return m_lrc_queue.size() + size >= m_max_entries;
  }

  // Get the size of the LRC queue
  unsigned size() const { return m_lrc_queue.size(); }

  // Get the maximum coalescing size across all entries in the LRC queue
  // unsigned max_coalescing_count() const {
  //   unsigned max_count = 0;
  //   for (const auto &entry : m_lrc_queue) {
  //     max_count = std::max<unsigned>(max_count, entry.second.size());
  //   }
  //   return max_count;
  // }

  // Get the average coalescing size across all entries in the LRC queue
  float avg_coalescing_count() const {
    if (m_lrc_queue.empty()) {
      return 0.0;
    }
    return static_cast<float>(m_total_coalesced_count) /
           static_cast<float>(m_lrc_queue.size());
  }

  /**
   * @brief Get the matched entry object
   *
   * @param sector_addr
   * @param uid
   * @return LRCEntry&
   */
  LRCEntry &get_entry(new_addr_type sector_addr, unsigned uid);

  /**
   * @brief Remove the matched entry object
   *
   * @param sector_addr
   * @param uid
   */
  void remove_entry(new_addr_type sector_addr, unsigned uid);

 protected:
  // Size of the LRC queue
  const unsigned m_max_entries;
  // Max number of requests that can be merged in a single entry
  const unsigned m_max_merged;

  // Queue for coalescing requests
  // Each entry is indexed by sector address
  // Each entry is a vector of mem_fetch pointers
  // Use multimap as LRC can support multiple entries with
  // same sector address as long as each entry belong to
  // different GPC, but we are not modeling GPC here,
  // so we assume LRC can coalesce with all requests from
  // all GPCs
  std::multimap<new_addr_type, LRCEntry> m_lrc_queue;

  // Running total of all entry sizes for O(1) average calculation
  unsigned m_total_coalesced_count;
};

#endif
