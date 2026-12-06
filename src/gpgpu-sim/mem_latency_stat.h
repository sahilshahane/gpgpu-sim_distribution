// Copyright (c) 2009-2011, Tor M. Aamodt
// The University of British Columbia
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
// Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution. Neither the name of
// The University of British Columbia nor the names of its contributors may be
// used to endorse or promote products derived from this software without
// specific prior written permission.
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

#ifndef MEM_LATENCY_STAT_H
#define MEM_LATENCY_STAT_H

#include <stdint.h>
#include <stdio.h>
#include <zlib.h>
#include <map>
#include "../statistics.h"
#include "stats.h"

class memory_config;
// Kinds of message on the chiplet link (memory_stats_t::link_*).
enum link_msg_kind {
  LINK_READ_REQUEST,
  LINK_READ_REPLY,
  LINK_NACK,
  LINK_WRITE,
  LINK_WRITE_ACK,
  LINK_WRITE_FORWARD,
  LINK_CONTROL,
};
class memory_stats_t {
 public:
  memory_stats_t(unsigned n_shader,
                 const class shader_core_config *shader_config,
                 const memory_config *mem_config, const class gpgpu_sim *gpu);

  unsigned memlatstat_done(class mem_fetch *mf);
  void memlatstat_read_done(class mem_fetch *mf);
  void memlatstat_dram_access(class mem_fetch *mf);
  void memlatstat_icnt2mem_pop(class mem_fetch *mf);
  void memlatstat_lat_pw();
  void memlatstat_print(unsigned n_mem, unsigned gpu_mem_n_bk);

  // LRC stats
  void add_icnt_to_lrc_sectors(unsigned subpartition_id, class mem_fetch *mf);
  void add_lrc_to_l2_sectors(unsigned subpartition_id, class mem_fetch *mf);
  void add_l2_stall_due_to_lrc_full(unsigned subpartition_id);
  void update_lrc_queue_size(unsigned subpartition_id, unsigned size);
  void update_current_max_coalesced_count(unsigned subpartition_id,
                                          unsigned count);
  void update_current_avg_coalesced_count(unsigned subpartition_id,
                                          float average_count);
  void print_lrc_stats();

  void visualizer_print(gzFile visualizer_file);

  // Reset local L2 stats that are aggregated each sampling window
  void clear_L2_stats_pw();

  unsigned m_n_shader;

  const shader_core_config *m_shader_config;
  const memory_config *m_memory_config;
  const class gpgpu_sim *m_gpu;

  unsigned max_mrq_latency;
  unsigned max_dq_latency;
  unsigned max_mf_latency;
  unsigned max_icnt2mem_latency;
  unsigned long long int tot_icnt2mem_latency;
  unsigned long long int tot_icnt2sh_latency;
  unsigned long long int tot_mrq_latency;
  unsigned long long int tot_mrq_num;
  unsigned max_icnt2sh_latency;
  unsigned mrq_lat_table[32];
  unsigned dq_lat_table[32];
  unsigned mf_lat_table[32];
  unsigned icnt2mem_lat_table[24];
  unsigned icnt2sh_lat_table[24];
  unsigned mf_lat_pw_table[32];  // table storing values of mf latency Per
                                 // Window
  unsigned mf_num_lat_pw;
  unsigned max_warps;
  unsigned mf_tot_lat_pw;  // total latency summed up per window. divide by
                           // mf_num_lat_pw to obtain average latency Per Window
  unsigned long long int mf_total_lat;
  unsigned long long int *
      *mf_total_lat_table;      // mf latency sums[dram chip id][bank id]
  unsigned **mf_max_lat_table;  // mf latency sums[dram chip id][bank id]
  unsigned num_mfs;
  unsigned int ***bankwrites;  // bankwrites[shader id][dram chip id][bank id]
  unsigned int ***bankreads;   // bankreads[shader id][dram chip id][bank id]
  unsigned int **totalbankwrites;    // bankwrites[dram chip id][bank id]
  unsigned int **totalbankreads;     // bankreads[dram chip id][bank id]
  unsigned int **totalbankaccesses;  // bankaccesses[dram chip id][bank id]
  unsigned int
      *num_MCBs_accessed;  // tracks how many memory controllers are accessed
                           // whenever any thread in a warp misses in cache
  unsigned int *position_of_mrq_chosen;  // position of mrq in m_queue chosen

  unsigned ***mem_access_type_stats;  // dram access type classification

  // AerialVision L2 stats
  unsigned L2_read_miss;
  unsigned L2_write_miss;
  unsigned L2_read_hit;
  unsigned L2_write_hit;

  // L2 cache stats
  unsigned int *L2_cbtoL2length;
  unsigned int *L2_cbtoL2writelength;
  unsigned int *L2_L2tocblength;
  unsigned int *L2_dramtoL2length;
  unsigned int *L2_dramtoL2writelength;
  unsigned int *L2_L2todramlength;

  // DRAM access row locality stats
  unsigned int *
      *concurrent_row_access;    // concurrent_row_access[dram chip id][bank id]
  unsigned int **num_activates;  // num_activates[dram chip id][bank id]
  unsigned int **row_access;     // row_access[dram chip id][bank id]
  unsigned int **max_conc_access2samerow;  // max_conc_access2samerow[dram chip
                                           // id][bank id]
  unsigned int **max_servicetime2samerow;  // max_servicetime2samerow[dram chip
                                           // id][bank id]

  // Power stats
  unsigned total_n_access;
  unsigned total_n_reads;
  unsigned total_n_writes;

  // LRC stats
  // Per-subpartition stats, global stats will be derived from these counters
  // sector count from ICNT to LRC
  Statistics::UInt64MultiUnitStatsCounter
      LRC_subpartition_num_icnt_to_lrc_sectors;
  // sector count from LRC to L2
  Statistics::UInt64MultiUnitStatsCounter
      LRC_subpartition_num_lrc_to_l2_sectors;
  // Time L2 stall due to LRC full
  Statistics::UInt64MultiUnitStatsCounter
      LRC_subpartition_l2_stall_due_to_lrc_full;
  // Current LRC queue size
  Statistics::UInt64MultiUnitStatsCounter LRC_subpartition_lrc_queue_size;
  // Current LRC max entry coalesced count
  Statistics::UInt64MultiUnitStatsCounter
      LRC_subpartition_current_max_coalesced_count;
  // Current LRC average entry coalesced count
  Statistics::FloatMultiUnitStatsCounter
      LRC_subpartition_current_avg_coalesced_count;

  // Inter-chiplet stats
  Statistics::UInt64SingleStatsCounter interchip_read_requests;
  Statistics::UInt64SingleStatsCounter interchip_write_requests;
  // Per-subpartition count of chiplet queue full events (read requests)
  Statistics::UInt64MultiUnitStatsCounter chiplet_queue_full;
  // Per-subpartition count of chiplet write forward failures
  Statistics::UInt64MultiUnitStatsCounter chiplet_write_fail;
  // Per-subpartition count of L2-to-DRAM queue full stalls
  Statistics::UInt64MultiUnitStatsCounter L2_dram_queue_full;
  Statistics::UInt64MultiUnitStatsCounter l2_flush_writebacks;
  void print_interchip_stats();

  // AFM per-line L2 read counter (-l2_line_counter_enabled), per
  // sub-partition. Value histograms live in each sub-partition's
  // cache_line_counter; gpgpu_sim::print_l2_line_counter_stats() prints both.
  // Reads counted at the line's home bank, by source.
  Statistics::UInt64MultiUnitStatsCounter l2_line_counter_local_reads;
  Statistics::UInt64MultiUnitStatsCounter l2_line_counter_remote_reads;
  // Local reads of a peer-homed line (replica accesses), not counted here.
  Statistics::UInt64MultiUnitStatsCounter l2_line_counter_replica_reads;
  // Counted reads whose update was applied when the reply left the bank.
  Statistics::UInt64MultiUnitStatsCounter l2_line_counter_applied;
  // Counted reads dropped: the line was evicted/refilled before the reply.
  Statistics::UInt64MultiUnitStatsCounter l2_line_counter_stale;
  // Updates that took a counter to its maximum (migration trigger).
  Statistics::UInt64MultiUnitStatsCounter l2_line_counter_saturations;

  // AFM migration (-l2_migration_enabled), per sub-partition;
  // gpgpu_sim::print_l2_migration_stats() prints them.
  Statistics::UInt64MultiUnitStatsCounter l2_migrations;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_skipped_dirty;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_skipped_busy;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_skipped_queue;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_dir_conflicts;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_evictions;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_dir_invs;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_dir_invs_stale;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_invs;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_invs_dirty;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_invs_absent;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_home_forwards;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_hits;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_nacks;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_home_bypass_reads;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_fills;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_remote_drops;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_home_write_forwards;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_writes;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_write_nacks;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_home_bypass_writes;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_local_writes;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_home_writebacks;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_atomic_forwards;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_write_forwards_skipped;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_write_forwards_dropped;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_forced_writebacks;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_invs_deferred;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_memcpy_owner_fills;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_stores_sent_home;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_atomics_sent_home;
  // Read-only replicas of migrated lines at home (-l2_replication_enabled)
  Statistics::UInt64MultiUnitStatsCounter l2_replica_requests;
  Statistics::UInt64MultiUnitStatsCounter l2_replications;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_hits;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_writes_parked;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_updates;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_absent_acks;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_stale_acks;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_cancels;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_drops;

  // Why the owner nacked a forwarded read (they sum to
  // l2_migration_owner_nacks): what its L2 probe found.
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_nacks_absent;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_nacks_sector_miss;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_nacks_reserved;
  Statistics::UInt64MultiUnitStatsCounter l2_migration_owner_nacks_not_owned;
  // l2_replica_requests split (they sum to it): forwarded reads that started
  // a replica, and ones that brought another sector to a pending or present
  // one.
  Statistics::UInt64MultiUnitStatsCounter l2_replica_triggers;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_sector_fills;
  // Forwarded reads at or past the threshold that could not start a replica.
  Statistics::UInt64MultiUnitStatsCounter l2_replica_blocked_cooldown;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_blocked_inflight;
  // Window expiries that threw away a count below the threshold.
  Statistics::UInt64MultiUnitStatsCounter l2_replication_window_resets;
  // l2_replica_cancels split (they sum to it).
  Statistics::UInt64MultiUnitStatsCounter l2_replica_cancels_nack;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_cancels_no_way;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_cancels_write;
  // l2_replica_drops split (they sum to it).
  Statistics::UInt64MultiUnitStatsCounter l2_replica_drops_evicted;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_drops_dir_conflict;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_drops_home_write;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_drops_memcpy;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_drops_owner_write;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_drops_fill_race;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_drops_test;
  // Present replicas whose directory entry went away without a drop (the
  // owner gave the line up, or the L2 was invalidated).
  Statistics::UInt64MultiUnitStatsCounter l2_replica_released;
  // Present replicas that ended (dropped or released) without serving a read.
  Statistics::UInt64MultiUnitStatsCounter l2_replica_dead_drops;
  // Lines a replica fill evicted from home's L2, and how many of those were
  // migrated lines this bank owned (their data then lives in no L2).
  Statistics::UInt64MultiUnitStatsCounter l2_replica_fill_evictions;
  Statistics::UInt64MultiUnitStatsCounter l2_replica_fill_evicted_owned;

  // Chiplet link traffic, counted at the receiving bank, by message kind;
  // bytes are the packet sizes the SM interconnect would use (header only
  // for read requests, acks, nacks and control messages).
  Statistics::UInt64MultiUnitStatsCounter link_read_requests;
  Statistics::UInt64MultiUnitStatsCounter link_read_replies;
  Statistics::UInt64MultiUnitStatsCounter link_nacks;
  Statistics::UInt64MultiUnitStatsCounter link_writes;
  Statistics::UInt64MultiUnitStatsCounter link_write_acks;
  Statistics::UInt64MultiUnitStatsCounter link_write_forwards;
  Statistics::UInt64MultiUnitStatsCounter link_control;
  Statistics::UInt64MultiUnitStatsCounter link_bytes;
  // Classify a message as it is taken off a peer queue (before it may be
  // deleted), then count it once it is actually popped.
  enum link_msg_kind classify_link_arrival(const class mem_fetch *mf,
                                           bool reply_queue,
                                           unsigned *bytes) const;
  void record_link_arrival(enum link_msg_kind kind, unsigned bytes,
                           unsigned bank);

  // Load latency at the SM by the path the read took through the L2s
  // (-l2_migration_enabled), indexed by l2_read_path; unit 0 is unused.
  Statistics::UInt64MultiUnitStatsCounter l2_read_path_reads;
  Statistics::UInt64MultiUnitStatsCounter l2_read_path_latency;
  void record_read_path(const class mem_fetch *mf);

  // DRAM traffic per memory controller
  Statistics::UInt64MultiUnitStatsCounter dram_reads_per_mc;
  Statistics::UInt64MultiUnitStatsCounter dram_writes_per_mc;
};

#endif /*MEM_LATENCY_STAT_H*/
