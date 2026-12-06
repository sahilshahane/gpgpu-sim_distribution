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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cstdint>
#include <list>
#include <set>

#include "../abstract_hardware_model.h"
#include "../option_parser.h"
#include "../statwrapper.h"
#include "basic_components.h"
#include "dram.h"
#include "gpu-cache.h"
#include "gpu-sim.h"
#include "histogram.h"
#include "l2cache.h"
#include "l2cache_trace.h"
#include "mem_fetch.h"
#include "mem_latency_stat.h"
#include "shader.h"

mem_fetch *partition_mf_allocator::alloc(new_addr_type addr,
                                         mem_access_type type, unsigned size,
                                         bool wr, unsigned long long cycle,
                                         unsigned long long streamID) const {
  assert(wr);
  mem_access_t access(type, addr, size, wr, m_memory_config->gpgpu_ctx);
  mem_fetch *mf = new mem_fetch(access, NULL, streamID, WRITE_PACKET_SIZE, -1,
                                -1, -1, m_memory_config, cycle);
  return mf;
}

mem_fetch *partition_mf_allocator::alloc(
    new_addr_type addr, mem_access_type type, const active_mask_t &active_mask,
    const mem_access_byte_mask_t &byte_mask,
    const mem_access_sector_mask_t &sector_mask, unsigned size, bool wr,
    unsigned long long cycle, unsigned wid, unsigned sid, unsigned tpc,
    mem_fetch *original_mf, unsigned long long streamID) const {
  mem_access_t access(type, addr, size, wr, active_mask, byte_mask, sector_mask,
                      m_memory_config->gpgpu_ctx);
  mem_fetch *mf = new mem_fetch(access, NULL, streamID,
                                wr ? WRITE_PACKET_SIZE : READ_PACKET_SIZE, wid,
                                sid, tpc, m_memory_config, cycle, original_mf);
  return mf;
}
memory_partition_unit::memory_partition_unit(
    unsigned partition_id, const memory_config *config,
    class memory_stats_t *stats, class gpgpu_sim *gpu,
    std::vector<LatencyQueue<mem_fetch *>> &request_0_to_1,
    std::vector<LatencyQueue<mem_fetch *>> &request_1_to_0,
    std::vector<LatencyQueue<mem_fetch *>> &reply_0_to_1,
    std::vector<LatencyQueue<mem_fetch *>> &reply_1_to_0)
    : m_id(partition_id),
      m_config(config),
      m_stats(stats),
      m_arbitration_metadata(config),
      m_gpu(gpu) {
  unsigned partitions_per_chiplet =
      config->m_n_mem / config->m_address_mapping.get_n_chiplet_partition();
  m_chiplet_id = partition_id / partitions_per_chiplet;

  m_dram = new dram_t(m_id, m_config, m_stats, this, gpu);

  m_sub_partition = new memory_sub_partition
      *[m_config->m_n_sub_partition_per_memory_channel];
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    unsigned sub_partition_id =
        m_id * m_config->m_n_sub_partition_per_memory_channel + p;
    m_sub_partition[p] = new memory_sub_partition(
        sub_partition_id, m_config, stats, gpu, request_0_to_1, request_1_to_0,
        reply_0_to_1, reply_1_to_0);
    assert(m_sub_partition[p]->get_chiplet_id() == m_chiplet_id);
  }
}

void memory_partition_unit::handle_memcpy_to_gpu(
    size_t addr, unsigned global_subpart_id, mem_access_sector_mask_t mask) {
  unsigned p = global_sub_partition_id_to_local_id(global_subpart_id);
  std::string mystring = mask.to_string<char, std::string::traits_type,
                                        std::string::allocator_type>();
  MEMPART_DPRINTF(
      "Copy Engine Request Received For Address=%zx, local_subpart=%u, "
      "global_subpart=%u, sector_mask=%s \n",
      addr, p, global_subpart_id, mystring.c_str());
  m_sub_partition[p]->force_l2_tag_update(
      addr, m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle, mask);
}

memory_partition_unit::~memory_partition_unit() {
  delete m_dram;
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    delete m_sub_partition[p];
  }
  delete[] m_sub_partition;
}

memory_partition_unit::arbitration_metadata::arbitration_metadata(
    const memory_config *config)
    : m_last_borrower(config->m_n_sub_partition_per_memory_channel - 1),
      m_private_credit(config->m_n_sub_partition_per_memory_channel, 0),
      m_shared_credit(0) {
  // each sub partition get at least 1 credit for forward progress
  // the rest is shared among with other partitions
  m_private_credit_limit = 1;
  m_shared_credit_limit = config->gpgpu_frfcfs_dram_sched_queue_size +
                          config->gpgpu_dram_return_queue_size -
                          (config->m_n_sub_partition_per_memory_channel - 1);
  if (config->seperate_write_queue_enabled)
    m_shared_credit_limit += config->gpgpu_frfcfs_dram_write_queue_size;
  if (config->gpgpu_frfcfs_dram_sched_queue_size == 0 or
      config->gpgpu_dram_return_queue_size == 0) {
    m_shared_credit_limit =
        0;  // no limit if either of the queue has no limit in size
  }
  assert(m_shared_credit_limit >= 0);
}

bool memory_partition_unit::arbitration_metadata::has_credits(
    int inner_sub_partition_id) const {
  int spid = inner_sub_partition_id;
  if (m_private_credit[spid] < m_private_credit_limit) {
    return true;
  } else if (m_shared_credit_limit == 0 ||
             m_shared_credit < m_shared_credit_limit) {
    return true;
  } else {
    return false;
  }
}

void memory_partition_unit::arbitration_metadata::borrow_credit(
    int inner_sub_partition_id) {
  int spid = inner_sub_partition_id;
  if (m_private_credit[spid] < m_private_credit_limit) {
    m_private_credit[spid] += 1;
  } else if (m_shared_credit_limit == 0 ||
             m_shared_credit < m_shared_credit_limit) {
    m_shared_credit += 1;
  } else {
    assert(0 && "DRAM arbitration error: Borrowing from depleted credit!");
  }
  m_last_borrower = spid;
}

void memory_partition_unit::arbitration_metadata::return_credit(
    int inner_sub_partition_id) {
  int spid = inner_sub_partition_id;
  if (m_private_credit[spid] > 0) {
    m_private_credit[spid] -= 1;
  } else {
    m_shared_credit -= 1;
  }
  assert((m_shared_credit >= 0) &&
         "DRAM arbitration error: Returning more than available credits!");
}

void memory_partition_unit::arbitration_metadata::print(FILE *fp) const {
  fprintf(fp, "private_credit = ");
  for (unsigned p = 0; p < m_private_credit.size(); p++) {
    fprintf(fp, "%d ", m_private_credit[p]);
  }
  fprintf(fp, "(limit = %d)\n", m_private_credit_limit);
  fprintf(fp, "shared_credit = %d (limit = %d)\n", m_shared_credit,
          m_shared_credit_limit);
}

bool memory_partition_unit::busy() const {
  bool busy = false;
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    if (m_sub_partition[p]->busy()) {
      busy = true;
    }
  }
  return busy;
}

void memory_partition_unit::cache_cycle(unsigned cycle) {
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    m_sub_partition[p]->cache_cycle(cycle);
  }
}

void memory_partition_unit::visualizer_print(gzFile visualizer_file) const {
  m_dram->visualizer_print(visualizer_file);
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    m_sub_partition[p]->visualizer_print(visualizer_file);
  }
}

// determine whether a given subpartition can issue to DRAM
bool memory_partition_unit::can_issue_to_dram(int inner_sub_partition_id) {
  int spid = inner_sub_partition_id;
  bool sub_partition_contention = m_sub_partition[spid]->dram_L2_queue_full();
  bool has_dram_resource = m_arbitration_metadata.has_credits(spid);

  MEMPART_DPRINTF(
      "sub partition %d sub_partition_contention=%c has_dram_resource=%c\n",
      spid, (sub_partition_contention) ? 'T' : 'F',
      (has_dram_resource) ? 'T' : 'F');

  return (has_dram_resource && !sub_partition_contention);
}

int memory_partition_unit::global_sub_partition_id_to_local_id(
    int global_sub_partition_id) const {
  return (global_sub_partition_id -
          m_id * m_config->m_n_sub_partition_per_memory_channel);
}

void memory_partition_unit::simple_dram_model_cycle() {
  // pop completed memory request from dram and push it to dram-to-L2 queue
  // of the original sub partition

  unsigned dram_cycles = m_config->simple_dram_clock_multiplier;
  for (unsigned c = 0; c < dram_cycles; c++) {
    if (m_dram_latency_queue.empty()) break;
    if (((m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle) >=
         m_dram_latency_queue.front().ready_cycle)) {
      mem_fetch *mf_return = m_dram_latency_queue.front().req;
      if (mf_return->get_access_type() != L1_WRBK_ACC &&
          mf_return->get_access_type() != L2_WRBK_ACC) {
        mf_return->set_reply();
        unsigned dest_global_spid = mf_return->get_sub_partition_id();
        int dest_spid = global_sub_partition_id_to_local_id(dest_global_spid);
        assert(m_sub_partition[dest_spid]->get_id() == dest_global_spid);
        if (!m_sub_partition[dest_spid]->dram_L2_queue_full()) {
          // Update stats for simple dram when request is actually dequeued
          m_stats->memlatstat_dram_access(mf_return);
          if (mf_return->get_access_type() == L1_WRBK_ACC) {
            m_sub_partition[dest_spid]->set_done(mf_return);
            delete mf_return;
          } else {
            m_sub_partition[dest_spid]->dram_L2_queue_push(mf_return);
            mf_return->set_status(
                IN_PARTITION_DRAM_TO_L2_QUEUE,
                m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
            m_arbitration_metadata.return_credit(dest_spid);
            MEMPART_DPRINTF(
                "mem_fetch request %p return from dram to sub partition %d\n",
                mf_return, dest_spid);
          }
          m_dram_latency_queue.pop_front();
        } else {
          break;
        }
      } else {
        // Update stats for simple dram when request is actually dequeued
        m_stats->memlatstat_dram_access(mf_return);
        this->set_done(mf_return);
        delete mf_return;
        m_dram_latency_queue.pop_front();
      }
    } else {
      // The front of the DRAM latency queue is not ready yet, so we cannot
      // process any more requests in this cycle
      break;
    }
  }

  // mem_fetch *mf = m_sub_partition[spid]->L2_dram_queue_top();
  // if( !m_dram->full(mf->is_write()) ) {
  // L2->DRAM queue to DRAM latency queue
  // Arbitrate among multiple L2 subpartitions
  int last_issued_partition = m_arbitration_metadata.last_borrower();
  unsigned processed = 0;
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    int spid = (p + last_issued_partition + 1) %
               m_config->m_n_sub_partition_per_memory_channel;
    if (!m_sub_partition[spid]->L2_dram_queue_empty() &&
        can_issue_to_dram(spid)) {
      mem_fetch *mf = m_sub_partition[spid]->L2_dram_queue_top();
      if (m_dram->full(mf->is_write())) {
        continue;
      }

      m_sub_partition[spid]->L2_dram_queue_pop();
      MEMPART_DPRINTF(
          "Issue mem_fetch request %p from sub partition %d to dram\n", mf,
          spid);
      dram_delay_t d;
      d.req = mf;
      d.ready_cycle = m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle +
                      m_config->dram_latency;
      m_dram_latency_queue.push_back(d);
      mf->set_status(IN_PARTITION_DRAM_LATENCY_QUEUE,
                     m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
      m_arbitration_metadata.borrow_credit(spid);
      processed++;
      if (processed >= dram_cycles) {
        break;  // the DRAM should only accept these request per cycle
      }
    }
  }
  //}
}

void memory_partition_unit::dram_cycle() {
  // pop completed memory request from dram and push it to dram-to-L2 queue
  // of the original sub partition
  mem_fetch *mf_return = m_dram->return_queue_top();
  if (mf_return) {
    unsigned dest_global_spid = mf_return->get_sub_partition_id();
    int dest_spid = global_sub_partition_id_to_local_id(dest_global_spid);
    assert(m_sub_partition[dest_spid]->get_id() == dest_global_spid);
    if (!m_sub_partition[dest_spid]->dram_L2_queue_full()) {
      if (mf_return->get_access_type() == L1_WRBK_ACC) {
        m_sub_partition[dest_spid]->set_done(mf_return);
        delete mf_return;
      } else {
        m_sub_partition[dest_spid]->dram_L2_queue_push(mf_return);
        mf_return->set_status(IN_PARTITION_DRAM_TO_L2_QUEUE,
                              m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
        m_arbitration_metadata.return_credit(dest_spid);
        MEMPART_DPRINTF(
            "mem_fetch request %p return from dram to sub partition %d\n",
            mf_return, dest_spid);
      }
      m_dram->return_queue_pop();
    }
  } else {
    m_dram->return_queue_pop();
  }

  m_dram->cycle();
  m_dram->dram_log(SAMPLELOG);

  // mem_fetch *mf = m_sub_partition[spid]->L2_dram_queue_top();
  // if( !m_dram->full(mf->is_write()) ) {
  // L2->DRAM queue to DRAM latency queue
  // Arbitrate among multiple L2 subpartitions
  int last_issued_partition = m_arbitration_metadata.last_borrower();
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    int spid = (p + last_issued_partition + 1) %
               m_config->m_n_sub_partition_per_memory_channel;
    if (!m_sub_partition[spid]->L2_dram_queue_empty() &&
        can_issue_to_dram(spid)) {
      mem_fetch *mf = m_sub_partition[spid]->L2_dram_queue_top();
      if (m_dram->full(mf->is_write())) break;

      m_sub_partition[spid]->L2_dram_queue_pop();
      MEMPART_DPRINTF(
          "Issue mem_fetch request %p from sub partition %d to dram\n", mf,
          spid);
      dram_delay_t d;
      d.req = mf;
      d.ready_cycle = m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle +
                      m_config->dram_latency;
      m_dram_latency_queue.push_back(d);
      mf->set_status(IN_PARTITION_DRAM_LATENCY_QUEUE,
                     m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
      m_arbitration_metadata.borrow_credit(spid);
      break;  // the DRAM should only accept one request per cycle
    }
  }
  //}

  // DRAM latency queue
  if (!m_dram_latency_queue.empty() &&
      ((m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle) >=
       m_dram_latency_queue.front().ready_cycle) &&
      !m_dram->full(m_dram_latency_queue.front().req->is_write())) {
    mem_fetch *mf = m_dram_latency_queue.front().req;
    m_dram_latency_queue.pop_front();
    m_dram->push(mf);
  }
}

void memory_partition_unit::set_done(mem_fetch *mf) {
  unsigned global_spid = mf->get_sub_partition_id();
  int spid = global_sub_partition_id_to_local_id(global_spid);
  assert(m_sub_partition[spid]->get_id() == global_spid);
  if (mf->get_access_type() == L1_WRBK_ACC ||
      mf->get_access_type() == L2_WRBK_ACC) {
    m_arbitration_metadata.return_credit(spid);
    MEMPART_DPRINTF(
        "mem_fetch request %p return from dram to sub partition %d\n", mf,
        spid);
  }
  m_sub_partition[spid]->set_done(mf);
}

void memory_partition_unit::set_dram_power_stats(
    unsigned &n_cmd, unsigned &n_activity, unsigned &n_nop, unsigned &n_act,
    unsigned &n_pre, unsigned &n_rd, unsigned &n_wr, unsigned &n_wr_WB,
    unsigned &n_req) const {
  m_dram->set_dram_power_stats(n_cmd, n_activity, n_nop, n_act, n_pre, n_rd,
                               n_wr, n_wr_WB, n_req);
}

void memory_partition_unit::print(FILE *fp) const {
  fprintf(fp, "Memory Partition %u: \n", m_id);
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    m_sub_partition[p]->print(fp);
  }
  fprintf(fp, "In Dram Latency Queue (total = %zd): \n",
          m_dram_latency_queue.size());
  for (std::list<dram_delay_t>::const_iterator mf_dlq =
           m_dram_latency_queue.begin();
       mf_dlq != m_dram_latency_queue.end(); ++mf_dlq) {
    mem_fetch *mf = mf_dlq->req;
    fprintf(fp, "Ready @ %llu - ", mf_dlq->ready_cycle);
    if (mf)
      mf->print(fp);
    else
      fprintf(fp, " <NULL mem_fetch?>\n");
  }
  m_dram->print(fp);
}

memory_sub_partition::memory_sub_partition(
    unsigned sub_partition_id, const memory_config *config,
    class memory_stats_t *stats, class gpgpu_sim *gpu,
    std::vector<LatencyQueue<mem_fetch *>> &request_0_to_1,
    std::vector<LatencyQueue<mem_fetch *>> &request_1_to_0,
    std::vector<LatencyQueue<mem_fetch *>> &reply_0_to_1,
    std::vector<LatencyQueue<mem_fetch *>> &reply_1_to_0) {
  m_id = sub_partition_id;
  m_config = config;
  m_line_counter = cache_line_counter(config->l2_line_counter_max);
  m_in_l2_access = false;
  m_in_replica_fill = false;
  m_replica_serve_seq = 0;
  m_stats = stats;
  m_gpu = gpu;
  m_memcpy_cycle_offset = 0;
  m_chiplet_id = sub_partition_id / config->m_n_sub_partition_per_chiplet;
  uint32_t local_sub_partition_id =
      sub_partition_id % config->m_n_sub_partition_per_chiplet;
  m_chiplet_icnt.init(m_chiplet_id, local_sub_partition_id, request_0_to_1,
                      request_1_to_0, reply_0_to_1, reply_1_to_0);

  if (gpu->getShaderCoreConfig()->n_chiplet == 1) {
    m_chiplet_disabled = true;
  } else {
    m_chiplet_disabled = false;
  }

  assert(m_id < m_config->m_n_mem_sub_partition);

  char L2c_name[32];
  snprintf(L2c_name, 32, "L2_bank_%03d", m_id);
  m_L2interface = new L2interface(this);
  m_chiplet_interface = new Chipletinterface(this);
  m_mf_allocator = new partition_mf_allocator(config);

  if (!m_config->m_L2_config.disabled())
    m_L2cache = new l2_cache(L2c_name, m_config->m_L2_config, -1, -1,
                             m_L2interface, m_chiplet_interface, m_mf_allocator,
                             IN_PARTITION_L2_MISS_QUEUE, gpu, L2_GPU_CACHE,
                             m_id, m_chiplet_id, stats);

  if (m_config->l2_line_counter_enabled) {
    assert(!m_config->m_L2_config.disabled() &&
           "-l2_line_counter_enabled needs an L2 cache");
    // Reads are stamped with their line's alloc time when accepted, which
    // needs the line allocated at miss time.
    assert(m_config->m_L2_config.m_alloc_policy == ON_MISS &&
           "-l2_line_counter_enabled needs an allocate-on-miss L2");
    // A texture-only L2 lets other replies bypass it; they were never L2
    // accesses and must not be counted.
    assert(!m_config->m_L2_texure_only &&
           "-l2_line_counter_enabled needs a non-texture-only L2");
    // The tag array erases a line's entry on eviction and starts new lines
    // at 0, so the counter only ever holds lines resident in this bank.
    m_L2cache->set_line_counter(&m_line_counter);
  }

  if (m_config->l2_migration_enabled) {
    // memory_config checked the chiplet count, L2 and line counter.
    assert(!m_chiplet_disabled &&
           "-l2_migration_enabled needs more than one chiplet");
    assert(m_config->l2_line_counter_enabled);
    const unsigned dir_sets =
        m_config->l2_migration_dir_entries / m_config->l2_migration_dir_assoc;
    m_migration_dir = migration_directory(
        dir_sets, m_config->l2_migration_dir_assoc,
        m_config->m_L2_config.get_line_sz(), m_config->n_chiplet);
    assert(m_migration_dir.capacity() == m_config->l2_migration_dir_entries);
    // Owners learn about their evictions through this hook (Sec. III-B (1)).
    m_L2cache->set_evict_hook(
        [this](new_addr_type block_addr, const evicted_block_info *dirty) {
          on_l2_line_evicted(block_addr, dirty);
        });
  }

  unsigned int icnt_L2;
  unsigned int L2_dram;
  unsigned int dram_L2;
  unsigned int L2_icnt;
  sscanf(m_config->gpgpu_L2_queue_config, "%u:%u:%u:%u", &icnt_L2, &L2_dram,
         &dram_L2, &L2_icnt);
  m_icnt_L2_queue = new fifo_pipeline<mem_fetch>("icnt-to-L2", 0, icnt_L2);
  m_L2_dram_queue = new fifo_pipeline<mem_fetch>("L2-to-dram", 0, L2_dram);
  m_dram_L2_queue = new fifo_pipeline<mem_fetch>("dram-to-L2", 0, dram_L2);
  m_L2_icnt_queue = new fifo_pipeline<mem_fetch>("L2-to-icnt", 0, L2_icnt);
  wb_addr = -1;

  // Initialize the LRC if enabled
  if (m_config->lrc_enabled) {
    m_lrc = new L2RequestCoalescer(m_config->lrc_max_entries,
                                   m_config->lrc_max_merged);
  } else {
    m_lrc = nullptr;
  }
}

memory_sub_partition::~memory_sub_partition() {
  for (mem_fetch *msg : m_migration_msg_queue) delete msg;
  m_migration_msg_queue.clear();
  for (mem_fetch *msg : m_deferred_owner_invs) delete msg;
  m_deferred_owner_invs.clear();
  for (mem_fetch *wb : m_flush_writebacks) delete wb;
  m_flush_writebacks.clear();
  delete m_lrc;
  delete m_icnt_L2_queue;
  delete m_L2_dram_queue;
  delete m_dram_L2_queue;
  delete m_L2_icnt_queue;
  delete m_L2cache;
  delete m_L2interface;
}

void memory_sub_partition::cache_cycle(unsigned cycle) {
  if (m_config->l2_replication_check && cycle % 1024 == 0) {
    check_replication_invariants();
  }
  if (m_config->l2_replication_test_drop_period &&
      cycle % m_config->l2_replication_test_drop_period == 0) {
    // Testing only: drop the first present replica found.
    assert(m_config->l2_replication_enabled);
    for (const migration_directory::entry_t &c :
         m_migration_dir.all_entries()) {
      if (c.valid && c.replica == migration_directory::REPLICA_PRESENT) {
        drop_replica(m_migration_dir.entry(c.block_addr), c.block_addr,
                     REPLICA_DROP_TEST);
        break;
      }
    }
  }
  // L2 fill responses
  if (!m_config->m_L2_config.disabled()) {
    if (m_L2cache->access_ready() && !m_L2_icnt_queue->full()) {
      mem_fetch *mf = m_L2cache->next_access();
      if (mf->get_access_type() !=
          L2_WR_ALLOC_R) {  // Don't pass write allocate read request back to
                            // upper level cache
        mf->set_reply();
        mf->set_status(IN_PARTITION_L2_TO_ICNT_QUEUE,
                       m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
        m_L2_icnt_queue->push(mf);
      } else {
        if (m_config->m_L2_config.m_write_alloc_policy == FETCH_ON_WRITE) {
          mem_fetch *original_wr_mf = mf->get_original_wr_mf();
          assert(original_wr_mf);
          original_wr_mf->set_reply();
          original_wr_mf->set_status(
              IN_PARTITION_L2_TO_ICNT_QUEUE,
              m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
          m_L2_icnt_queue->push(original_wr_mf);
        }
        m_request_tracker.erase(mf);
        delete mf;
      }
    }
  }

  // DRAM to L2 (texture) and icnt (not texture)
  if (!m_dram_L2_queue->empty()) {
    mem_fetch *mf = m_dram_L2_queue->top();
    if (!m_config->m_L2_config.disabled() && m_L2cache->waiting_for_fill(mf)) {
      if (m_L2cache->fill_port_free()) {
        mf->set_status(IN_PARTITION_L2_FILL_QUEUE,
                       m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
        // A fill of a peer-homed line came from the peer chiplet. Note what
        // was filled first: with sector MSHRs fill() may delete mf.
        const bool remote_fill = m_config->l2_migration_enabled &&
                                 mf->get_dest_chiplet() != m_chiplet_id;
        const bool migrated = mf->is_migrated_reply();
        assert(!migrated || remote_fill);
        mem_fetch *filled =
            (m_config->m_L2_config.get_mshr_type() == SECTOR_ASSOC)
                ? mf->get_original_mf()
                : mf;
        assert(filled);
        const new_addr_type fill_addr = filled->get_addr();
        const mem_access_sector_mask_t fill_mask =
            filled->get_access_sector_mask();
        m_L2cache->fill(mf, m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle +
                                m_memcpy_cycle_offset);
        m_dram_L2_queue->pop();
        if (remote_fill) after_remote_fill(fill_addr, fill_mask, migrated);
      }
    } else if (!m_L2_icnt_queue->full()) {
      if (mf->is_write() && mf->get_type() == WRITE_ACK)
        mf->set_status(IN_PARTITION_L2_TO_ICNT_QUEUE,
                       m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
      m_L2_icnt_queue->push(mf);
      m_dram_L2_queue->pop();
    }
  }

  // Flushed dirty lines enter the miss queue one per cycle, as it has room
  if (!m_flush_writebacks.empty() && m_L2cache->miss_queue_has_room()) {
    m_L2cache->queue_writeback(m_flush_writebacks.front(),
                               m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
    m_flush_writebacks.pop_front();
  }

  // prior L2 misses inserted into m_L2_dram_queue here
  if (!m_config->m_L2_config.disabled()) m_L2cache->cycle();

  // Directory invalidations from evictions of migrated lines this L2 owns
  while (!m_migration_msg_queue.empty() &&
         !m_chiplet_icnt.to_peer_request()->full()) {
    m_chiplet_icnt.to_peer_request()->push(m_migration_msg_queue.front());
    m_migration_msg_queue.pop_front();
  }

  // Owner invalidations deferred earlier, oldest first. One for a block
  // stays behind any older one for the same block, so they apply in order.
  for (auto it = m_deferred_owner_invs.begin();
       it != m_deferred_owner_invs.end();) {
    mem_fetch *msg = *it;
    assert(msg->get_type() == MIGRATION_OWNER_INV);
    bool older_same_block = false;
    for (auto o = m_deferred_owner_invs.begin(); o != it; ++o) {
      if ((*o)->get_addr() == msg->get_addr()) {
        older_same_block = true;
        break;
      }
    }
    if (!older_same_block && apply_migration_message(msg)) {
      it = m_deferred_owner_invs.erase(it);
      delete msg;
    } else {
      ++it;
    }
  }

  // new L2 texture accesses and/or non-texture accesses
  mem_fetch *mf = nullptr;

  // Alternate priority each call to balance latency
  bool prioritize_chiplet = (cycle % 2 == 0);
  bool from_icnt = false;
  // Writes released by a replica ack go first, in order, so nothing newer
  // to their line overtakes them.
  const bool replay = !m_replica_replay.empty();

  if (replay) {
    assert(m_config->l2_replication_enabled);
    mf = m_replica_replay.front().mf;
    from_icnt = m_replica_replay.front().from_icnt;
  } else if (prioritize_chiplet) {
    mf = get_chiplet_req();
    if (!mf && !m_icnt_L2_queue->empty()) {
      mf = m_icnt_L2_queue->top();
      from_icnt = true;
    }
  } else {
    if (!m_icnt_L2_queue->empty()) {
      mf = m_icnt_L2_queue->top();
      from_icnt = true;
    }
    if (!mf) mf = get_chiplet_req();
  }

  // A message from the peer is classified now (it may be deleted before it
  // is popped) and counted when popped.
  enum link_msg_kind link_kind = LINK_CONTROL;
  unsigned link_bytes = 0;
  const bool from_peer = mf && !replay && !from_icnt;
  if (from_peer) {
    link_kind = m_stats->classify_link_arrival(mf, false, &link_bytes);
  }
  auto pop_peer_request = [&]() {
    assert(from_peer);
    m_chiplet_icnt.from_peer_request()->pop();
    m_stats->record_link_arrival(link_kind, link_bytes, m_id);
  };

  // Takes mf off the input it came from.
  auto pop_input = [&]() {
    if (replay) {
      m_replica_replay.pop_front();
    } else if (from_icnt) {
      m_icnt_L2_queue->pop();
    } else {
      pop_peer_request();
    }
  };

  enum migration_route route = MIGRATION_NOT_HANDLED;
  if (mf) {
    if (mf->is_migration_message()) {
      assert(!replay);
      assert(m_config->l2_migration_enabled);
      assert(!from_icnt && "migration message from this chiplet's SMs");
      // An owner invalidation that cannot apply yet must not wait at the
      // queue head: the fill it waits for can be a reply to a request stuck
      // behind the peer's own blocked head, and the two banks then deadlock.
      // It is set aside instead, behind any older one for the same block.
      if (mf->get_type() == MIGRATION_OWNER_INV &&
          owner_inv_deferred_for(mf->get_addr())) {
        m_deferred_owner_invs.push_back(mf);
        ++m_stats->l2_migration_owner_invs_deferred[m_id];
      } else if (apply_migration_message(mf)) {
        delete mf;
      } else {
        assert(mf->get_type() == MIGRATION_OWNER_INV &&
               "only owner invalidations wait");
        m_deferred_owner_invs.push_back(mf);
        ++m_stats->l2_migration_owner_invs_deferred[m_id];
      }
      pop_peer_request();
    } else if (m_config->l2_replication_enabled && !replay &&
               replica_write_must_wait(mf)) {
      // A write to an owned line home holds a replica of: it waits for home
      // to take the update (released writes come back through replay).
      park_replica_write(mf, from_icnt);
      pop_input();
    } else if (m_config->l2_migration_enabled &&
               (route = route_migration_access(mf, from_icnt)) !=
                   MIGRATION_NOT_HANDLED) {
      if (route == MIGRATION_CONSUMED) pop_input();
      // else MIGRATION_STALL: retry next cycle
    } else if (mf->get_type() == WRITE_FORWARD) {
      // pseudo-coherence update from other chiplet, directly update L2 tag.
      assert(!replay);
      assert(mf->is_write());
      assert(from_icnt == false);  // can only come from chiplet
      new_addr_type addr = mf->get_addr();
      mem_access_sector_mask_t sector_mask = mf->get_access_sector_mask();
      // A line that migrated lives at its owner only: home takes no copy.
      // (Only home has directory entries for its lines.)
      if (m_config->l2_migration_enabled &&
          m_migration_dir.contains(m_config->m_L2_config.block_addr(addr))) {
        assert(m_config->get_dest_chiplet(addr) == m_chiplet_id);
        ++m_stats->l2_migration_write_forwards_dropped[m_id];
      } else {
        force_l2_tag_update(addr, cycle, sector_mask);
      }
      pop_peer_request();
      delete mf;
    } else if (!m_config->m_L2_config.disabled() &&
               ((m_config->m_L2_texure_only && mf->istexture()) ||
                (!m_config->m_L2_texure_only))) {
      // L2 is enabled and access is for L2
      bool output_full = m_L2_icnt_queue->full();
      bool port_free = m_L2cache->data_port_free();
      // A store into a line this L2 owns as its migrated owner stays here: it
      // sends no write forward (home would get a second copy). This covers
      // the owner's own stores and the stores home forwarded to it.
      const bool owned_store = m_config->l2_migration_enabled &&
                               mf->is_write() &&
                               owns_migrated_line(mf->get_addr());
      // route_migration_write() only lets a dir-forwarded store through at
      // the owner when it owns the line.
      assert(!mf->is_dir_forwarded() || !mf->is_write() || owned_store);
      const bool no_write_forward =
          mf->is_write() && write_forward_suppressed(mf, owned_store);
      // can only accept write if request queue has space for write forward
      bool interchip_free = !mf->is_write() || no_write_forward ||
                            !m_chiplet_icnt.to_peer_request()->full();
      if (!interchip_free) {
        ++m_stats->chiplet_write_fail[m_id];
      }
      if (!output_full && port_free && interchip_free) {
        bool accepted = false;
        std::list<cache_event> events;
        assert(!m_in_l2_access && m_owned_evicted_in_access.empty());
        // What the tags hold before the access: access() reports a read
        // merged into a pending fill (HIT_RESERVED) as a MISS.
        const bool sm_read = m_config->l2_migration_enabled && from_icnt &&
                             !mf->is_write() && !mf->isatomic();
        const enum cache_request_status pre_probe =
            sm_read ? m_L2cache->probe_status(mf) : RESERVATION_FAIL;
        m_in_l2_access = true;
        enum cache_request_status status =
            m_L2cache->access(mf->get_addr(), mf,
                              m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle +
                                  m_memcpy_cycle_offset,
                              events);
        m_in_l2_access = false;
        // An owned line this access evicted takes its dirty data home.
        if (m_config->l2_migration_enabled) redirect_owned_writebacks_home();
        bool write_sent = was_write_sent(events);
        bool read_sent = was_read_sent(events);
        MEM_SUBPART_DPRINTF("Probing L2 cache Address=%llx, status=%u\n",
                            mf->get_addr(), status);

        // Every read the L2 accepts at its home bank (hit or miss) owes one
        // counter update, applied when its reply actually leaves the bank in
        // pop(): right away for a hit, after the fill for a miss.
        if (status != RESERVATION_FAIL) record_line_counter_read(mf, from_icnt);
        if (m_config->l2_replication_check && status != RESERVATION_FAIL &&
            (mf->is_write() || mf->isatomic()) &&
            mf->get_dest_chiplet() != m_chiplet_id &&
            owns_migrated_line(mf->get_addr())) {
          check_owner_write(mf);
        }

        // route_migration_read() only lets a dir-forwarded read through at
        // the owner when it hits, and nothing changed the L2 since.
        if (mf->is_dir_forwarded()) {
          assert(!from_icnt);
          if (mf->is_write()) {
            // route_migration_write() found the owned line resident, so the
            // store hit it or wrote a sector it lacked (no fetch: lazy fetch
            // on read; access() reports that as a MISS). Either way it
            // stayed in the owned line, which it cannot have evicted.
            assert(owned_store && owns_migrated_line(mf->get_addr()) &&
                   "owner lost its line to a store it was to serve");
            if (status != RESERVATION_FAIL) {
              ++m_stats->l2_migration_owner_writes[m_id];
            }
          } else {
            assert(status == HIT && "owner missed a read it was to serve");
            ++m_stats->l2_migration_owner_hits[m_id];
            if (!mf->isatomic()) mf->set_l2_read_path(L2_PATH_FWD_OWNER_HIT);
          }
        } else if (owned_store && status != RESERVATION_FAIL) {
          assert(from_icnt && mf->get_src_chiplet() == m_chiplet_id);
          ++m_stats->l2_migration_owner_local_writes[m_id];
        }
        if (sm_read && status != RESERVATION_FAIL) {
          note_sm_read_access(mf, pre_probe, status);
        }

        if (status == HIT) {
          if (!write_sent) {
            // L2 cache replies
            assert(!read_sent);
            if (mf->get_access_type() == L1_WRBK_ACC) {
              m_request_tracker.erase(mf);
              delete mf;
            } else {
              mf->set_reply();
              mf->set_status(IN_PARTITION_L2_TO_ICNT_QUEUE,
                             m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
              m_L2_icnt_queue->push(mf);
            }
            accepted = true;
          } else {
            assert(write_sent);
            accepted = true;
          }
        } else if (status != RESERVATION_FAIL) {
          if (!m_chiplet_disabled && mf->is_write()) {
            if (!no_write_forward) {
              forward_write_to_peer_chiplet(mf);
            } else if (!owned_store) {
              ++m_stats->l2_migration_write_forwards_skipped[m_id];
            }
          }
          if (mf->is_write() &&
              (m_config->m_L2_config.m_write_alloc_policy == FETCH_ON_WRITE ||
               m_config->m_L2_config.m_write_alloc_policy ==
                   LAZY_FETCH_ON_READ) &&
              !was_writeallocate_sent(events)) {
            if (mf->get_access_type() == L1_WRBK_ACC) {
              m_request_tracker.erase(mf);
              delete mf;
            } else if (m_config->m_L2_config.get_write_policy() == WRITE_BACK) {
              mf->set_reply();
              mf->set_status(IN_PARTITION_L2_TO_ICNT_QUEUE,
                             m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
              m_L2_icnt_queue->push(mf);
            }
          }
          // L2 cache accepted request
          accepted = true;
        } else {
          assert(!write_sent);
          assert(!read_sent);
          // L2 cache lock-up: will try again next cycle
        }
        if (accepted) pop_input();
      }
    } else if (!m_L2_dram_queue->full()) {
      // L2 is disabled or non-texture access to texture-only L2
      mf->set_status(IN_PARTITION_L2_TO_DRAM_QUEUE,
                     m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
      m_L2_dram_queue->push(mf);
      pop_input();
    }
  }

  // ROP delay queue
  if (!m_rop.empty() && (cycle >= m_rop.front().ready_cycle) &&
      !m_icnt_L2_queue->full()) {
    mem_fetch *mf = m_rop.front().req;
    m_rop.pop();
    m_icnt_L2_queue->push(mf);
    mf->set_status(IN_PARTITION_ICNT_TO_L2_QUEUE,
                   m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
  }
}

bool memory_sub_partition::full() const { return m_icnt_L2_queue->full(); }

bool memory_sub_partition::lrc_full() const {
  return m_lrc != nullptr && m_lrc->full();
}

bool memory_sub_partition::full(unsigned size) const {
  return m_icnt_L2_queue->is_avilable_size(size);
}

bool memory_sub_partition::lrc_full(unsigned size) const {
  return m_lrc != nullptr && m_lrc->full(size);
}

bool memory_sub_partition::L2_dram_queue_empty() const {
  return m_L2_dram_queue->empty();
}

class mem_fetch *memory_sub_partition::L2_dram_queue_top() const {
  return m_L2_dram_queue->top();
}

void memory_sub_partition::L2_dram_queue_pop() { m_L2_dram_queue->pop(); }

bool memory_sub_partition::dram_L2_queue_full() const {
  return m_dram_L2_queue->full();
}

void memory_sub_partition::dram_L2_queue_push(class mem_fetch *mf) {
  m_dram_L2_queue->push(mf);
}

void memory_sub_partition::print_cache_stat(unsigned &accesses,
                                            unsigned &misses) const {
  FILE *fp = stdout;
  if (!m_config->m_L2_config.disabled()) m_L2cache->print(fp, accesses, misses);
}

void memory_sub_partition::print(FILE *fp) const {
  if (!m_request_tracker.empty()) {
    fprintf(fp, "Memory Sub Parition %u: pending memory requests:\n", m_id);
    for (auto r = m_request_tracker.begin(); r != m_request_tracker.end();
         ++r) {
      mem_fetch *mf = *r;
      if (mf)
        mf->print(fp);
      else
        fprintf(fp, " <NULL mem_fetch?>\n");
    }
  }
  if (!m_config->m_L2_config.disabled()) m_L2cache->display_state(fp);
}

void memory_stats_t::visualizer_print(gzFile visualizer_file) {
  gzprintf(visualizer_file, "Ltwowritemiss: %d\n", L2_write_miss);
  gzprintf(visualizer_file, "Ltwowritehit: %d\n", L2_write_hit);
  gzprintf(visualizer_file, "Ltworeadmiss: %d\n", L2_read_miss);
  gzprintf(visualizer_file, "Ltworeadhit: %d\n", L2_read_hit);
  clear_L2_stats_pw();

  if (num_mfs)
    gzprintf(visualizer_file, "averagemflatency: %lld\n",
             mf_total_lat / num_mfs);
}

void memory_stats_t::clear_L2_stats_pw() {
  L2_write_miss = 0;
  L2_write_hit = 0;
  L2_read_miss = 0;
  L2_read_hit = 0;
}

void gpgpu_sim::print_dram_stats(FILE *fout) const {
  unsigned cmd = 0;
  unsigned activity = 0;
  unsigned nop = 0;
  unsigned act = 0;
  unsigned pre = 0;
  unsigned rd = 0;
  unsigned wr = 0;
  unsigned wr_WB = 0;
  unsigned req = 0;
  unsigned tot_cmd = 0;
  unsigned tot_nop = 0;
  unsigned tot_act = 0;
  unsigned tot_pre = 0;
  unsigned tot_rd = 0;
  unsigned tot_wr = 0;
  unsigned tot_req = 0;

  for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
    m_memory_partition_unit[i]->set_dram_power_stats(cmd, activity, nop, act,
                                                     pre, rd, wr, wr_WB, req);
    tot_cmd += cmd;
    tot_nop += nop;
    tot_act += act;
    tot_pre += pre;
    tot_rd += rd;
    tot_wr += wr + wr_WB;
    tot_req += req;
  }
  fprintf(fout, "gpgpu_n_dram_reads = %d\n", tot_rd);
  fprintf(fout, "gpgpu_n_dram_writes = %d\n", tot_wr);
  fprintf(fout, "gpgpu_n_dram_activate = %d\n", tot_act);
  fprintf(fout, "gpgpu_n_dram_commands = %d\n", tot_cmd);
  fprintf(fout, "gpgpu_n_dram_noops = %d\n", tot_nop);
  fprintf(fout, "gpgpu_n_dram_precharges = %d\n", tot_pre);
  fprintf(fout, "gpgpu_n_dram_requests = %d\n", tot_req);
}

unsigned memory_sub_partition::flushL2() {
  if (m_config->m_L2_config.disabled()) return 0;
  assert(!m_in_l2_access);
  std::vector<evicted_block_info> dirty_lines;
  const unsigned n_dirty = m_L2cache->flush(&dirty_lines);
  assert(n_dirty == dirty_lines.size());
  const unsigned long long cycle =
      m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
  for (const evicted_block_info &dirty : dirty_lines) {
    const new_addr_type block = dirty.m_block_addr;
    assert(block == m_config->m_L2_config.block_addr(block));
    assert(dirty.m_modified_size > 0 && dirty.m_sector_mask.any());
    if (m_config->l2_migration_enabled && m_owned_migrated.count(block)) {
      // A migrated line this L2 owns: its data goes to home DRAM over the
      // chiplet link, and home drops its directory entry.
      on_l2_line_evicted(block, &dirty);
      assert(!m_owned_migrated.count(block));
      continue;
    }
    // Stores to a peer-homed line this L2 does not own go to its home
    // (send_to_home()), so with migration on only home lines are dirty here.
    // Without migration a store writes locally, and so does this writeback,
    // like an eviction's (l2_cache::cycle()).
    assert(!m_config->l2_migration_enabled ||
           m_config->get_dest_chiplet(block) == m_chiplet_id);
    // Same shape as the L2's own eviction writeback (data_cache).
    mem_fetch *wb = m_mf_allocator->alloc(
        block, L2_WRBK_ACC, active_mask_t(), dirty.m_byte_mask,
        dirty.m_sector_mask, dirty.m_modified_size, true, cycle, -1, -1, -1,
        NULL, 0);
    // Like an eviction writeback, it goes to the DRAM behind this bank (an
    // eviction's takes the evicting access's bank; the block address alone
    // can decode elsewhere).
    retarget_to_bank(wb, m_id);
    assert(wb->get_sub_partition_id() == m_id);
    m_flush_writebacks.push_back(wb);
    ++m_stats->l2_flush_writebacks[m_id];
  }
  return n_dirty;
}

unsigned memory_sub_partition::invalidateL2() {
  if (!m_config->m_L2_config.disabled()) {
    m_L2cache->invalidate();
  }
  if (m_config->l2_migration_enabled) {
    // Every L2 bank is invalidated together, so no line is migrated any more
    // and pending directory invalidations have nothing left to invalidate.
    if (m_config->l2_replication_enabled) {
      for (const migration_directory::entry_t &e :
           m_migration_dir.all_entries()) {
        if (e.valid && e.replica == migration_directory::REPLICA_PRESENT) {
          ++m_stats->l2_replica_released[m_id];
          note_replica_gone(&e);
        }
      }
    }
    m_migration_dir.clear();
    m_owned_migrated.clear();
    for (mem_fetch *msg : m_migration_msg_queue) delete msg;
    m_migration_msg_queue.clear();
    // Nothing is owned any more, so a deferred owner invalidation has
    // nothing left to drop.
    for (mem_fetch *msg : m_deferred_owner_invs) delete msg;
    m_deferred_owner_invs.clear();
    assert(!m_in_l2_access);
    assert(m_owned_evicted_in_access.empty());
    // Held writes are requests in flight: the L2 is only invalidated idle.
    assert(m_replica_pending.empty() && m_replica_replay.empty());
    m_owned_replicated.clear();
    m_replica_serve_stamp.clear();
    m_replica_update_stamp.clear();
  }
  return 0;
}

// Flushed dirty lines still on their way to DRAM keep the bank busy, so the
// simulation does not end before their writes happen.
bool memory_sub_partition::busy() const {
  return !m_request_tracker.empty() || !m_flush_writebacks.empty() ||
         !m_replica_pending.empty() || !m_replica_replay.empty();
}

std::vector<mem_fetch *>
memory_sub_partition::breakdown_request_to_sector_requests(mem_fetch *mf) {
  std::vector<mem_fetch *> result;
  mem_access_sector_mask_t sector_mask = mf->get_access_sector_mask();
  if (mf->get_data_size() == SECTOR_SIZE &&
      mf->get_access_sector_mask().count() == 1) {
    result.push_back(mf);
  } else if (mf->get_data_size() == MAX_MEMORY_ACCESS_SIZE) {
    // break down every sector
    mem_access_byte_mask_t mask;
    for (unsigned i = 0; i < SECTOR_CHUNCK_SIZE; i++) {
      for (unsigned k = i * SECTOR_SIZE; k < (i + 1) * SECTOR_SIZE; k++) {
        mask.set(k);
      }
      mem_fetch *n_mf = m_mf_allocator->alloc(
          mf->get_addr() + SECTOR_SIZE * i, mf->get_access_type(),
          mf->get_access_warp_mask(), mf->get_access_byte_mask() & mask,
          std::bitset<SECTOR_CHUNCK_SIZE>().set(i), SECTOR_SIZE, mf->is_write(),
          m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle, mf->get_wid(),
          mf->get_sid(), mf->get_tpc(), mf, mf->get_streamID());

      result.push_back(n_mf);
    }
    // This is for constant cache
  } else if (mf->get_data_size() == 64 &&
             (mf->get_access_sector_mask().all() ||
              mf->get_access_sector_mask().none())) {
    unsigned start;
    if (mf->get_addr() % MAX_MEMORY_ACCESS_SIZE == 0)
      start = 0;
    else
      start = 2;
    mem_access_byte_mask_t mask;
    for (unsigned i = start; i < start + 2; i++) {
      for (unsigned k = i * SECTOR_SIZE; k < (i + 1) * SECTOR_SIZE; k++) {
        mask.set(k);
      }
      mem_fetch *n_mf = m_mf_allocator->alloc(
          mf->get_addr(), mf->get_access_type(), mf->get_access_warp_mask(),
          mf->get_access_byte_mask() & mask,
          std::bitset<SECTOR_CHUNCK_SIZE>().set(i), SECTOR_SIZE, mf->is_write(),
          m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle, mf->get_wid(),
          mf->get_sid(), mf->get_tpc(), mf, mf->get_streamID());

      result.push_back(n_mf);
    }
  } else {
    for (unsigned i = 0; i < SECTOR_CHUNCK_SIZE; i++) {
      if (sector_mask.test(i)) {
        mem_access_byte_mask_t mask;
        for (unsigned k = i * SECTOR_SIZE; k < (i + 1) * SECTOR_SIZE; k++) {
          mask.set(k);
        }
        mem_fetch *n_mf = m_mf_allocator->alloc(
            mf->get_addr() + SECTOR_SIZE * i, mf->get_access_type(),
            mf->get_access_warp_mask(), mf->get_access_byte_mask() & mask,
            std::bitset<SECTOR_CHUNCK_SIZE>().set(i), SECTOR_SIZE,
            mf->is_write(), m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle,
            mf->get_wid(), mf->get_sid(), mf->get_tpc(), mf,
            mf->get_streamID());

        result.push_back(n_mf);
      }
    }
  }
  if (result.size() == 0) assert(0 && "no mf sent");
  return result;
}

void memory_sub_partition::push(mem_fetch *m_req, unsigned long long cycle) {
  if (m_req) {
    m_stats->memlatstat_icnt2mem_pop(m_req);
    std::vector<mem_fetch *> reqs;
    if (m_config->m_L2_config.m_cache_type == SECTOR)
      reqs = breakdown_request_to_sector_requests(m_req);
    else
      reqs.push_back(m_req);

    for (unsigned i = 0; i < reqs.size(); ++i) {
      mem_fetch *req = reqs[i];
      // Here we insert the read request into the LRC queue
      // And we only send request down if a new entry is allocated
      // For write request, it is not coalesced with LRC
      bool allocated = true;
      if (m_lrc && !(req->is_write())) {
        // insert into LRC queue
        // if new entry is allocated, we need to send request down
        allocated = m_lrc->insert(req->get_addr(), req);
        // Increment LRC stats for ICNT to LRC
        m_stats->add_icnt_to_lrc_sectors(get_id(), req);
      }

      // Either a new entry is allocated in LRC or we disable it
      // either way, this mem_fetch needs to be sent down to L2
      if (allocated) {
        m_request_tracker.insert(req);
        if (req->istexture()) {
          m_icnt_L2_queue->push(req);
          req->set_status(IN_PARTITION_ICNT_TO_L2_QUEUE,
                          m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
        } else {
          rop_delay_t r;
          r.req = req;
          r.ready_cycle = cycle + m_config->rop_latency;
          m_rop.push(r);
          req->set_status(IN_PARTITION_ROP_DELAY,
                          m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
        }

        // Increment LRC stats for LRC to L2 if LRC is enabled
        if (m_lrc && !(req->is_write())) {
          // Increment LRC stats for LRC to L2
          m_stats->add_lrc_to_l2_sectors(get_id(), req);
          // Update the size of the LRC queue
          m_stats->update_lrc_queue_size(get_id(), m_lrc->size());
          // Update the maximum coalescing size for this sub-partition
          // m_stats->update_current_max_coalesced_count(
          //     get_id(), m_lrc->max_coalescing_count());
          // Update the average coalescing size for this sub-partition
          m_stats->update_current_avg_coalesced_count(
              get_id(), m_lrc->avg_coalescing_count());
        }
      }
    }
  }
}

void memory_sub_partition::push_direct(mem_fetch *m_req,
                                       unsigned long long cycle) {
  assert(m_req);
  assert(!m_icnt_L2_queue->full());
  if (m_config->m_L2_config.m_cache_type == SECTOR) {
    // for debug. remove this after verification
    assert(m_req->get_data_size() ==
           SECTOR_SIZE);  // should be broken down to sector access already
  }
  m_icnt_L2_queue->push(m_req);
  m_req->set_status(IN_PARTITION_ICNT_TO_L2_QUEUE, cycle);
}

mem_fetch *memory_sub_partition::pop() {
  mem_fetch *mf = m_L2_icnt_queue->pop();
  // Every reply leaves the bank here: to the local crossbar, as an LRC
  // multicast, or to the peer chiplet.
  if (mf && mf->line_counter_read_pending()) {
    const bool saturated = apply_line_counter_read(mf);
    if (saturated && m_config->l2_migration_enabled) try_migrate_line(mf);
  }
  m_request_tracker.erase(mf);
  // A reply served on the other chiplet leaves two banks (the serving one,
  // then the requester's); the atomic's functional update runs once, as the
  // reply leaves for its SM.
  if (mf && mf->isatomic() && mf->get_src_chiplet() == m_chiplet_id) {
    mf->do_atomic();
  }
  if (mf && (mf->get_access_type() == L2_WRBK_ACC ||
             mf->get_access_type() == L1_WRBK_ACC)) {
    delete mf;
    mf = NULL;
  }
  return mf;
}

mem_fetch *memory_sub_partition::top() {
  mem_fetch *mf = m_L2_icnt_queue->top();
  if (mf && (mf->get_access_type() == L2_WRBK_ACC ||
             mf->get_access_type() == L1_WRBK_ACC)) {
    m_L2_icnt_queue->pop();
    m_request_tracker.erase(mf);
    delete mf;
    mf = NULL;
  }
  return mf;
}

void memory_sub_partition::set_done(mem_fetch *mf) {
  m_request_tracker.erase(mf);
}

void memory_sub_partition::accumulate_L2cache_stats(
    class cache_stats &l2_stats) const {
  if (!m_config->m_L2_config.disabled()) {
    l2_stats += m_L2cache->get_stats();
  }
}

void memory_sub_partition::get_L2cache_sub_stats(
    struct cache_sub_stats &css) const {
  if (!m_config->m_L2_config.disabled()) {
    m_L2cache->get_sub_stats(css);
  }
}

void memory_sub_partition::get_L2cache_sub_stats_pw(
    struct cache_sub_stats_pw &css) const {
  if (!m_config->m_L2_config.disabled()) {
    m_L2cache->get_sub_stats_pw(css);
  }
}

void memory_sub_partition::clear_L2cache_stats_pw() {
  if (!m_config->m_L2_config.disabled()) {
    m_L2cache->clear_pw();
  }
}

void memory_sub_partition::visualizer_print(gzFile visualizer_file) {
  // Support for L2 AerialVision stats
  // Per-sub-partition stats would be trivial to extend from this
  cache_sub_stats_pw temp_sub_stats;
  get_L2cache_sub_stats_pw(temp_sub_stats);

  m_stats->L2_read_miss += temp_sub_stats.read_misses;
  m_stats->L2_write_miss += temp_sub_stats.write_misses;
  m_stats->L2_read_hit += temp_sub_stats.read_hits;
  m_stats->L2_write_hit += temp_sub_stats.write_hits;

  clear_L2cache_stats_pw();
}

bool L2RequestCoalescer::insert(new_addr_type sector_addr, mem_fetch *mf) {
  // This assumes there are space left in the queue
  // First we search the queue for mergeable entries
  auto entries = m_lrc_queue.equal_range(sector_addr);
  // Then we iterate through existing entries to find mergeable entry
  for (auto it = entries.first; it != entries.second; ++it) {
    if (it->first == sector_addr && it->second.size() < m_max_merged) {
      // Found the sector address in the queue and the entry still have space
      // left to merge
      it->second.push_back(std::make_pair(mf, false));
      m_total_coalesced_count++;
      return false;
    }
  }

  // Now we allocate a new entry
  LRCEntry new_entry;
  new_entry.push_back(std::make_pair(mf, false));
  m_lrc_queue.insert(std::make_pair(sector_addr, new_entry));
  m_total_coalesced_count++;
  assert(m_lrc_queue.size() <= m_max_entries &&
         "LRC queue is full in insert()");
  return true;
}

LRCEntry &L2RequestCoalescer::get_entry(new_addr_type sector_addr,
                                        unsigned uid) {
  auto entries = m_lrc_queue.equal_range(sector_addr);
  for (auto it = entries.first; it != entries.second; ++it) {
    auto &entry = it->second;
    if (entry.front().first->get_request_uid() == uid) {
      return entry;
    }
  }
  assert(false && "No matched entry found");
}

void L2RequestCoalescer::remove_entry(new_addr_type sector_addr, unsigned uid) {
  auto entries = m_lrc_queue.equal_range(sector_addr);
  for (auto it = entries.first; it != entries.second; ++it) {
    if (it->second.front().first->get_request_uid() == uid) {
      m_total_coalesced_count -= it->second.size();
      m_lrc_queue.erase(it);
      return;
    }
  }
  assert(false && "No matched entry found");
}
void L2interface::push(mem_fetch *mf) {
  mf->set_status(
      IN_PARTITION_L2_TO_DRAM_QUEUE,
      m_unit->m_gpu->gpu_sim_cycle + m_unit->m_gpu->gpu_tot_sim_cycle);
  m_unit->m_L2_dram_queue->push(mf);
}

void Chipletinterface::push(mem_fetch *mf) {
  if (mf->get_is_write()) {
    // The only write that leaves through this port (see l2_cache::cycle()).
    assert(mf->is_home_writeback());
    mf->set_status(
        IN_PARTITION_L2_TO_CHIPLET_REQUEST_QUEUE,
        m_unit->m_gpu->gpu_sim_cycle + m_unit->m_gpu->gpu_tot_sim_cycle);
    m_unit->m_chiplet_icnt.to_peer_request()->push(mf);
    ++m_unit->m_stats->interchip_write_requests;
    return;
  }
  // Reclassify for separate statistics
  if (mf->get_access_type() == GLOBAL_ACC_R) {
    mf->set_access_type(CHIPLET_ACC_R);
  }
  mf->set_status(
      IN_PARTITION_L2_TO_CHIPLET_REQUEST_QUEUE,
      m_unit->m_gpu->gpu_sim_cycle + m_unit->m_gpu->gpu_tot_sim_cycle);
  m_unit->m_chiplet_icnt.to_peer_request()->push(mf);
  ++m_unit->m_stats->interchip_read_requests;
}

// The l2 cache access function calls the base data_cache access
// implementation.  When the L2 needs to diverge from L1, L2 specific
// changes should be made here.
enum cache_request_status l2_cache::access(new_addr_type addr, mem_fetch *mf,
                                           unsigned time,
                                           std::list<cache_event> &events) {
  return data_cache::access(addr, mf, time, events);
}

void l2_cache::cycle() {
  if (!m_miss_queue.empty()) {
    mem_fetch *mf = m_miss_queue.front();
    uint32_t chiplet_idx = mf->get_dest_chiplet();
    // A home writeback (AFM migration) carries a migrated line's dirty data
    // from its owner back to home DRAM over the chiplet link.
    const bool home_writeback = mf->is_home_writeback();
    assert(!home_writeback || chiplet_idx != m_chiplet_id);
    if (chiplet_idx == m_chiplet_id ||
        (mf->get_type() == WRITE_REQUEST && !home_writeback)) {
      // This request belongs to the same chiplet, send it to DRAM
      // for writes, a seperate WRITE_FORWARD is generated
      // always write to local
      if (!m_memport->full(mf->size(), mf->get_is_write())) {
        m_miss_queue.pop_front();
        m_memport->push(mf);
      } else {
        ++m_mem_stats->L2_dram_queue_full[m_sub_partition_id];
      }
    } else {
      // This request belongs to a different chiplet, send it to the chiplet
      // interface
      if (!m_chiplet_port->full(mf->size(), mf->get_is_write())) {
        m_miss_queue.pop_front();
        unsigned sub_partition_per_chiplet =
            m_gpu->getMemoryConfig()->m_n_sub_partition_per_chiplet;
        unsigned peer_l2 = m_sub_partition_id % sub_partition_per_chiplet +
                           (chiplet_idx * sub_partition_per_chiplet);
        mf->set_partition(peer_l2);
        mf->set_chip(
            peer_l2 /
            m_gpu->getMemoryConfig()->m_n_sub_partition_per_memory_channel);
        m_chiplet_port->push(mf);
      } else {
        ++m_mem_stats->chiplet_queue_full[m_sub_partition_id];
      }
    }
  }
  bool data_port_busy = !m_bandwidth_management.data_port_free();
  bool fill_port_busy = !m_bandwidth_management.fill_port_free();
  m_stats.sample_cache_port_utility(data_port_busy, fill_port_busy);
  m_bandwidth_management.replenish_port_bandwidth();
}
bool memory_sub_partition::line_counter_read_delta(mem_fetch *mf,
                                                   bool from_icnt,
                                                   int *delta) const {
  assert(mf && delta);
  if (!m_config->l2_line_counter_enabled) return false;
  // A read the home directory forwarded to the line's owner is served by the
  // owner, which is not the line's home: there is no counter for it there.
  if (mf->is_dir_forwarded()) return false;
  // WRITE_FORWARDs are consumed before the L2 access path and never reach here.
  assert(mf->get_type() == READ_REQUEST || mf->get_type() == WRITE_REQUEST);
  // Only plain reads are counted; writes and atomics are not.
  if (mf->get_type() != READ_REQUEST || mf->isatomic()) return false;

  if (from_icnt) {
    // fold_to_chiplet() routes every SM request to its own chiplet's L2.
    assert(mf->get_src_chiplet() == m_chiplet_id &&
           "local crossbar delivered a request from another chiplet");
    // The counter lives at the line's home bank. A local read of a line homed
    // on the peer chiplet is a replica access here; if it misses, it reaches
    // the home bank via the peer queue and is counted there as remote.
    if (mf->get_dest_chiplet() != m_chiplet_id) {
      ++m_stats->l2_line_counter_replica_reads[m_id];
      return false;
    }
    *delta = m_config->l2_line_counter_local_read_delta;
  } else {
    assert(mf->get_dest_chiplet() == m_chiplet_id);
    assert(mf->get_src_chiplet() != m_chiplet_id &&
           "peer queue delivered a request from this chiplet");
    *delta = m_config->l2_line_counter_remote_read_delta;
  }
  return true;
}

void memory_sub_partition::record_line_counter_read(mem_fetch *mf,
                                                    bool from_icnt) {
  assert(mf);
  int delta = 0;
  if (!line_counter_read_delta(mf, from_icnt, &delta)) return;
  // The L2 is ON_MISS (checked in the constructor), so access() allocates or
  // reserves the line even on a miss: an accepted read always finds it, and
  // the fill later keeps the same alloc time.
  unsigned long long alloc_time = 0;
  const bool resident =
      m_L2cache->find_resident_line(mf->get_addr(), &alloc_time);
  assert(resident && "L2 accepted a read without its line being resident");
  (void)resident;
  if (from_icnt) {
    ++m_stats->l2_line_counter_local_reads[m_id];
  } else {
    ++m_stats->l2_line_counter_remote_reads[m_id];
  }
  mf->set_line_counter_read(delta, alloc_time);
}

bool memory_sub_partition::apply_line_counter_read(mem_fetch *mf) {
  assert(mf && mf->line_counter_read_pending());
  assert(m_config->l2_line_counter_enabled);
  assert(mf->is_read_reply() && !mf->isatomic());
  assert(mf->get_dest_chiplet() == m_chiplet_id &&
         "line counter read recorded away from the line's home bank");
  const new_addr_type addr = mf->get_addr();
  // The reply may have waited (for its fill, then in m_L2_icnt_queue) long
  // enough for the line to be evicted and maybe refilled with a new alloc
  // time. Then the read belongs to a residency that no longer exists and is
  // not counted.
  unsigned long long alloc_time = 0;
  bool remote_saturated = false;
  if (m_L2cache->find_resident_line(addr, &alloc_time) &&
      alloc_time == mf->get_line_counter_alloc_time()) {
    const l2_cache_config &l2cfg = m_config->m_L2_config;
    const unsigned set_index = l2cfg.set_index(addr);
    const new_addr_type tag = l2cfg.tag(addr);
    const unsigned before = m_line_counter.get(set_index, tag);
    const unsigned after =
        m_line_counter.update(set_index, tag, mf->get_line_counter_delta());
    ++m_stats->l2_line_counter_applied[m_id];
    if (after == m_line_counter.max_value() && before < after) {
      ++m_stats->l2_line_counter_saturations[m_id];
    }
    // A remote read that finds the counter at its maximum asks for migration
    // (also when it was already saturated: an earlier try may have failed).
    remote_saturated = after == m_line_counter.max_value() &&
                       mf->get_src_chiplet() != m_chiplet_id;
  } else {
    ++m_stats->l2_line_counter_stale[m_id];
  }
  mf->clear_line_counter_read();
  return remote_saturated;
}

mem_fetch *memory_sub_partition::get_chiplet_req() const {
  if (!m_chiplet_icnt.from_peer_request()->front_ready()) {
    return nullptr;
  }

  mem_fetch *mf = m_chiplet_icnt.from_peer_request()->front().data;
  // The only stores that cross the link are AFM's: one home forwarded to the
  // owner, one a non-owner sent to the line's home, or an owner's writeback
  // to home DRAM.
  assert(mf->get_type() == READ_REQUEST || mf->get_type() == WRITE_FORWARD ||
         mf->is_migration_message() ||
         (mf->get_type() == WRITE_REQUEST &&
          (mf->is_dir_forwarded() || mf->is_sent_home() ||
           mf->is_home_writeback())));
  // A dir-forwarded read or store is addressed to the line's home, but
  // delivered to the owner holding the migrated line.
  assert(mf->get_dest_chiplet() == m_chiplet_id || mf->is_dir_forwarded());
  return mf;
}
bool memory_sub_partition::push_chiplet_reply(mem_fetch *mf) {
  // note that here is still request queue
  // request is for sending, reply is for receiving
  if (m_chiplet_icnt.to_peer_reply()->full()) {
    return false;
  }
  m_chiplet_icnt.to_peer_reply()->push(mf);
  return true;
}
bool memory_sub_partition::handle_chiplet_reply() {
  if (!m_chiplet_icnt.from_peer_reply()->front_ready()) {
    return false;
  }
  mem_fetch *mf = m_chiplet_icnt.from_peer_reply()->front().data;

  if (mf->is_owner_nack()) {
    // The owner no longer has (all of) the line this home-chiplet read or
    // store was forwarded for: read or write home DRAM, still without a home
    // L2 fill. DRAM acks a store back to its SM like any other reply.
    assert(m_config->l2_migration_enabled);
    assert(mf->is_dir_forwarded());
    assert(mf->get_type() == READ_REQUEST || mf->get_type() == WRITE_REQUEST);
    assert(mf->get_src_chiplet() == m_chiplet_id &&
           mf->get_dest_chiplet() == m_chiplet_id);
    if (m_L2_dram_queue->full()) return false;
    record_peer_reply_arrival(mf);
    m_chiplet_icnt.from_peer_reply()->pop();
    if (m_config->l2_replication_enabled) {
      const new_addr_type block =
          m_config->m_L2_config.block_addr(mf->get_addr());
      if (mf->get_type() == WRITE_REQUEST || mf->isatomic()) {
        // Home DRAM takes the write, so a replica would be stale.
        migration_directory::entry_t *e = m_migration_dir.entry(block);
        if (e) drop_replica(e, block, REPLICA_DROP_HOME_WRITE);
      } else if (mf->is_replica_fill()) {
        on_replica_fill_reply(mf, true);
      }
    }
    retarget_to_bank(mf, m_id);
    mf->set_home_bypass();
    mf->set_status(IN_PARTITION_L2_TO_DRAM_QUEUE,
                   m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
    m_L2_dram_queue->push(mf);
    if (mf->get_type() == WRITE_REQUEST) {
      ++m_stats->l2_migration_home_bypass_writes[m_id];
    } else {
      ++m_stats->l2_migration_home_bypass_reads[m_id];
    }
    return true;
  }

  if (m_dram_L2_queue->full()) {
    return false;
  }
  // Stores cross the link only as AFM forwards, so the only store acks coming
  // back are for a store home forwarded to the owner, or one this chiplet
  // sent to the line's home.
  assert(mf->get_type() == READ_REPLY ||
         (mf->get_type() == WRITE_ACK &&
          (mf->is_dir_forwarded() || mf->is_sent_home())));
  assert(mf->get_src_chiplet() == m_chiplet_id);
  // A forwarded read or store the owner served, or a store or atomic the
  // line's home did: back at the bank it came from, it goes to the SM without
  // an L2 fill here (it never allocated here).
  if (mf->is_dir_forwarded() || mf->is_sent_home()) {
    retarget_to_bank(mf, m_id);
    assert(!m_L2cache->waiting_for_fill(mf));
  }
  if (mf->is_replica_fill()) on_replica_fill_reply(mf, false);
  m_request_tracker.erase(mf);
  record_peer_reply_arrival(mf);
  m_chiplet_icnt.from_peer_reply()->pop();
  m_dram_L2_queue->push(mf);
  return true;
}

void memory_sub_partition::record_peer_reply_arrival(const mem_fetch *mf) {
  assert(m_chiplet_icnt.from_peer_reply()->front().data == mf);
  unsigned bytes = 0;
  const enum link_msg_kind kind =
      m_stats->classify_link_arrival(mf, true, &bytes);
  m_stats->record_link_arrival(kind, bytes, m_id);
}

void memory_sub_partition::forward_write_to_peer_chiplet(mem_fetch *mf) {
  uint64_t cycle = m_gpu->global_cycle();
  mem_fetch *new_mf = new mem_fetch(
      mf->get_mem_access(), NULL, mf->get_streamID(), mf->get_data_size(),
      mf->get_wid(), mf->get_sid(), mf->get_tpc(), m_config, cycle, mf);
  // Reclassify for separate statistics
  if (new_mf->get_access_type() == GLOBAL_ACC_W) {
    new_mf->set_access_type(CHIPLET_ACC_W);
  }

  // Assuming 2 chiplets, flip it
  assert(m_gpu->getShaderCoreConfig()->n_chiplet <= 2);
  uint32_t peer_chiplet_id = m_chiplet_id ^ 1;
  new_mf->set_write_interchip(peer_chiplet_id);
  new_mf->set_status(IN_PARTITION_L2_TO_CHIPLET_REQUEST_QUEUE, cycle);
  if (m_chiplet_icnt.to_peer_request()->full()) {
    delete new_mf;
    return;
  }
  m_chiplet_icnt.to_peer_request()->push(new_mf);
  ++m_stats->interchip_write_requests;
}

// ---------------------------------------------------------------------------
// AFM cache-line migration (-l2_migration_enabled). Yoon et al., "Boosting
// LLC Bandwidth Utilization in GPUs through Adaptive Fine-Grained Data
// Migration", Sec. III.
//
// A line's home bank counts reads to it (cache_line_counter). When a remote
// read leaves the counter saturated, the home bank invalidates its copy,
// records the requester as the line's owner in its migration directory, and
// flags the reply as migrated: the requester's L2 keeps the line as owner.
// Other remote replies are not kept by the requester (no replication) unless
// -l2_migration_replicate_remote. Reads of a migrated line:
//  - owner's SMs: hit the owner's L2; a (sector) miss reaches home, which
//    reads DRAM and sends the data back without filling its own L2;
//  - home's SMs: miss in home's L2, the directory forwards them to the owner,
//    which replies, or bounces them back (owner nack) to read home DRAM.
// Stores of a migrated line follow the single owner too:
//  - owner's SMs: write the owner's copy, with no write forward to home;
//  - home's SMs: miss in home's L2, the directory forwards them to the
//    owner, which writes its copy and acks, or, if it no longer owns the
//    line, bounces them back (owner nack) to write home DRAM directly.
// Atomics reach the L2 as reads and are routed like them, so they are
// performed on the owner's copy (or at home DRAM when it is not there).
// A store or atomic to a peer-homed line this chiplet does not own skips its
// L2 and goes to the line's home (send_to_home()), which does it in its L2
// (or its DRAM, if the line migrated to the requester and that copy is
// gone); the ack or reply comes back the same way. No chiplet writes a line
// it does not own into its own L2 or DRAM.
// A dirty owned line leaving the owner (eviction, an owner invalidation, or
// a forced tag update or flush) is written back to home DRAM over the
// chiplet link (a home writeback), not to the owner's DRAM.
// The owner evicting the line sends a directory invalidation to home; home
// evicting a directory entry sends an owner invalidation to the owner. One
// that cannot apply yet (a fill is pending on the line) is set aside and
// retried, so it never blocks the peer requests queued behind it.
// Write forwards (the baseline's store replication) never copy a home line
// into the peer (unless -l2_migration_replicate_remote), home ignores one for
// a migrated line, and a memcpy tag update goes to the line's home, or its
// owner once it migrated (gpgpu_sim::memcpy_migration_bank()).
//
// Simplifications: only clean home lines with no pending fill migrate; the
// migrated reply carries just the sectors that were read.
// ---------------------------------------------------------------------------

const migration_directory &memory_sub_partition::get_migration_dir() const {
  assert(m_config->l2_migration_enabled);
  return m_migration_dir;
}

unsigned memory_sub_partition::bank_on_chiplet(unsigned chiplet) const {
  assert(chiplet < m_config->n_chiplet);
  const unsigned per_chiplet = m_config->m_n_sub_partition_per_chiplet;
  const unsigned bank = m_id % per_chiplet + chiplet * per_chiplet;
  assert(bank < m_config->m_n_mem_sub_partition);
  return bank;
}

void memory_sub_partition::retarget_to_bank(mem_fetch *mf,
                                            unsigned bank) const {
  assert(mf);
  assert(bank < m_config->m_n_mem_sub_partition);
  // Banks pair up across chiplets by local index (see bank_on_chiplet()).
  assert(bank % m_config->m_n_sub_partition_per_chiplet ==
         m_id % m_config->m_n_sub_partition_per_chiplet);
  mf->set_partition(bank);
  mf->set_chip(bank / m_config->m_n_sub_partition_per_memory_channel);
}

mem_fetch *memory_sub_partition::new_migration_message(enum mf_type type,
                                                       new_addr_type block_addr,
                                                       unsigned dest_chiplet) {
  assert(dest_chiplet != m_chiplet_id);
  assert(block_addr == m_config->m_L2_config.block_addr(block_addr));
  const unsigned long long cycle =
      m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
  // A control message: no data, an address and a header.
  mem_access_t access(GLOBAL_ACC_R, block_addr, 0, false, m_config->gpgpu_ctx);
  mem_fetch *msg = new mem_fetch(access, NULL, 0, READ_PACKET_SIZE, -1, -1, -1,
                                 m_config, cycle);
  const unsigned bank = bank_on_chiplet(dest_chiplet);
  msg->set_migration_message(
      type, m_chiplet_id, dest_chiplet, bank,
      bank / m_config->m_n_sub_partition_per_memory_channel);
  msg->set_status(IN_PARTITION_L2_TO_CHIPLET_REQUEST_QUEUE, cycle);
  return msg;
}

bool memory_sub_partition::write_forward_suppressed(mem_fetch *mf,
                                                    bool owned_store) const {
  assert(mf->is_write());
  if (!m_config->l2_migration_enabled) return false;
  // A store into an owned copy stays there: home must not get a second one.
  if (owned_store) return true;
  // A home line is not copied into the peer's L2 (AFM has no replication;
  // remote read fills are dropped the same way), unless asked for.
  return !m_config->l2_migration_replicate_remote &&
         m_config->get_dest_chiplet(mf->get_addr()) == m_chiplet_id;
}

bool memory_sub_partition::owns_migrated_line(new_addr_type addr) const {
  assert(m_config->l2_migration_enabled);
  return m_owned_migrated.count(m_config->m_L2_config.block_addr(addr)) > 0;
}

enum memory_sub_partition::migration_route
memory_sub_partition::route_migration_access(mem_fetch *mf, bool from_icnt) {
  assert(m_config->l2_migration_enabled);
  assert(!mf->is_migration_message());
  if (mf->is_home_writeback()) return accept_home_writeback(mf, from_icnt);
  // An atomic reaches the L2 as a read (it reads, then dirties the line), so
  // it follows the line like a read does.
  if (mf->get_type() == READ_REQUEST) {
    return route_migration_read(mf, from_icnt);
  }
  if (mf->get_type() == WRITE_REQUEST) {
    return route_migration_write(mf, from_icnt);
  }
  // Write forwards are filtered where they are sent and applied.
  assert(mf->get_type() == WRITE_FORWARD);
  assert(!mf->is_dir_forwarded());
  return MIGRATION_NOT_HANDLED;
}

enum memory_sub_partition::migration_route
memory_sub_partition::route_migration_read(mem_fetch *mf, bool from_icnt) {
  // Atomics included: at the owner a hit performs the atomic on the owned
  // copy (rd_hit_base() dirties it), and an atomic that fills it dirties the
  // line too (the MSHR entry carries the atomic).
  assert(m_config->l2_migration_enabled);
  assert(mf->get_type() == READ_REQUEST);
  const unsigned long long now =
      m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;

  if (mf->is_dir_forwarded()) {
    // At the owner: serve the home chiplet's read only on a hit. Anything
    // else (miss, sector miss, pending fill) goes back to home, which reads
    // DRAM; the owner never fetches a line on home's behalf.
    assert(!from_icnt);
    assert(mf->get_dest_chiplet() != m_chiplet_id);
    assert(mf->get_src_chiplet() == mf->get_dest_chiplet());
    // A replica must come from the line's owned copy: anything else this L2
    // holds of it may be older than what the owner wrote back home.
    const bool owned = owns_migrated_line(mf->get_addr());
    const enum cache_request_status owner_probe = m_L2cache->probe_status(mf);
    if (owner_probe == HIT && (!mf->is_replica_fill() || owned)) {
      if (mf->is_replica_fill()) {
        // Home asks for a replica: from now on this owner updates home
        // before each write to the line (the reply carries the data as of
        // now).
        const new_addr_type block =
            m_config->m_L2_config.block_addr(mf->get_addr());
        m_owned_replicated.insert(block);
        m_replica_serve_stamp[block] = ++m_replica_serve_seq;
      }
      return MIGRATION_NOT_HANDLED;
    }
    if (m_chiplet_icnt.to_peer_reply()->full()) return MIGRATION_STALL;
    mf->set_owner_nack();
    m_chiplet_icnt.to_peer_reply()->push(mf);
    ++m_stats->l2_migration_owner_nacks[m_id];
    switch (owner_probe) {
      case HIT:
        // Only a replica request turns a hit away: the copy is not owned.
        assert(mf->is_replica_fill() && !owned);
        ++m_stats->l2_migration_owner_nacks_not_owned[m_id];
        break;
      case HIT_RESERVED:
        ++m_stats->l2_migration_owner_nacks_reserved[m_id];
        break;
      case SECTOR_MISS:
        ++m_stats->l2_migration_owner_nacks_sector_miss[m_id];
        break;
      case MISS:
      case RESERVATION_FAIL:
        // Not resident (a full set reports RESERVATION_FAIL for a miss). The
        // evict hook drops ownership with the line, so it is not owned.
        assert(!owned && "owned migrated line not resident at its owner");
        ++m_stats->l2_migration_owner_nacks_absent[m_id];
        break;
      default:
        assert(0 && "unexpected owner probe result");
    }
    if (!mf->isatomic()) mf->set_l2_read_path(L2_PATH_FWD_NACK);
    return MIGRATION_CONSUMED;
  }

  // Lines homed on the peer are found at the peer as usual (Fig. 7 case 1).
  // A read goes through this L2 (its fill is dropped unless the line is owned
  // here, see after_remote_fill()); an atomic writes, so unless this L2 owns
  // the line it is done at home, never on a copy here.
  if (mf->get_dest_chiplet() != m_chiplet_id) {
    if (mf->isatomic() && !owns_migrated_line(mf->get_addr())) {
      return send_to_home(mf, from_icnt);
    }
    return MIGRATION_NOT_HANDLED;
  }

  // At the home bank, only an L2 miss consults the directory (Fig. 7 case 2).
  // With replication a hit may be on home's replica, which serves reads but
  // never an atomic: the owner stays the line's only writer.
  const enum cache_request_status probe = m_L2cache->probe_status(mf);
  const new_addr_type block = m_config->m_L2_config.block_addr(mf->get_addr());
  const bool tracked =
      m_config->l2_replication_enabled && m_migration_dir.contains(block);
  // (A replica hit is counted after the access in cache_cycle(): the access
  // may still be refused this cycle and retried.)
  if (probe != MISS && probe != SECTOR_MISS && !(tracked && mf->isatomic())) {
    return MIGRATION_NOT_HANDLED;
  }
  unsigned owner = 0;
  if (!m_migration_dir.probe(block, &owner)) return MIGRATION_NOT_HANDLED;
  assert(owner != m_chiplet_id && "a line cannot migrate to its own home");

  if (owner == mf->get_src_chiplet()) {
    // The owner itself missed (a sector it does not hold, or its copy is
    // being evicted): read home DRAM and send the data back to it without
    // filling home's L2, so the owner's copy stays the only one.
    assert(!from_icnt);
    assert(mf->get_sub_partition_id() == m_id);
    if (m_L2_dram_queue->full()) return MIGRATION_STALL;
    m_migration_dir.lookup(block, &owner, now);
    // An atomic changes home DRAM, so a replica would be stale.
    if (m_config->l2_replication_enabled && mf->isatomic()) {
      drop_replica(m_migration_dir.entry(block), block,
                   REPLICA_DROP_HOME_WRITE);
    }
    mf->set_home_bypass();
    mf->set_status(IN_PARTITION_L2_TO_DRAM_QUEUE, now);
    m_L2_dram_queue->push(mf);
    ++m_stats->l2_migration_home_bypass_reads[m_id];
    return MIGRATION_CONSUMED;
  }

  // A read from this chiplet's SMs: the line lives at the owner. (With two
  // chiplets a peer's read or atomic here comes from the owner, handled
  // above.)
  assert(from_icnt && mf->get_src_chiplet() == m_chiplet_id);
  if (m_chiplet_icnt.to_peer_request()->full()) return MIGRATION_STALL;
  m_migration_dir.lookup(block, &owner, now);
  mf->set_dir_forwarded();
  if (m_config->l2_replication_enabled && !mf->isatomic()) {
    count_forward_for_replica(mf, now);
  }
  retarget_to_bank(mf, bank_on_chiplet(owner));
  mf->set_status(IN_PARTITION_L2_TO_CHIPLET_REQUEST_QUEUE, now);
  m_chiplet_icnt.to_peer_request()->push(mf);
  ++m_stats->l2_migration_home_forwards[m_id];
  if (mf->isatomic()) ++m_stats->l2_migration_atomic_forwards[m_id];
  return MIGRATION_CONSUMED;
}

enum memory_sub_partition::migration_route
memory_sub_partition::route_migration_write(mem_fetch *mf, bool from_icnt) {
  assert(m_config->l2_migration_enabled);
  assert(mf->get_type() == WRITE_REQUEST && mf->get_is_write());
  assert(!mf->is_home_writeback());
  const unsigned long long now =
      m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
  const new_addr_type block = m_config->m_L2_config.block_addr(mf->get_addr());

  if (mf->is_dir_forwarded()) {
    // At the owner: a home-chiplet store goes into the owned copy (the
    // ordinary L2 write path, which owned_store keeps from forwarding it
    // back). If the line is no longer owned (evicted, invalidated, or the
    // migrated fill has not landed yet), it goes back to home, which writes
    // home DRAM; the owner never takes a line on home's behalf.
    assert(!from_icnt);
    assert(mf->get_dest_chiplet() != m_chiplet_id);
    assert(mf->get_src_chiplet() == mf->get_dest_chiplet());
    if (owns_migrated_line(mf->get_addr())) {
      // The evict hook drops ownership with the line, so an owned line is
      // resident: the store finds its tag.
      const enum cache_request_status probe = m_L2cache->probe_status(mf);
      assert(probe == HIT || probe == HIT_RESERVED || probe == SECTOR_MISS);
      // Writing a sector the copy lacks must not fetch it: only lazy fetch
      // on read writes it without a read (a fetch would go to home DRAM on
      // home's behalf).
      if (probe == HIT ||
          m_config->m_L2_config.m_write_alloc_policy == LAZY_FETCH_ON_READ) {
        return MIGRATION_NOT_HANDLED;
      }
    }
    if (m_chiplet_icnt.to_peer_reply()->full()) return MIGRATION_STALL;
    mf->set_owner_nack();
    m_chiplet_icnt.to_peer_reply()->push(mf);
    ++m_stats->l2_migration_owner_write_nacks[m_id];
    return MIGRATION_CONSUMED;
  }

  // A store of a line homed on the peer, from this chiplet's SMs: it goes
  // into the owned copy if this L2 owns the line, else to the line's home
  // (no local copy, so nothing is written back to this chiplet's DRAM).
  if (mf->get_dest_chiplet() != m_chiplet_id) {
    assert(from_icnt);
    if (owns_migrated_line(mf->get_addr())) return MIGRATION_NOT_HANDLED;
    return send_to_home(mf, from_icnt);
  }
  // Stores reach a home bank from its own chiplet's SMs, or sent home by
  // the peer (the owner writes its own copy, and its writebacks are home
  // writebacks).
  assert(from_icnt
             ? mf->get_src_chiplet() == m_chiplet_id
             : (mf->is_sent_home() && mf->get_src_chiplet() != m_chiplet_id));

  // At the home bank, only an L2 miss consults the directory, as for reads.
  // With replication a hit may be on home's replica, which never takes a
  // store: the owner stays the line's only writer.
  const enum cache_request_status probe = m_L2cache->probe_status(mf);
  const bool tracked =
      m_config->l2_replication_enabled && m_migration_dir.contains(block);
  if (probe != MISS && probe != SECTOR_MISS && !tracked) {
    return MIGRATION_NOT_HANDLED;
  }
  unsigned owner = 0;
  if (!m_migration_dir.probe(block, &owner)) return MIGRATION_NOT_HANDLED;
  assert(owner != m_chiplet_id && "a line cannot migrate to its own home");

  if (owner == mf->get_src_chiplet()) {
    // The directory names the store's own chiplet, which sent it home, so
    // its copy is gone (its directory invalidation is on the way): write
    // home DRAM without filling home's L2, as for the owner's own reads.
    assert(!from_icnt && mf->is_sent_home());
    assert(mf->get_sub_partition_id() == m_id);
    if (m_L2_dram_queue->full()) return MIGRATION_STALL;
    m_migration_dir.lookup(block, &owner, now);
    // Home DRAM takes the store, so a replica would be stale.
    if (m_config->l2_replication_enabled) {
      drop_replica(m_migration_dir.entry(block), block,
                   REPLICA_DROP_HOME_WRITE);
    }
    mf->set_home_bypass();
    mf->set_status(IN_PARTITION_L2_TO_DRAM_QUEUE, now);
    m_L2_dram_queue->push(mf);
    ++m_stats->l2_migration_home_bypass_writes[m_id];
    return MIGRATION_CONSUMED;
  }

  // A store from this chiplet's SMs: the line lives at the owner, so the
  // store goes there.
  assert(from_icnt && mf->get_src_chiplet() == m_chiplet_id);
  if (m_chiplet_icnt.to_peer_request()->full()) return MIGRATION_STALL;
  m_migration_dir.lookup(block, &owner, now);
  mf->set_dir_forwarded();
  // An L1 writeback gets no ack, so nothing comes back for this bank to
  // track (the owner or home DRAM retires it).
  if (mf->get_access_type() == L1_WRBK_ACC) m_request_tracker.erase(mf);
  retarget_to_bank(mf, bank_on_chiplet(owner));
  mf->set_status(IN_PARTITION_L2_TO_CHIPLET_REQUEST_QUEUE, now);
  m_chiplet_icnt.to_peer_request()->push(mf);
  ++m_stats->l2_migration_home_write_forwards[m_id];
  return MIGRATION_CONSUMED;
}

enum memory_sub_partition::migration_route memory_sub_partition::send_to_home(
    mem_fetch *mf, bool from_icnt) {
  assert(m_config->l2_migration_enabled);
  assert(from_icnt && mf->get_src_chiplet() == m_chiplet_id);
  assert(mf->get_type() == WRITE_REQUEST ||
         (mf->get_type() == READ_REQUEST && mf->isatomic()));
  const unsigned home = m_config->get_dest_chiplet(mf->get_addr());
  assert(home == mf->get_dest_chiplet() && home != m_chiplet_id);
  assert(!owns_migrated_line(mf->get_addr()));
  if (m_chiplet_icnt.to_peer_request()->full()) return MIGRATION_STALL;
  const unsigned long long now =
      m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
  mf->set_sent_home();
  // An L1 writeback gets no ack, so nothing comes back for this bank to
  // track (home retires it).
  if (mf->get_access_type() == L1_WRBK_ACC) m_request_tracker.erase(mf);
  retarget_to_bank(mf, bank_on_chiplet(home));
  mf->set_status(IN_PARTITION_L2_TO_CHIPLET_REQUEST_QUEUE, now);
  m_chiplet_icnt.to_peer_request()->push(mf);
  if (mf->is_write()) {
    ++m_stats->l2_migration_stores_sent_home[m_id];
    ++m_stats->interchip_write_requests;
  } else {
    ++m_stats->l2_migration_atomics_sent_home[m_id];
    ++m_stats->interchip_read_requests;
  }
  return MIGRATION_CONSUMED;
}

enum memory_sub_partition::migration_route
memory_sub_partition::accept_home_writeback(mem_fetch *mf, bool from_icnt) {
  assert(m_config->l2_migration_enabled);
  assert(mf->is_home_writeback());
  assert(!from_icnt && "home writeback from this chiplet's SMs");
  assert(mf->get_type() == WRITE_REQUEST && mf->get_is_write());
  assert(mf->get_access_type() == L2_WRBK_ACC);
  assert(mf->get_dest_chiplet() == m_chiplet_id &&
         mf->get_src_chiplet() != m_chiplet_id);
  assert(mf->get_sub_partition_id() == m_id &&
         "home writeback delivered to the wrong L2 bank");
  assert(m_config->get_dest_chiplet(mf->get_addr()) == m_chiplet_id);
  // Home holds no copy to update (the line lives at the owner): the data
  // goes to home DRAM, which retires the writeback (no ack).
  if (m_L2_dram_queue->full()) return MIGRATION_STALL;
  mf->set_status(IN_PARTITION_L2_TO_DRAM_QUEUE,
                 m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
  m_L2_dram_queue->push(mf);
  ++m_stats->l2_migration_home_writebacks[m_id];
  return MIGRATION_CONSUMED;
}

void memory_sub_partition::redirect_owned_writebacks_home() {
  assert(m_config->l2_migration_enabled);
  assert(!m_in_l2_access);
  for (const auto &evicted : m_owned_evicted_in_access) {
    const new_addr_type block = evicted.first;
    const bool dirty = evicted.second;
    assert(m_config->get_dest_chiplet(block) != m_chiplet_id);
    mem_fetch *wb = m_L2cache->find_queued_writeback(block);
    // A clean line has nothing to write back; a write-back L2 queues the
    // writeback of every dirty line it evicts.
    assert((wb == nullptr || dirty) && "writeback of a clean owned line");
    assert((wb != nullptr || !dirty ||
            m_config->m_L2_config.get_write_policy() == WRITE_THROUGH) &&
           "dirty owned line evicted without its writeback");
    if (!wb) continue;
    wb->set_home_writeback(m_chiplet_id);
  }
  m_owned_evicted_in_access.clear();
}

mem_fetch *memory_sub_partition::new_home_writeback(
    const evicted_block_info &dirty) {
  assert(m_config->l2_migration_enabled);
  assert(dirty.m_modified_size > 0 && dirty.m_sector_mask.any());
  const new_addr_type block = dirty.m_block_addr;
  assert(block == m_config->m_L2_config.block_addr(block));
  const unsigned home = m_config->get_dest_chiplet(block);
  assert(home != m_chiplet_id);
  const unsigned long long cycle =
      m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
  // Same shape as the L2's own eviction writeback (data_cache).
  mem_fetch *wb = m_mf_allocator->alloc(block, L2_WRBK_ACC, active_mask_t(),
                                        dirty.m_byte_mask, dirty.m_sector_mask,
                                        dirty.m_modified_size, true, cycle, -1,
                                        -1, -1, NULL, 0);
  assert(wb->get_dest_chiplet() == home);
  wb->set_home_writeback(m_chiplet_id);
  retarget_to_bank(wb, bank_on_chiplet(home));
  wb->set_status(IN_PARTITION_L2_TO_CHIPLET_REQUEST_QUEUE, cycle);
  ++m_stats->interchip_write_requests;
  return wb;
}

bool memory_sub_partition::owner_inv_deferred_for(new_addr_type block) const {
  for (const mem_fetch *msg : m_deferred_owner_invs) {
    if (msg->get_addr() == block) return true;
  }
  return false;
}

bool memory_sub_partition::apply_migration_message(mem_fetch *mf) {
  assert(m_config->l2_migration_enabled);
  assert(mf->is_migration_message());
  assert(mf->get_dest_chiplet() == m_chiplet_id);
  assert(mf->get_src_chiplet() != m_chiplet_id);
  assert(mf->get_sub_partition_id() == m_id &&
         "migration message delivered to the wrong L2 bank");
  const new_addr_type block = mf->get_addr();
  assert(block == m_config->m_L2_config.block_addr(block));

  if (mf->get_type() == MIGRATION_REPLICA_UPDATE) {
    apply_replica_update(mf);
    return true;
  }
  if (mf->get_type() == MIGRATION_REPLICA_ACK) {
    apply_replica_ack(mf);
    return true;
  }

  if (mf->get_type() == MIGRATION_DIR_INV) {
    // Sec. III-B (1): the owner evicted the line, so home drops the entry.
    // The entry may already be gone (evicted on a conflict, or cleared).
    assert(m_config->get_dest_chiplet(block) == m_chiplet_id &&
           "directory invalidation sent to a bank that is not home");
    unsigned owner = 0;
    if (m_config->l2_replication_enabled) {
      // A present replica stays in home's L2 as home's own line (the owner
      // kept it up to date and sends its dirty data home): it is no longer a
      // replica.
      const migration_directory::entry_t *e = m_migration_dir.entry(block);
      if (e && e->replica == migration_directory::REPLICA_PRESENT) {
        ++m_stats->l2_replica_released[m_id];
        note_replica_gone(e);
      }
    }
    if (m_migration_dir.invalidate(block, &owner)) {
      assert(owner == mf->get_src_chiplet() &&
             "directory invalidation from a chiplet that is not the owner");
      ++m_stats->l2_migration_dir_invs[m_id];
    } else {
      ++m_stats->l2_migration_dir_invs_stale[m_id];
    }
    return true;
  }

  // Sec. III-B (2): home evicted the line's directory entry, so the owner
  // drops the line. The line is no longer owned either way, so dropping it
  // must not send a directory invalidation back (hence the erase first).
  assert(mf->get_type() == MIGRATION_OWNER_INV);
  assert(m_config->get_dest_chiplet(block) != m_chiplet_id &&
         "owner invalidation sent to the line's home");
  // A fill is pending on the line; retry (from m_deferred_owner_invs) once it
  // has landed. Checked before any state changes so nothing has to be undone.
  if (m_L2cache->is_line_busy(block)) return false;
  const bool was_owned = m_owned_migrated.count(block) > 0;
  // An owned line's dirty data goes home with it: keep room for that
  // writeback, again before changing anything.
  if (was_owned && m_chiplet_icnt.to_peer_request()->full()) return false;

  m_owned_migrated.erase(block);
  forget_owned_replica(block);
  evicted_block_info dirty;
  const enum line_invalidate_result r =
      m_L2cache->invalidate_line(block, was_owned, &dirty);
  assert(r != LINE_BUSY && "line became busy between check and invalidate");
  if (r == LINE_DIRTY) {
    // Stores and atomics to a peer-homed line this L2 does not own go to the
    // line's home (send_to_home()), and forced tag updates fill clean, so a
    // copy this L2 does not own is never dirty.
    assert(!was_owned);
    assert(0 && "dirty copy of a peer-homed line this L2 does not own");
    ++m_stats->l2_migration_owner_invs_dirty[m_id];
    return true;
  }
  if (r == LINE_INVALIDATED_DIRTY) {
    // The owned copy held the only up-to-date data: it goes to home DRAM.
    assert(was_owned);
    assert(!m_chiplet_icnt.to_peer_request()->full());
    m_chiplet_icnt.to_peer_request()->push(new_home_writeback(dirty));
    ++m_stats->l2_migration_owner_invs[m_id];
    return true;
  }
  assert(r == LINE_INVALIDATED || r == LINE_ABSENT);
  if (r == LINE_INVALIDATED) {
    ++m_stats->l2_migration_owner_invs[m_id];
  } else {
    assert(!was_owned && "owned migrated line not resident");
    ++m_stats->l2_migration_owner_invs_absent[m_id];
  }
  return true;
}

void memory_sub_partition::try_migrate_line(mem_fetch *mf) {
  assert(m_config->l2_migration_enabled);
  assert(mf->is_read_reply() && !mf->isatomic());
  assert(mf->get_dest_chiplet() == m_chiplet_id &&
         "migration triggered away from the line's home bank");
  const unsigned requester = mf->get_src_chiplet();
  assert(requester != m_chiplet_id && requester < m_config->n_chiplet);
  // The reply is already queued to the peer (gpgpu_sim::cycle() pushes it
  // before pop()); flagging it below still reaches the requester, which reads
  // the flag when the reply arrives.
  const new_addr_type addr = mf->get_addr();
  const new_addr_type block = m_config->m_L2_config.block_addr(addr);

  if (m_migration_dir.contains(block)) {
    // The line already migrated and a copy is back home (an access that
    // passed home's directory check before the migration, e.g. one waiting
    // on a fill); leave both copies as they are.
    ++m_stats->l2_migration_skipped_dirty[m_id];
    return;
  }
  // The directory insert may evict an entry, whose owner must be told; keep
  // room for that message before changing anything.
  if (m_chiplet_icnt.to_peer_request()->full()) {
    ++m_stats->l2_migration_skipped_queue[m_id];
    return;
  }
  // Move the line out of home: its copy goes away, along with its counter
  // (the counter restarts from neutral, Sec. III-C).
  switch (m_L2cache->invalidate_line(addr, false, nullptr)) {
    case LINE_INVALIDATED:
      break;
    case LINE_DIRTY:
      ++m_stats->l2_migration_skipped_dirty[m_id];
      return;
    case LINE_BUSY:
      ++m_stats->l2_migration_skipped_busy[m_id];
      return;
    case LINE_ABSENT:
    default:
      // apply_line_counter_read() only reports saturation for a line that
      // is resident in the same residency the read was counted in.
      assert(0 && "migration trigger for a line not resident at home");
      return;
  }
  assert(!m_line_counter.contains(m_config->m_L2_config.set_index(addr),
                                  m_config->m_L2_config.tag(addr)));

  migration_directory::entry_t victim;
  if (m_migration_dir.insert(block, requester,
                             m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle,
                             &victim)) {
    assert(victim.valid && victim.owner != m_chiplet_id);
    assert(victim.block_addr != block);
    if (victim.replica == migration_directory::REPLICA_PRESENT) {
      // The owner keeps writing until the owner invalidation lands, without
      // updating a replica home no longer tracks: drop it now.
      const enum line_invalidate_result r =
          m_L2cache->invalidate_line(victim.block_addr, false, nullptr);
      assert(r == LINE_INVALIDATED &&
             "a present replica is resident, clean and never busy");
      (void)r;
      ++m_stats->l2_replica_drops[m_id];
      ++m_stats->l2_replica_drops_dir_conflict[m_id];
      note_replica_gone(&victim);
    }
    assert(!m_chiplet_icnt.to_peer_request()->full());
    m_chiplet_icnt.to_peer_request()->push(new_migration_message(
        MIGRATION_OWNER_INV, victim.block_addr, victim.owner));
    ++m_stats->l2_migration_dir_conflicts[m_id];
  }
  mf->set_migrated_reply();
  ++m_stats->l2_migrations[m_id];
}

void memory_sub_partition::on_l2_line_evicted(new_addr_type block_addr,
                                              const evicted_block_info *dirty) {
  assert(m_config->l2_migration_enabled);
  assert(!dirty || dirty->m_block_addr == block_addr);
  if (m_in_replica_fill) {
    // fill_clean() never evicts a dirty line.
    assert(m_config->l2_replication_enabled && !dirty);
    ++m_stats->l2_replica_fill_evictions[m_id];
    if (m_owned_migrated.count(block_addr)) {
      ++m_stats->l2_replica_fill_evicted_owned[m_id];
    }
  }
  if (m_config->l2_replication_enabled &&
      m_config->get_dest_chiplet(block_addr) == m_chiplet_id) {
    // A line homed here: if it was a migrated line's replica, the owner
    // learns it is gone from its next update's ack.
    migration_directory::entry_t *e = m_migration_dir.entry(block_addr);
    if (e && e->replica == migration_directory::REPLICA_PRESENT) {
      assert(!dirty && "a replica is never written at home");
      e->replica = migration_directory::REPLICA_NONE;
      e->replica_cooldown_until = m_gpu->gpu_sim_cycle +
                                  m_gpu->gpu_tot_sim_cycle +
                                  m_config->l2_replication_cooldown;
      ++m_stats->l2_replica_drops[m_id];
      ++m_stats->l2_replica_drops_evicted[m_id];
      note_replica_gone(e);
    }
    return;
  }
  forget_owned_replica(block_addr);
  // Only lines this L2 owns as a migration target need telling home.
  if (m_owned_migrated.erase(block_addr) == 0) return;
  const unsigned home = m_config->get_dest_chiplet(block_addr);
  assert(home != m_chiplet_id && "owned migrated line homed at its owner");
  if (m_in_l2_access) {
    // An L2 access evicting it queues its writeback: cache_cycle() sends that
    // to home DRAM after the access (redirect_owned_writebacks_home()).
    m_owned_evicted_in_access.emplace_back(block_addr, dirty != nullptr);
  } else if (dirty) {
    // A forced tag update (write forward, memcpy) or a flush evicted it, and
    // writes nothing back: send its dirty data home ourselves, ahead of the
    // directory invalidation below (both leave in order as the peer queue
    // has room).
    m_migration_msg_queue.push_back(new_home_writeback(*dirty));
    ++m_stats->l2_migration_forced_writebacks[m_id];
  }
  // Sent from cache_cycle() as the peer queue has room.
  m_migration_msg_queue.push_back(
      new_migration_message(MIGRATION_DIR_INV, block_addr, home));
  ++m_stats->l2_migration_owner_evictions[m_id];
}

void memory_sub_partition::after_remote_fill(new_addr_type addr,
                                             mem_access_sector_mask_t mask,
                                             bool migrated) {
  assert(m_config->l2_migration_enabled);
  assert(m_config->get_dest_chiplet(addr) != m_chiplet_id);
  const new_addr_type block = m_config->m_L2_config.block_addr(addr);
  if (migrated) {
    // This L2 is now the line's owner (Fig. 6 D).
    m_owned_migrated.insert(block);
    ++m_stats->l2_migration_owner_fills[m_id];
    return;
  }
  if (m_config->l2_migration_replicate_remote) return;
  // A sector of a line this L2 owns stays with it.
  if (m_owned_migrated.count(block)) return;
  // AFM does not cache a non-migrated remote line at the requester (Fig. 6
  // B): the MSHR has the data for the waiting requests, the L2 drops it.
  const unsigned dropped = m_L2cache->drop_clean_sectors(addr, mask);
  assert(dropped <= SECTOR_CHUNCK_SIZE);
  for (unsigned i = 0; i < dropped; i++) {
    ++m_stats->l2_migration_remote_drops[m_id];
  }
}

// ---------------------------------------------------------------------------
// Read-only replicas of migrated lines at home (-l2_replication_enabled).
//
// Migration moves a line to the chiplet that reads it most, but home's SMs
// may keep reading it too, and each of those reads crosses the link to the
// owner. Once threshold of them are forwarded within window cycles, home asks
// the owner for a replica: the next forwarded read is flagged, and its reply
// is also installed (clean) in home's L2. Home's SMs then read the replica.
//
// The owner stays the line's only writer. Stores and atomics from home's SMs
// still go to the owner (home never writes its replica). Before writing a
// line it knows is replicated, the owner holds the write, sends its data to
// home (REPLICA_UPDATE) and waits for the ack; home updates its replica and
// acks, so the replica is never older than the owner's copy. An atomic's
// result only exists once it runs, so its update tells home to drop the
// replica instead. With -l2_replication_invalidate every write does that:
// only the first write after replication waits, the line then stays
// owner-only, and the cooldown keeps written lines from replicating again
// soon (only lines that stay read-only keep a replica). Writes held for a line
// wait in order and are released one per ack; an ack saying home has no replica
// (evicted, dropped, cancelled) clears the owner's flag and releases the rest.
//
// A write racing a replica fill must not leave stale data at home: an update
// that finds the replica pending cancels it, and one that finds fills still
// in flight for a present replica drops it. Writes home sends to DRAM (owner
// nacks, the owner's sent-home stores and atomics) drop the replica too. A
// dropped replica is not made again for cooldown cycles.
// ---------------------------------------------------------------------------

void memory_sub_partition::count_forward_for_replica(mem_fetch *mf,
                                                     unsigned long long now) {
  assert(m_config->l2_replication_enabled);
  assert(mf->is_dir_forwarded() && !mf->isatomic());
  const new_addr_type block = m_config->m_L2_config.block_addr(mf->get_addr());
  assert(m_config->get_dest_chiplet(block) == m_chiplet_id);
  migration_directory::entry_t *e = m_migration_dir.entry(block);
  assert(e && "forwarded a read of a line without a directory entry");
  assert(now >= e->window_start);
  if (now - e->window_start > m_config->l2_replication_window) {
    // Only a count that had not reached the threshold is lost: the window
    // decided nothing for one that had.
    if (e->fwd_reads > 0 && e->fwd_reads < m_config->l2_replication_threshold &&
        e->replica == migration_directory::REPLICA_NONE) {
      ++m_stats->l2_replication_window_resets[m_id];
    }
    e->window_start = now;
    e->fwd_reads = 0;
  }
  ++e->fwd_reads;
  bool want = false;
  if (e->replica != migration_directory::REPLICA_NONE) {
    // Pending or present: this sector is missing from it, bring it too.
    want = true;
    ++m_stats->l2_replica_sector_fills[m_id];
  } else if (e->fwd_reads >= m_config->l2_replication_threshold) {
    if (now < e->replica_cooldown_until) {
      ++m_stats->l2_replica_blocked_cooldown[m_id];
    } else if (e->replica_fills_inflight != 0) {
      // No fill of an earlier, cancelled replica may still be in flight: it
      // would carry data from before the write that cancelled it.
      ++m_stats->l2_replica_blocked_inflight[m_id];
    } else {
      e->replica = migration_directory::REPLICA_PENDING;
      want = true;
      ++m_stats->l2_replica_triggers[m_id];
    }
  }
  if (want) {
    mf->set_replica_fill(e->id);
    ++e->replica_fills_inflight;
    ++m_stats->l2_replica_requests[m_id];
  }
}

void memory_sub_partition::on_replica_fill_reply(mem_fetch *mf, bool nacked) {
  assert(m_config->l2_replication_enabled);
  assert(mf->is_replica_fill() && mf->is_dir_forwarded());
  const new_addr_type block = m_config->m_L2_config.block_addr(mf->get_addr());
  assert(m_config->get_dest_chiplet(block) == m_chiplet_id);
  migration_directory::entry_t *e = m_migration_dir.entry(block);
  // The entry went away (owner eviction, directory conflict) or was made
  // anew since: this fill belongs to no replica.
  if (!e || e->id != mf->replica_entry_id()) return;
  assert(e->replica_fills_inflight > 0);
  --e->replica_fills_inflight;
  const unsigned long long now =
      m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
  bool installed = false;
  if (!nacked && e->replica != migration_directory::REPLICA_NONE) {
    // Home never allocates a line it tracks as migrated (its misses go to
    // the owner or bypass to DRAM), so no fill can be pending on it.
    assert(!m_L2cache->is_line_busy(mf->get_addr()) &&
           "fill pending on a line home tracks as migrated");
    assert(!m_in_replica_fill);
    m_in_replica_fill = true;
    installed = m_L2cache->fill_clean(mf->get_addr(), now,
                                      mf->get_access_sector_mask());
    m_in_replica_fill = false;
  }
  if (installed) {
    if (e->replica == migration_directory::REPLICA_PENDING) {
      e->replica = migration_directory::REPLICA_PRESENT;
      e->replica_hits = 0;
      ++m_stats->l2_replications[m_id];
    }
  } else if (e->replica == migration_directory::REPLICA_PENDING &&
             e->replica_fills_inflight == 0) {
    // No fill made it (owner nacked, or no clean way at home): give up for
    // now. The owner may still think it is replicated; its next update's
    // ack tells it otherwise. (The last fill decides which one it was.)
    e->replica = migration_directory::REPLICA_NONE;
    e->replica_cooldown_until = now + m_config->l2_replication_cooldown;
    ++m_stats->l2_replica_cancels[m_id];
    if (nacked) {
      ++m_stats->l2_replica_cancels_nack[m_id];
    } else {
      ++m_stats->l2_replica_cancels_no_way[m_id];
    }
  }
}

bool memory_sub_partition::replica_write_must_wait(mem_fetch *mf) const {
  assert(m_config->l2_replication_enabled);
  if (mf->is_home_writeback() || mf->get_type() == WRITE_FORWARD) return false;
  const bool write = mf->get_type() == WRITE_REQUEST ||
                     (mf->get_type() == READ_REQUEST && mf->isatomic());
  if (!write) return false;
  // Only peer-homed lines are owned here.
  if (mf->get_dest_chiplet() == m_chiplet_id) return false;
  const new_addr_type block = m_config->m_L2_config.block_addr(mf->get_addr());
  // Behind writes already held for the line (in order), even if it is no
  // longer replicated or owned: they decide where it goes on release.
  if (m_replica_pending.count(block)) return true;
  if (!m_owned_replicated.count(block)) return false;
  assert(m_owned_migrated.count(block) && "replicated line not owned");
  return true;
}

mem_fetch *memory_sub_partition::new_replica_update(const mem_fetch *write) {
  const new_addr_type block =
      m_config->m_L2_config.block_addr(write->get_addr());
  const unsigned home = m_config->get_dest_chiplet(block);
  assert(home != m_chiplet_id);
  mem_fetch *msg = new_migration_message(MIGRATION_REPLICA_UPDATE, block, home);
  // An atomic's result only exists once it runs, so home drops its replica.
  // Under -l2_replication_invalidate every write does: the line stops being
  // replicated, and later writes to it need no update.
  if (write->isatomic() || m_config->l2_replication_invalidate) {
    msg->set_replica_drop();
  }
  auto s = m_replica_serve_stamp.find(block);
  m_replica_update_stamp[block] =
      s == m_replica_serve_stamp.end() ? 0 : s->second;
  ++m_stats->l2_replica_updates[m_id];
  return msg;
}

void memory_sub_partition::park_replica_write(mem_fetch *mf, bool from_icnt) {
  assert(m_config->l2_replication_enabled);
  const new_addr_type block = m_config->m_L2_config.block_addr(mf->get_addr());
  std::deque<replica_write_t> &q = m_replica_pending[block];
  const bool first = q.empty();
  replica_write_t w;
  w.mf = mf;
  w.from_icnt = from_icnt;
  q.push_back(w);
  ++m_stats->l2_replica_writes_parked[m_id];
  if (first) {
    // A line has held writes only while an update is in flight, so the
    // first write held for it starts one (sent as the peer queue has room).
    assert(m_owned_replicated.count(block));
    m_migration_msg_queue.push_back(new_replica_update(mf));
  }
  assert(m_replica_update_stamp.count(block));
}

void memory_sub_partition::drop_replica(migration_directory::entry_t *e,
                                        new_addr_type block,
                                        enum replica_drop_reason reason) {
  assert(m_config->l2_replication_enabled);
  assert(e && e->valid && e->block_addr == block);
  const unsigned long long now =
      m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
  switch (e->replica) {
    case migration_directory::REPLICA_NONE:
      return;
    case migration_directory::REPLICA_PENDING:
      // Its fills will find it gone and not install. Every caller but the
      // test drop (present replicas only) is a write to the line.
      assert(reason != REPLICA_DROP_TEST);
      e->replica = migration_directory::REPLICA_NONE;
      e->replica_cooldown_until = now + m_config->l2_replication_cooldown;
      ++m_stats->l2_replica_cancels[m_id];
      ++m_stats->l2_replica_cancels_write[m_id];
      return;
    case migration_directory::REPLICA_PRESENT: {
      // State first, so the evict hook does not count it again.
      e->replica = migration_directory::REPLICA_NONE;
      e->replica_cooldown_until = now + m_config->l2_replication_cooldown;
      const enum line_invalidate_result r =
          m_L2cache->invalidate_line(block, false, nullptr);
      assert(r == LINE_INVALIDATED &&
             "a present replica is resident, clean and never busy");
      (void)r;
      ++m_stats->l2_replica_drops[m_id];
      switch (reason) {
        case REPLICA_DROP_HOME_WRITE:
          ++m_stats->l2_replica_drops_home_write[m_id];
          break;
        case REPLICA_DROP_MEMCPY:
          ++m_stats->l2_replica_drops_memcpy[m_id];
          break;
        case REPLICA_DROP_OWNER_WRITE:
          ++m_stats->l2_replica_drops_owner_write[m_id];
          break;
        case REPLICA_DROP_FILL_RACE:
          ++m_stats->l2_replica_drops_fill_race[m_id];
          break;
        case REPLICA_DROP_TEST:
          ++m_stats->l2_replica_drops_test[m_id];
          break;
        default:
          assert(0 && "bad replica drop reason");
      }
      note_replica_gone(e);
      return;
    }
  }
  assert(0 && "bad replica state");
}

void memory_sub_partition::note_replica_gone(
    const migration_directory::entry_t *e) {
  assert(m_config->l2_replication_enabled);
  assert(e);
  if (e->replica_hits == 0) ++m_stats->l2_replica_dead_drops[m_id];
}

void memory_sub_partition::note_sm_read_access(
    mem_fetch *mf, enum cache_request_status pre_probe,
    enum cache_request_status status) {
  assert(m_config->l2_migration_enabled);
  assert(!mf->is_write() && !mf->isatomic());
  assert(mf->get_src_chiplet() == m_chiplet_id);
  assert(status == HIT || status == MISS);
  const bool home_local = mf->get_dest_chiplet() == m_chiplet_id;
  switch (pre_probe) {
    case HIT: {
      assert(status == HIT);
      if (!home_local) {
        mf->set_l2_read_path(L2_PATH_OWNED_HIT);
        return;
      }
      // Home allocates no line it tracks as migrated, so a hit on a tracked
      // line is on its replica (or on a copy that came back before the line
      // migrated, see try_migrate_line(), which is not a replica).
      migration_directory::entry_t *e =
          m_config->l2_replication_enabled
              ? m_migration_dir.entry(
                    m_config->m_L2_config.block_addr(mf->get_addr()))
              : nullptr;
      if (e && e->replica == migration_directory::REPLICA_PRESENT) {
        ++e->replica_hits;
        ++m_stats->l2_replica_hits[m_id];
        mf->set_l2_read_path(L2_PATH_REPLICA_HIT);
      } else {
        mf->set_l2_read_path(L2_PATH_LOCAL_HIT);
      }
      return;
    }
    case HIT_RESERVED:
      // Merged into a fill already on its way (access() reports a MISS).
      assert(status == MISS);
      mf->set_l2_read_path(L2_PATH_MSHR_MERGED);
      return;
    case MISS:
    case SECTOR_MISS:
      assert(status == MISS);
      mf->set_l2_read_path(home_local ? L2_PATH_LOCAL_MISS : L2_PATH_REMOTE);
      return;
    default:
      assert(0 && "accepted read with an unexpected tag probe");
  }
}

void memory_sub_partition::apply_replica_update(mem_fetch *msg) {
  assert(m_config->l2_replication_enabled);
  assert(msg->get_type() == MIGRATION_REPLICA_UPDATE);
  const new_addr_type block = msg->get_addr();
  assert(m_config->get_dest_chiplet(block) == m_chiplet_id &&
         "replica update sent to a bank that is not home");
  migration_directory::entry_t *e = m_migration_dir.entry(block);
  bool present = false;
  if (e) {
    assert(e->owner == msg->get_src_chiplet() &&
           "replica update from a chiplet that is not the owner");
    if (e->replica == migration_directory::REPLICA_PRESENT &&
        !msg->is_replica_drop() && e->replica_fills_inflight == 0) {
      // The write's data goes into the replica (a timing model: the
      // replica's tags already cover what it holds), which stays clean.
      unsigned long long alloc_time = 0;
      assert(m_L2cache->find_resident_line(block, &alloc_time) &&
             "present replica not resident at home");
      (void)alloc_time;
      present = true;
    } else {
      // Pending: the fill would carry data from before this write. Present
      // with fills in flight: same for them. Atomic: no data to update with.
      drop_replica(e, block,
                   msg->is_replica_drop() ? REPLICA_DROP_OWNER_WRITE
                                          : REPLICA_DROP_FILL_RACE);
    }
  }
  mem_fetch *ack = new_migration_message(MIGRATION_REPLICA_ACK, block,
                                         msg->get_src_chiplet());
  ack->set_replica_present(present);
  m_migration_msg_queue.push_back(ack);
}

void memory_sub_partition::apply_replica_ack(mem_fetch *msg) {
  assert(m_config->l2_replication_enabled);
  assert(msg->get_type() == MIGRATION_REPLICA_ACK);
  const new_addr_type block = msg->get_addr();
  assert(m_config->get_dest_chiplet(block) != m_chiplet_id);
  auto it = m_replica_pending.find(block);
  assert(it != m_replica_pending.end() && !it->second.empty() &&
         "replica ack with no write waiting for it");
  if (!msg->is_replica_present()) {
    ++m_stats->l2_replica_absent_acks[m_id];
    // Home had no replica when the update arrived. Unless this owner has
    // served a new replica request since sending it (home may be making a
    // new replica the ack knows nothing about), stop updating home.
    auto s = m_replica_serve_stamp.find(block);
    const unsigned long long served =
        s == m_replica_serve_stamp.end() ? 0 : s->second;
    assert(m_replica_update_stamp.count(block));
    if (served == m_replica_update_stamp[block]) {
      m_owned_replicated.erase(block);
    } else {
      ++m_stats->l2_replica_stale_acks[m_id];
    }
  }
  // Release the write this ack is for.
  if (msg->is_replica_present()) it->second.front().mf->set_replica_acked();
  m_replica_replay.push_back(it->second.front());
  it->second.pop_front();
  if (it->second.empty()) {
    m_replica_pending.erase(it);
    m_replica_update_stamp.erase(block);
  } else if (m_owned_replicated.count(block)) {
    // Still replicated: the next held write updates home in turn.
    m_migration_msg_queue.push_back(new_replica_update(it->second.front().mf));
  } else {
    // Not replicated (or no longer owned): release the rest, in order.
    for (const replica_write_t &w : it->second) m_replica_replay.push_back(w);
    m_replica_pending.erase(it);
    m_replica_update_stamp.erase(block);
  }
}

void memory_sub_partition::forget_owned_replica(new_addr_type block) {
  m_owned_replicated.erase(block);
  m_replica_serve_stamp.erase(block);
  // m_replica_update_stamp stays while writes are held: their acks use it.
}

void memory_sub_partition::check_owner_write(const mem_fetch *mf) const {
  assert(m_config->l2_replication_check);
  const new_addr_type block = m_config->m_L2_config.block_addr(mf->get_addr());
  const unsigned home = m_config->get_dest_chiplet(block);
  assert(home != m_chiplet_id);
  const memory_sub_partition *h =
      m_gpu->get_sub_partition(bank_on_chiplet(home));
  const migration_directory::entry_t *e = h->get_migration_dir().entry(block);
  if (e && e->replica == migration_directory::REPLICA_PRESENT) {
    // Home holds a replica as this write happens: it must have taken the
    // write's update first, or it is now stale.
    assert(mf->is_replica_acked() &&
           "owner wrote a line without updating home's replica");
  }
}

void memory_sub_partition::check_replication_invariants() const {
  assert(m_config->l2_replication_check);
  for (new_addr_type block : m_owned_replicated) {
    assert(m_owned_migrated.count(block) && "replicated line not owned");
  }
  for (const auto &p : m_replica_pending) {
    assert(!p.second.empty() && "empty held-write queue");
    assert(m_replica_update_stamp.count(p.first));
  }
  for (const migration_directory::entry_t &e : m_migration_dir.all_entries()) {
    if (!e.valid) continue;
    assert(m_config->get_dest_chiplet(e.block_addr) == m_chiplet_id);
    if (e.replica == migration_directory::REPLICA_PENDING) {
      assert(e.replica_fills_inflight > 0 && "pending replica with no fill");
    }
    if (e.replica != migration_directory::REPLICA_PRESENT) continue;
    // The replica is in home's L2.
    unsigned long long alloc_time = 0;
    assert(m_L2cache->find_resident_line(e.block_addr, &alloc_time) &&
           "present replica not resident");
    (void)alloc_time;
    // An owner that still owns the line knows to update home.
    const memory_sub_partition *o =
        m_gpu->get_sub_partition(bank_on_chiplet(e.owner));
    if (o->owns_migrated_line(e.block_addr)) {
      assert(o->believes_replicated(e.block_addr) &&
             "home holds a replica its owner does not update");
    }
  }
}

void memory_sub_partition::drop_replica_of(new_addr_type block) {
  assert(m_config->l2_replication_enabled);
  assert(block == m_config->m_L2_config.block_addr(block));
  assert(m_config->get_dest_chiplet(block) == m_chiplet_id);
  migration_directory::entry_t *e = m_migration_dir.entry(block);
  if (e) drop_replica(e, block, REPLICA_DROP_MEMCPY);
}
