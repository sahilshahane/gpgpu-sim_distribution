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

#ifndef MEM_FETCH_H
#define MEM_FETCH_H

#include <bitset>
#include <cassert>
#include <memory>
#include <vector>
#include "../abstract_hardware_model.h"
#include "addrdec.h"

enum mf_type {
  READ_REQUEST = 0,
  WRITE_REQUEST,
  READ_REPLY,  // send to shader
  WRITE_ACK,
  WRITE_FORWARD,  // write request sent to other chiplet
  // AFM migration control messages between the two chiplets' L2 banks
  MIGRATION_DIR_INV,    // owner -> home: owner evicted a migrated line
  MIGRATION_OWNER_INV,  // home -> owner: directory evicted the line's entry
  // -l2_replication_enabled: before writing a line it knows is replicated at
  // home, the owner sends the write's data (or, for an atomic, a drop) to
  // home and waits for the ack; the ack says whether home's replica is still
  // there.
  MIGRATION_REPLICA_UPDATE,  // owner -> home
  MIGRATION_REPLICA_ACK,     // home -> owner
};

// The path a load took through the L2s (-l2_migration_enabled), for the
// per-path load latency at the SM. Set once per SM request: at the first L2
// access of its own bank that is not a reservation fail, or where the
// migration directory routes it instead.
enum l2_read_path {
  L2_PATH_NONE = 0,
  L2_PATH_LOCAL_HIT,      // home-local line, hit (not a replica)
  L2_PATH_REPLICA_HIT,    // home-local migrated line, hit on home's replica
  L2_PATH_LOCAL_MISS,     // home-local line, miss sent to this chiplet's DRAM
  L2_PATH_OWNED_HIT,      // peer-homed line, hit in this chiplet's L2
  L2_PATH_REMOTE,         // peer-homed line, miss sent to the peer chiplet
  L2_PATH_MSHR_MERGED,    // merged into an outstanding fill (HIT_RESERVED)
  L2_PATH_FWD_OWNER_HIT,  // home-local migrated line, served by the owner
  L2_PATH_FWD_NACK,       // home-local migrated line, owner nacked, home DRAM
  L2_PATH_N
};
extern const char *l2_read_path_name[L2_PATH_N];

#define MF_TUP_BEGIN(X) enum X {
#define MF_TUP(X) X
#define MF_TUP_END(X) \
  }                   \
  ;
#include "mem_fetch_status.tup"
#undef MF_TUP_BEGIN
#undef MF_TUP
#undef MF_TUP_END

class memory_config;
class mem_fetch {
 public:
  mem_fetch(const mem_access_t &access, const warp_inst_t *inst,
            unsigned long long streamID, unsigned ctrl_size, unsigned wid,
            unsigned sid, unsigned tpc, const memory_config *config,
            unsigned long long cycle, mem_fetch *original_mf = NULL,
            mem_fetch *original_wr_mf = NULL);
  mem_fetch(const mem_access_t &access, std::shared_ptr<warp_inst_t> inst_ptr,
            unsigned long long streamID, unsigned ctrl_size, unsigned wid,
            unsigned sid, unsigned tpc, const memory_config *config,
            unsigned long long cycle, mem_fetch *original_mf = NULL,
            mem_fetch *original_wr_mf = NULL);
  ~mem_fetch();

  void set_status(enum mem_fetch_status status, unsigned long long cycle);
  void set_reply() {
    assert(m_access.get_type() != L1_WRBK_ACC &&
           m_access.get_type() != L2_WRBK_ACC);
    if (m_type == READ_REQUEST) {
      assert(!get_is_write());
      m_type = READ_REPLY;
    } else if (m_type == WRITE_REQUEST) {
      assert(get_is_write());
      m_type = WRITE_ACK;
    }
  }
  bool is_read_reply() const { return m_type == READ_REPLY; }
  bool is_write_ack() const { return m_type == WRITE_ACK; }
  bool is_reply() const { return is_read_reply() || is_write_ack(); }
  void do_atomic();

  void print(FILE *fp, bool print_inst = true) const;

  void set_write_interchip(uint32_t dest_chiplet);

  const addrdec_t &get_tlx_addr() const { return m_raw_addr; }
  void set_chip(unsigned chip_id) { m_raw_addr.chip = chip_id; }
  void set_partition(unsigned sub_partition_id) {
    m_raw_addr.sub_partition = sub_partition_id;
  }
  unsigned get_data_size() const { return m_data_size; }
  void set_data_size(unsigned size) { m_data_size = size; }
  unsigned get_ctrl_size() const { return m_ctrl_size; }
  unsigned size() const { return m_data_size + m_ctrl_size; }
  bool is_write() { return m_access.is_write(); }
  void set_addr(new_addr_type addr) { m_access.set_addr(addr); }
  new_addr_type get_addr() const { return m_access.get_addr(); }
  unsigned get_access_size() const { return m_access.get_size(); }
  new_addr_type get_partition_addr() const { return m_partition_addr; }
  unsigned get_sub_partition_id() const { return m_raw_addr.sub_partition; }
  unsigned get_dest_chiplet() const { return m_dest_chiplet; }
  unsigned get_src_chiplet() const { return m_src_chiplet; }
  bool get_is_write() const { return m_access.is_write(); }
  unsigned get_request_uid() const { return m_request_uid; }
  unsigned get_sid() const { return m_sid; }
  unsigned get_tpc() const { return m_tpc; }
  unsigned get_wid() const { return m_wid; }
  bool istexture() const;
  bool isconst() const;
  enum mf_type get_type() const { return m_type; }
  bool isatomic() const;

  void set_return_timestamp(unsigned t) { m_timestamp2 = t; }
  void set_icnt_receive_time(unsigned t) { m_icnt_receive_time = t; }
  unsigned get_timestamp() const { return m_timestamp; }
  unsigned get_return_timestamp() const { return m_timestamp2; }
  unsigned get_icnt_receive_time() const { return m_icnt_receive_time; }
  unsigned long long get_streamID() const { return m_streamID; }

  enum mem_access_type get_access_type() const { return m_access.get_type(); }
  void set_access_type(enum mem_access_type type) { m_access.set_type(type); }
  const active_mask_t &get_access_warp_mask() const {
    return m_access.get_warp_mask();
  }
  mem_access_byte_mask_t get_access_byte_mask() const {
    return m_access.get_byte_mask();
  }
  mem_access_sector_mask_t get_access_sector_mask() const {
    return m_access.get_sector_mask();
  }
  const mem_access_t &get_mem_access() const { return m_access; }

  address_type get_pc() const {
    return (!m_inst || m_inst->empty()) ? -1 : m_inst->pc;
  }
  const warp_inst_t &get_inst() { return *m_inst; }
  enum mem_fetch_status get_status() const { return m_status; }

  const memory_config *get_mem_config() { return m_mem_config; }

  unsigned get_num_flits(bool simt_to_mem);

  mem_fetch *get_original_mf() { return original_mf; }
  mem_fetch *get_original_wr_mf() { return original_wr_mf; }

  static void *operator new(size_t size);
  static void operator delete(void *ptr) noexcept;

  // A read accepted by its home L2 bank (hit or miss) owes a line-counter
  // update, applied when the reply actually leaves the bank
  // (memory_sub_partition::pop()). line_alloc_time identifies the residency
  // of the line it read.
  void set_line_counter_read(int delta, unsigned long long line_alloc_time) {
    assert(!m_line_counter_read_pending);
    m_line_counter_read_pending = true;
    m_line_counter_delta = delta;
    m_line_counter_alloc_time = line_alloc_time;
  }
  void clear_line_counter_read() {
    assert(m_line_counter_read_pending);
    m_line_counter_read_pending = false;
  }
  bool line_counter_read_pending() const { return m_line_counter_read_pending; }

  // AFM migration (-l2_migration_enabled), see memory_sub_partition.
  // Turns this mem_fetch into a migration control message (no data) from
  // src_chiplet to the line's L2 bank sub_partition on dest_chiplet.
  void set_migration_message(enum mf_type type, unsigned src_chiplet,
                             unsigned dest_chiplet, unsigned sub_partition,
                             unsigned chip) {
    assert(type == MIGRATION_DIR_INV || type == MIGRATION_OWNER_INV ||
           type == MIGRATION_REPLICA_UPDATE || type == MIGRATION_REPLICA_ACK);
    assert(src_chiplet != dest_chiplet);
    m_type = type;
    m_src_chiplet = src_chiplet;
    m_dest_chiplet = dest_chiplet;
    m_raw_addr.sub_partition = sub_partition;
    m_raw_addr.chip = chip;
  }
  bool is_migration_message() const {
    return m_type == MIGRATION_DIR_INV || m_type == MIGRATION_OWNER_INV ||
           m_type == MIGRATION_REPLICA_UPDATE ||
           m_type == MIGRATION_REPLICA_ACK;
  }
  // Read reply that moves its line from the home bank to the requester.
  void set_migrated_reply() {
    assert(m_type == READ_REPLY && !m_migrated_reply);
    m_migrated_reply = true;
  }
  bool is_migrated_reply() const { return m_migrated_reply; }
  // Home-chiplet read (atomics included) or store the home directory sent on
  // to the line's owner.
  void set_dir_forwarded() {
    assert((m_type == READ_REQUEST || m_type == WRITE_REQUEST) &&
           !m_dir_forwarded);
    m_dir_forwarded = true;
  }
  bool is_dir_forwarded() const { return m_dir_forwarded; }
  // A dir-forwarded read or store the owner could not serve, sent back to
  // home.
  void set_owner_nack() {
    assert(m_dir_forwarded && !m_owner_nack);
    assert(m_type == READ_REQUEST || m_type == WRITE_REQUEST);
    m_owner_nack = true;
  }
  bool is_owner_nack() const { return m_owner_nack; }
  // Read or store the home bank sends straight to DRAM without allocating in
  // its L2 (the line is migrated); a read's data goes back to the requester
  // only, a store just updates home DRAM.
  void set_home_bypass() {
    assert((m_type == READ_REQUEST || m_type == WRITE_REQUEST) &&
           !m_home_bypass);
    m_home_bypass = true;
  }
  bool is_home_bypass() const { return m_home_bypass; }
  // Writeback of a migrated line's dirty data from the owner's L2 (the
  // src_chiplet) to the line's home DRAM, where the home bank sends it
  // straight to DRAM without allocating in its L2.
  void set_home_writeback(unsigned src_chiplet) {
    assert(m_type == WRITE_REQUEST && get_is_write());
    assert(get_access_type() == L2_WRBK_ACC);
    assert(!m_home_writeback);
    assert(src_chiplet != m_dest_chiplet &&
           "home writeback from the line's own home");
    m_src_chiplet = src_chiplet;
    m_home_writeback = true;
  }
  bool is_home_writeback() const { return m_home_writeback; }
  // Store or atomic from a chiplet that does not own its line, sent straight
  // to the line's home bank without touching the requester's L2 (AFM keeps
  // a line's data at one chiplet only); the reply comes back the same way.
  void set_sent_home() {
    assert(m_type == WRITE_REQUEST || (m_type == READ_REQUEST && isatomic()));
    assert(!m_sent_home && !m_dir_forwarded);
    m_sent_home = true;
  }
  bool is_sent_home() const { return m_sent_home; }
  // -l2_replication_enabled. A home read forwarded to the owner whose reply
  // should also install a replica at home.
  // entry_id names the directory entry that asked (see migration_directory).
  void set_replica_fill(unsigned long long entry_id) {
    assert(m_type == READ_REQUEST && m_dir_forwarded && !isatomic());
    assert(!m_replica_fill && entry_id != 0);
    m_replica_fill = true;
    m_replica_entry_id = entry_id;
  }
  bool is_replica_fill() const { return m_replica_fill; }
  unsigned long long replica_entry_id() const {
    assert(m_replica_fill);
    return m_replica_entry_id;
  }
  // A write the owner held and released on an ack saying home's replica took
  // its update (for -l2_replication_check).
  void set_replica_acked() { m_replica_acked = true; }
  bool is_replica_acked() const { return m_replica_acked; }
  // A REPLICA_UPDATE for an atomic: home drops its replica (an atomic's
  // result is only known after it runs at the owner).
  void set_replica_drop() {
    assert(m_type == MIGRATION_REPLICA_UPDATE && !m_replica_drop);
    m_replica_drop = true;
  }
  bool is_replica_drop() const { return m_replica_drop; }
  // A REPLICA_ACK: whether home still holds the replica.
  void set_replica_present(bool present) {
    assert(m_type == MIGRATION_REPLICA_ACK);
    m_replica_present = present;
  }
  bool is_replica_present() const {
    assert(m_type == MIGRATION_REPLICA_ACK);
    return m_replica_present;
  }
  // See l2_read_path. Set once.
  void set_l2_read_path(enum l2_read_path p) {
    assert(p != L2_PATH_NONE && p < L2_PATH_N);
    assert(m_l2_read_path == L2_PATH_NONE && "read path set twice");
    m_l2_read_path = p;
  }
  enum l2_read_path get_l2_read_path() const { return m_l2_read_path; }
  int get_line_counter_delta() const { return m_line_counter_delta; }
  unsigned long long get_line_counter_alloc_time() const {
    return m_line_counter_alloc_time;
  }

 private:
  bool m_line_counter_read_pending;
  int m_line_counter_delta;
  unsigned long long m_line_counter_alloc_time;

  enum l2_read_path m_l2_read_path;
  bool m_migrated_reply;
  bool m_replica_fill;
  unsigned long long m_replica_entry_id;
  bool m_replica_acked;
  bool m_replica_drop;
  bool m_replica_present;
  bool m_dir_forwarded;
  bool m_owner_nack;
  bool m_home_bypass;
  bool m_home_writeback;
  bool m_sent_home;

  static std::vector<void *> s_free_list;
  // request source information
  unsigned m_request_uid;
  unsigned m_sid;
  unsigned m_tpc;
  unsigned m_wid;

  // where is this request now?
  enum mem_fetch_status m_status;
  unsigned long long m_status_change;

  // request type, address, size, mask
  mem_access_t m_access;
  unsigned m_data_size;  // how much data is being written
  unsigned
      m_ctrl_size;  // how big would all this meta data be in hardware (does not
                    // necessarily match actual size of mem_fetch)
  new_addr_type
      m_partition_addr;  // linear physical address *within* dram partition
                         // (partition bank select bits squeezed out)
  addrdec_t m_raw_addr;  // raw physical address (i.e., decoded DRAM
                         // chip-row-bank-column address)
  unsigned m_dest_chiplet;
  unsigned m_src_chiplet;
  enum mf_type m_type;

  // statistics
  unsigned
      m_timestamp;  // set to gpu_sim_cycle+gpu_tot_sim_cycle at struct creation
  unsigned m_timestamp2;  // set to gpu_sim_cycle+gpu_tot_sim_cycle when pushed
                          // onto icnt to shader; only used for reads
  unsigned m_icnt_receive_time;  // set to gpu_sim_cycle + interconnect_latency
                                 // when fixed icnt latency mode is enabled

  // requesting instruction (shared to avoid deep-copying per mem_fetch)
  std::shared_ptr<warp_inst_t> m_inst;

  unsigned long long m_streamID;

  static unsigned sm_next_mf_request_uid;

  const memory_config *m_mem_config;
  unsigned icnt_flit_size;

  mem_fetch
      *original_mf;  // this pointer is set up when a request is divided into
                     // sector requests at L2 cache (if the req size > L2 sector
                     // size), so the pointer refers to the original request
  mem_fetch *original_wr_mf;  // this pointer refers to the original write req,
                              // when fetch-on-write policy is used
};

#endif
