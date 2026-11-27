#pragma once
// L3 (disk) tier for the KV cache hierarchy — persistent, self-describing,
// true-LRU.
//
// NInfer's cache is two levels: a device page pool (kv-capacity tokens) and a
// pinned host arena (--host-kv-mib). When the host arena fills, the pressure
// planner used to DROP the affected checkpoints permanently, so the next turn
// of that session paid full prefill recompute. This store is a cold,
// file-backed third level: a host-full event demotes a page run to disk, and
// a later turn restores it (disk read + H2D) instead of recomputing.
//
// PERSISTENCE MODEL (engine restarts happen — watchdog + manual; data that
// dies with the process is worth nothing):
//   * DATA file: 4KiB-aligned slots, each with a 48-byte SELF-DESCRIBING
//     header (magic + content identity + CRC32C + LRU timestamp). Slot
//     placement is managed by the store (free pool), NOT by a hash of the
//     identity — identity->slot lives in the index.
//   * INDEX file (<path>.idx): the identity->slot mapping, rewritten
//     atomically (tmp + rename) whenever the live set changes by default.
//     No power-loss durability guarantee (no fsync/msync).
//   * Open: valid index -> fast path. Missing/corrupt index -> rebuild by
//     scanning slot headers (slow, one-time; CRC-verified).
//
// EVICTION: true LRU over the live set (lowest last_used first). Reads and
// explicit touches refresh last_used, so an active session's pages outlive
// the coldest sessions'.
//
// Self-contained (no CUDA, no engine types): builds and unit-tests in seconds.

#include <cstddef>
#include <atomic>
#include <chrono>
#include <memory>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <map>
#include <unordered_set>
#include <vector>

namespace ninfer {

/** Content identity of one KV page (mirrors the engine's prefix digest). */
struct DiskKVIdentity {
    std::uint64_t lo       = 0;  // rolling digest of the prefix at the page end
    std::uint64_t hi       = 0;
    std::uint32_t tag      = 0;  // engine identity_tag (spec backend | proposal<<8 | dtype<<16)
    std::uint32_t frontier = 0;  // page end token position (observability)

    [[nodiscard]] bool operator==(const DiskKVIdentity&) const noexcept = default;
};

struct DiskKVIdentityHash {
    std::size_t operator()(const DiskKVIdentity& id) const noexcept {
        std::uint64_t h = id.lo;
        h ^= id.hi + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::uint64_t(id.tag) * 0xff51afd7ed558ccdULL;
        h ^= std::uint64_t(id.frontier) * 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 31;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return static_cast<std::size_t>(h);
    }
};

// QueueDeadline is produced ONLY by the bridge's queue-side v2 deadline
// (aged past the deadline with zero completions since submit = workers
// wedged). It is distinct from IOFailure so a real worker-side read failure
// (missing/corrupt/IO) is never misattributed to a wedged queue in forensics.
enum class DiskReadResult { Pending, Success, Missing, BadHeader, BadIdentity, BadCRC, BadSize, IOFailure, Disabled, QueueDeadline };

class DiskKVStore {
public:
    struct Options {
        std::string path;         // data file (created if absent; NEVER truncated)
        std::size_t slot_size    = 0;   // bytes per KV page (engine page stride)
        std::size_t capacity_bytes = 0; // 0 = invalid (one of the two is required)
        std::uint32_t max_slots   = 0;  // explicit capacity (preferred)
        bool verify_crc          = true;
        // Opt-in for workers calling flush_index() at batch/idle/shutdown.
        // Defers new-page publication ONLY; explicit evictions stay eager.
        // Crash/close before flush can lose new pages, never trust stale rows.
        // Destructor does not flush; owner must flush before shutdown.
        bool defer_index_updates = false;
    };

    /** Open the backing file and the identity index. Throws on I/O errors or
     *  a data file laid out for a different geometry. */
    explicit DiskKVStore(Options opts);
    ~DiskKVStore();

    DiskKVStore(const DiskKVStore&)            = delete;
    DiskKVStore& operator=(const DiskKVStore&) = delete;

    [[nodiscard]] std::size_t    slot_size()  const noexcept { return opts_.slot_size; }
    [[nodiscard]] std::uint32_t  slot_count() const noexcept { return max_slots_; }
    [[nodiscard]] std::uint32_t  live_slots() const noexcept;
    [[nodiscard]] std::size_t    used_bytes() const noexcept;
    [[nodiscard]] std::size_t    free_bytes() const noexcept;
    [[nodiscard]] const std::string& path() const noexcept { return opts_.path; }
    [[nodiscard]] bool            index_rebuilt_from_scan() const noexcept { return rebuilt_from_scan_; }

    /** A page evicted during an upsert. The identity enables PAIR eviction:
     *  a KV page lives as (MainKV, BackendKV) under the same identity, and
     *  evicting one side must evict the other (DiskKVBridge::evict_pairs) —
     *  an orphan is dead bytes plus an independent hole process on chains
     *  that must both stay contiguous for a restore at depth E. */
    struct EvictedPage {
        DiskKVIdentity id;
        std::uint32_t slot = 0;
    };

    /** Insert (or refresh) the page. When the store is full, evicts the
     *  LRU page first (its id reported via `evicted`, may be null).
     *  Returns false only when the store is full and no slot was evictable. */
    /** Submit-time read pin: pin the page BEFORE the read job is queued, so a
     *  concurrent bulk eviction can never steal it between submission and
     *  worker pickup (observed 2026-11-17: watermark refills evicted pages the
     *  seed had authorized, 14 seeds/night failed to full recompute). False =
     *  not indexed (honest miss). Counter-based: nested with read_page_result's
     *  own pin is safe; unpin_read must be called once when the read settles. */
    bool pin_read(const DiskKVIdentity& id) {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = index_.find(id);
        if (it == index_.end()) { return false; }
        if (it->second < readers_.size()) { ++readers_[it->second]; }
        return true;
    }
    void unpin_read(const DiskKVIdentity& id) {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = index_.find(id);
        if (it != index_.end() && it->second < readers_.size() && readers_[it->second] != 0) {
            --readers_[it->second];
        }
    }
    bool upsert_page(const DiskKVIdentity& id, std::span<const std::byte> bytes,
                     std::vector<EvictedPage>* evicted = nullptr);

    /** Evict several identities in one pass (single index flush). Skips
     *  protected and mid-read pages, mirroring evict(). */
    void evict_identities(const std::vector<DiskKVIdentity>& ids);

    /** Read the page into `dst` (slot_size bytes). Identity + CRC verified;
     *  refreshes the LRU timestamp. */
    bool read_page(const DiskKVIdentity& id, std::span<std::byte> dst);
    DiskReadResult read_page_result(const DiskKVIdentity& id, std::span<std::byte> dst);

    /** Self-heal: erase an indexed-but-unreadable row regardless of identity
     *  protection (an unreadable protected page protects nothing). Skips
     *  while another reader holds the slot; that reader fails the same read
     *  and drops on its own exit, so the last pin-holder out drops. The next
     *  probe rejects at this frontier and the next spill rewrites the
     *  identity instead of skipping it as "already restorable" — the loop
     *  breaker for the torn-page every-round-full-recompute shape
     *  (observed 2026-11-21). Returns true when a row was erased. */
    bool heal_drop(const DiskKVIdentity& id);

    /** Presence check (cheap; no data read, no LRU refresh). */
    [[nodiscard]] bool contains(const DiskKVIdentity& id) const;

    /** Refresh the slot's LRU timestamp without reading the page. */
    bool touch(const DiskKVIdentity& id);

    /** Refresh ONLY the in-memory LRU position: no mmap header write (avoids
     *  the per-page fault storm), no index dirtying. Used by the engine's
     *  liveness sweep to re-rank eviction by session liveness; the on-disk
     *  header timestamp goes stale, which only flattens the post-restart LRU
     *  order until the first sweep — harmless. */
    bool touch_lru(const DiskKVIdentity& id);

    /** Batch presence + in-memory LRU refresh under a single store lock.
     *  Appends indices of identities NOT currently indexed to `missing` and
     *  returns the number of present hits. Pure RAM (~50 ns/entry, no I/O). */
    std::size_t touch_batch_lru(std::span<const DiskKVIdentity> ids,
                                std::vector<std::size_t>& missing);

    /** Evict a specific page (if it currently holds `id`). */
    bool evict(const DiskKVIdentity& id);

    /** LRU-evict until `free` slots are free. Returns evicted identities. */
    [[nodiscard]] std::vector<DiskKVIdentity> evict_until_free(std::uint32_t free);

    /** Identities of every live page in this store (read-side frontier scan:
     *  the engine matches its own digest chain against each live state
     *  frontier to find a restorable boundary). Bounded by max_slots. */
    [[nodiscard]] std::vector<DiskKVIdentity> live_identities() const;

    /** Slot indices currently live (diagnostics). */
    [[nodiscard]] std::vector<std::uint32_t> live_slot_list() const;

    /** Capacity accounting snapshot (diagnostics). `pinned` counts slots held
     *  by readers_/pins, `protected_n` the identities under a maintenance
     *  protection lease, `lru` the eviction candidates. A saturated family
     *  that cannot evict is always explained by pinned+protected covering the
     *  live set; this names which one grows. */
    struct DebugCounts {
        std::uint32_t max_slots = 0;
        std::size_t   live      = 0;
        std::size_t   free_slots = 0;
        std::size_t   pinned    = 0;
        std::size_t   protected_n = 0;
        std::size_t   lru       = 0;
    };
    [[nodiscard]] DebugCounts debug_counts() const;

    /** Publish pending LRU/index changes (batch/idle/shutdown barrier).
     *  Atomic replacement, NOT an fsync/power-loss durability barrier. */
    void flush_index();

    using ProtectedKeys = std::unordered_set<DiskKVIdentity, DiskKVIdentityHash>;
    // Nonblocking, single maintenance lease. It protects future writes too.
    bool try_protect(std::shared_ptr<const ProtectedKeys> keys) noexcept {
        std::shared_ptr<const ProtectedKeys> empty;
        return std::atomic_compare_exchange_strong(&protected_keys_, &empty, std::move(keys));
    }
    void unprotect() noexcept { std::atomic_store(&protected_keys_, std::shared_ptr<const ProtectedKeys>{}); }

    static constexpr std::size_t kSlotHeaderSize = 48;
    static std::uint64_t crc32c(std::span<const std::byte> data);

private:
    struct Header {  // on-disk, 48 bytes, head of every slot
        std::uint32_t magic     = 0;
        std::uint32_t reserved  = 0;
        std::uint64_t last_used = 0;
        std::uint64_t lo        = 0;
        std::uint64_t hi        = 0;
        std::uint32_t tag       = 0;
        std::uint32_t frontier  = 0;
        std::uint32_t crc       = 0;
        std::uint32_t pad       = 0;
        static constexpr std::uint32_t kMagic = 0x4E44564B;  // 'NKVD'
    };

    struct IdxEntry {  // on-disk index row, 32 bytes
        std::uint64_t lo       = 0;
        std::uint64_t hi       = 0;
        std::uint32_t tag      = 0;
        std::uint32_t frontier = 0;
        std::uint32_t slot     = 0;
        std::uint32_t pad      = 0;
    };

    struct IdxHeader {  // on-disk index header, 32 bytes
        std::uint32_t magic   = 0;  // 'KDVI'
        std::uint32_t version = 0;
        std::uint32_t count   = 0;
        std::uint32_t slot_size = 0;
        std::uint32_t max_slots = 0;
        std::uint64_t clock   = 0;  // LRU timestamp base, survives restarts
        static constexpr std::uint32_t kMagic = 0x4944564B;
    };

    [[nodiscard]] std::size_t slot_bytes() const noexcept;
    [[nodiscard]] std::size_t data_bytes() const noexcept;
    [[nodiscard]] std::size_t trailer_off() const noexcept;
    [[nodiscard]] std::size_t page_off(std::uint32_t slot) const noexcept;
    /** Startup-only: rebuild_from_scan reads headers through the mapping.
     *  Runtime paths must use slot_ids_ / pwrite instead (see
     *  invalidate_slot_header). */
    [[nodiscard]] const Header* slot_hdr_c(std::uint32_t slot) const;

    void create_fresh();
    bool load_index();                    // fast path; false -> caller rebuilds
    void rebuild_from_scan();             // slow path: scan all slot headers
    /** Rewrite the index file atomically (tmp+rename, no fsync on hot path).
     *  A torn index is safe: next open falls back to a header rescan. The
     *  file write runs outside mu_ (index_io_mu_ serializes writers). */
    void serialize_index_unlocked(std::string& blob);
    [[nodiscard]] bool write_index_blob(const std::string& blob);
    std::uint64_t bump_clock() noexcept;
    /** Header I/O for the recycled/stamped slot, via pwrite OUTSIDE mu_ (same
     *  discipline as the payload path). Touching the mmap header inside a mu_
     *  section fault-storms when the guest page cache has been trimmed: the
     *  headers sit 1.8MB apart across a store far larger than VM memory, so a
     *  bulk eviction held mu_ for 17-67s while every probe/read/write queued
     *  behind it (observed: [admit] SLOW inspect_head=14-49s ending exactly at
     *  the "free pool refill evicted=4144" line; [l3-stall] admission /
     *  prefill_step boundary freezes). */
    bool pwrite_full(const std::byte* data, std::size_t bytes, std::int64_t off);
    void record_live(const DiskKVIdentity& id, std::uint32_t crc, std::uint32_t slot,
                     std::uint64_t last_used);
    void lru_insert(std::uint32_t slot, std::uint64_t last_used);
    void lru_erase(std::uint32_t slot) noexcept;
    void release_slot(std::uint32_t slot);
    /** LRU core: evict the lowest-last_used live slot. Pure in-memory: the
     *  victim identity and CRC come from slot_ids_, never from the mmap
     *  header (see invalidate_slot_header for the fault-storm history).
     *  Caller holds mu_. */
    std::optional<EvictedPage> evict_one_lru();

    mutable std::mutex mu_;
    std::shared_ptr<const ProtectedKeys> protected_keys_;
    // O(log n) LRU index (last_used -> slot) plus slot->iterator. Replaces
    // evict_one_lru's O(n) full-index scan, which touched every slot's mmap
    // header page (~26K faults per scan on a store larger than VM memory)
    // while holding mu_ for minutes once the store was full.
    std::map<std::uint64_t, std::uint32_t> lru_;
    std::unordered_map<std::uint32_t, std::map<std::uint64_t, std::uint32_t>::iterator> lru_slot_;
    // Wall-clock last-touch per slot (steady ns). The logical LRU stamp ranks
    // victims, but a page may be too YOUNG to sacrifice at all: an agent
    // session's chain whose continuation was reaped during a tool-call gap
    // has no sweep to protect it, and LRU-under-capacity ate exactly those
    // chains (observed 2026-11-15: resuming sessions recomputed 40-130K
    // tokens because their disk chain had aged out). NINFER_L3_EVICTION_GRACE_S
    // (0 = off) shields recently-touched pages from eviction unless the scan
    // bound finds nothing older.
    std::vector<std::int64_t> slot_touch_ns_;
    [[nodiscard]] static std::int64_t eviction_grace_ns() noexcept;
    void stamp_slot_wall(std::uint32_t slot) noexcept;
    // Short-TTL cache of live_identities(): the admission probe calls it
    // thousands of times per second while a transaction stalls, and the full
    // index copy under mu_ starved the bridge workers' mu2 sections
    // (observed: 11 upserts never returned from mu2). 250ms staleness is fine
    // for candidate selection because the actual reads verify the pages.
    mutable std::vector<DiskKVIdentity> live_cache_;
    mutable std::chrono::steady_clock::time_point live_cache_at_{};
    bool protected_identity(const DiskKVIdentity& id) const noexcept {
        auto keys = std::atomic_load(&protected_keys_);
        if (!keys) return false;
        return keys->contains(id);
    }
    Options      opts_;
    int          fd_         = -1;
    std::byte*   base_       = nullptr;
    std::size_t  file_bytes_ = 0;
    std::size_t  slot_pitch_ = 0;
    std::uint32_t max_slots_ = 0;
    std::uint64_t clock_     = 0;
    bool         rebuilt_from_scan_ = false;
    bool         index_dirty_ = false; // protected by mu_ after construction
    // Serializes index file WRITERS across the whole snapshot+write cycle. Never held
    // together with mu_: the file write runs OUTSIDE mu_ so a wedged volume cannot
    // freeze every worker's next short mu_ section (observed: flush_index held mu_
    // across the full index rewrite; one hung rename froze the entire store).
    mutable std::mutex index_io_mu_;

    std::unordered_map<DiskKVIdentity, std::uint32_t, DiskKVIdentityHash> index_;
    // Slot -> (identity, data CRC), the in-memory source of truth (protected by
    // mu_). Populated at open (load_index/rebuild_from_scan already validate
    // each header) and at every publish; eviction and the read path consume it
    // instead of touching the mmap header, so no mu_ section ever faults.
    struct SlotMeta {
        DiskKVIdentity id;
        std::uint32_t crc = 0;
    };
    std::unordered_map<std::uint32_t, SlotMeta> slot_ids_;
    // Per-slot in-flight READ count (protected by mu_). Read payloads are
    // CRC-checked and copied OUTSIDE mu_: holding the lock across 1.18MB of
    // CRC+memcpy serialized every reader at ~1.2 ms/page (~980MB/s), while the
    // same NVMe sustains ~880MB/s with only four concurrent streams. A pinned
    // slot must not be recycled under a copy, so eviction skips readers_ != 0.
    std::vector<std::uint32_t> readers_;
    std::vector<std::uint32_t> free_slots_;
    // Free-pool watermark (see upsert_page): when the pool runs dry, the write
    // that hit the empty pool refills it to free_pool_target_ in one LRU pass
    // instead of evicting exactly one page per write. 0 disables (old
    // one-eviction-per-page path). From NINFER_L3_FREE_POOL_PCT, default 4%
    // of capacity (target = 2x).
    std::uint32_t free_pool_low_    = 0;
    std::uint32_t free_pool_target_ = 0;
    // Occupancy watermark pair (user-directed 2026-11-12): when the inline
    // refill runs while occupancy still sits above HIGH, bulk-evict down to
    // LOW in the same pass. The pool refill alone pins occupancy at ~95-97%
    // (three families all measured there), so every write re-triggers
    // eviction churn; the watermark pair makes eviction a rare bulk event
    // and leaves the pool deep for thousands of writes. Env-gated, 0 = off:
    // NINFER_L3_HIGH_WM_PCT / NINFER_L3_LOW_WM_PCT (percent of max_slots).
    std::uint32_t high_wm_slots_ = 0;
    std::uint32_t low_wm_slots_  = 0;
};

} // namespace ninfer
