#pragma once
// Engine-facing facade over DiskKVStore (the L3 disk cold tier).
//
// The engine drives this with per-PAGE content identities and host byte
// spans. One page = one slot in the store.
//
// Identity model (what makes this tier work):
//   The engine maintains a rolling 128-bit digest per token frontier
//   (PrefixShortlistDigests): digest(F) is a pure function of the first F
//   tokens (with their positions). A KV page covering [p*64, F) is
//   content-addressed by digest(F) — recomputable at spill time (from the
//   live sequence) AND at restore time (from the incoming request's own
//   digest chain) with no persistent metadata. Same content in two sessions
//   => same digest => the second spill is an idempotent no-op (free dedupe
//   of shared prefixes).
//
//   `tag` disambiguates KV produced for different engine configurations
//   (speculative backend, proposal head, KV dtype) — identical token
//   prefixes under a different spec backend produce different KV bytes, so
//   the tag is part of the key, exactly like the engine's own
//   CheckpointSummary::shortlist_key identity_tag.
//
//   A miss (evicted, corrupt, or never spilt) returns false and the engine
//   falls back to exactly what it does today (recompute). Strictly
//   better-or-equal.
//
// One family per KV plane: MainKV / BackendKV have different page strides,
// so each owns its own store file.

#include "core/disk_kv_store.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <tuple>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer {

enum class DiskKVKind : std::uint8_t {
    MainKV      = 0,
    BackendKV   = 1,
    StateImage  = 2,  // reserved: state images (GDN recurrent state)
};

/** One queued spill: identity + copied bytes. Engine copies; the bridge's
 *  worker thread does the disk write (off the engine's hot path). */
// Completion acknowledges upsert/readability, NOT durable index publication.
// Probe runs on the writer too, so dedupe never waits for the store lock on the engine.
enum class SpillStatus : std::uint8_t { Pending, Present, Missing, Written, Dropped, Failed };
struct SpillCompletion { std::atomic<SpillStatus> status{SpillStatus::Pending}; };
using SpillTicket = std::shared_ptr<SpillCompletion>;

// One bounded batch consumes ONE queue slot and ONE scheduler completion.
inline constexpr std::size_t kDiskKVProbeBatchMax = 32;
struct ProbeBatchCompletion {
    // Read results only after poll(ticket) returns true (acquire publication).
    std::array<SpillStatus, kDiskKVProbeBatchMax> results{};
    std::size_t size = 0;
    std::atomic<bool> ready{false};
};
using ProbeBatchTicket = std::shared_ptr<ProbeBatchCompletion>;

struct SpillJob {
    DiskKVIdentity id;
    DiskKVKind kind;
    std::vector<std::byte> bytes;
    SpillTicket completion;
    std::span<const std::byte> borrowed;
    bool probe = false;
    std::vector<DiskKVIdentity> probe_ids;
    ProbeBatchTicket probe_batch;
    std::shared_ptr<struct ReadCompletion> read;
    std::span<std::byte> read_dst;
    // Pinned at SUBMISSION (store->pin_read): a concurrent bulk eviction can
    // never steal the page between submission and worker pickup. Unpinned by
    // the worker once the read settles. (observed 2026-11-17: watermark
    // refills stole seed pages mid-batch — 14 seeds/night rolled back to full
    // recompute despite the reserve authorizing a deep restore.)
    bool pre_pinned = false;
    // Maintenance work (proactive preparation) must not queue behind a flood of
    // on-demand spills: without this the preparation waited ~1.7s per page and
    // never finished, which is exactly the blocking this path exists to remove.
    bool priority = false;
};

struct ReadCompletion {
    std::atomic<DiskReadResult> result{DiskReadResult::Pending};
    // Set once at ticket creation. A Pending ticket older than the queue deadline means
    // no worker ever dequeued it (all workers wedged in deadline-less store IO): the
    // engine treats that as IOFailure and recomputes honestly instead of waiting forever
    // — the deadline on the dequeued side (bounded_large_read) never starts for a ticket
    // that is never dequeued. (observed: phase-0 seed read Pending for 300s, exit 75.)
    std::chrono::steady_clock::time_point submitted_at{std::chrono::steady_clock::now()};
    // Bridge-wide read-completion timestamp captured at submission; the
    // progress-based deadline compares this against last_read_done_ms().
    std::int64_t progress_at_submit{0};
};
using ReadTicket = std::shared_ptr<ReadCompletion>;

struct DiskKVBridgeStats {
    std::uint64_t spills          = 0;
    std::uint64_t spill_bytes     = 0;
    std::uint64_t spill_dups      = 0;  // identity already restorable (dedupe hit)
    std::uint64_t restores        = 0;
    std::uint64_t restore_bytes   = 0;
    std::uint64_t restore_misses  = 0;
    std::uint64_t evicted_slots   = 0;
    std::uint64_t queue_drops     = 0;  // queue full: page lost (recompute later)
};

class DiskKVBridge {
public:
    struct Options {
        std::string base_path = "";  // parent dir; per-family files <name>.diskkv
        std::size_t main_page_stride    = 0;  // from HostKVPageLayout(MainKV)
        std::size_t backend_page_stride = 0;  // 0 = family disabled
        std::size_t state_page_stride   = 0;  // 0 = family disabled
        // Total spill budget; split across ENABLED families 65/10/37 (main/backend/state).
        std::size_t capacity_bytes = 0;  // 0 = disabled
        // Absolute MainKV budget override (NINFER_L3_MAIN_GIB): when non-zero,
        // the main family takes exactly this many bytes and the share split
        // applies only to backend/state — grows main without touching the
        // other families' on-disk geometries (probe: 2026-11-15 main grew
        // 57.2->69.2 GiB with backend/state byte-identical).
        std::size_t main_budget_override = 0;
        bool verify_crc = true;
    };

    // Request-path reads and maintenance writes have separate worker queues.
    explicit DiskKVBridge(Options opts);
    ~DiskKVBridge();

    DiskKVBridge(const DiskKVBridge&)            = delete;
    DiskKVBridge& operator=(const DiskKVBridge&) = delete;

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    struct ClosureLease {
        std::array<DiskKVStore*, 3> stores{};
        ~ClosureLease() { for (auto* store : stores) if (store) store->unprotect(); }
    };
    std::unique_ptr<ClosureLease> try_protect_closure(
        const std::array<std::vector<DiskKVIdentity>, 3>& ids) {
        auto lease = std::make_unique<ClosureLease>();
        for (unsigned i = 0; i < 3; ++i) {
            if (ids[i].empty()) continue;
            auto* store = family(static_cast<DiskKVKind>(i)).store.get();
            if (!store || ids[i].size() > store->slot_count()) return {};
            auto keys = std::make_shared<const DiskKVStore::ProtectedKeys>(ids[i].begin(), ids[i].end());
            if (!store->try_protect(std::move(keys))) return {};
            lease->stores[i] = store;
        }
        return lease;
    }

    /** Spill one page. The bytes are copied into a bounded queue and written
     *  by a background thread: the caller only pays one memcpy (host pages
     *  are released by the engine right after this call, so synchronous disk
     *  IO would stall the pressure/eviction path for seconds). Returns true
     *  if the page is queued (or already restorable); false if the family is
     *  disabled or the queue is full (restore will fall back to recompute). */
    bool spill_page(const DiskKVIdentity& id, DiskKVKind kind, std::span<const std::byte> bytes);

    /** Backpressure-aware spill for the owner-death path: waits up to
     *  `timeout` for a free queue slot instead of dropping the page. A dropped
     *  page breaks the contiguous prefix chain (restore walks from 0 and stops
     *  at the first miss), costing a full recompute. Returns true if queued
     *  (or already restorable); false on timeout / disabled / shutdown. */
    bool spill_page_wait(const DiskKVIdentity& id, DiskKVKind kind,
                         std::span<const std::byte> bytes, std::chrono::milliseconds timeout);

    /** Fire-and-forget large spill (state images ~146 MiB): copies `bytes`
     *  into a ring-owned buffer on the calling thread, then hands the write
     *  to a transient thread and returns immediately. The persisted page
     *  becomes restorable atomically when the write lands; until then
     *  probe/contains simply miss and restores degrade to an older frontier
     *  plus delta recompute. `wait_for_slot`: the load-bearing owner-death
     *  states fall back to the bounded synchronous write when every ring
     *  slot is busy - a silently skipped endpoint state orphans the whole
     *  persisted chain (observed: agent hit rate 82% -> 51% with a 4-slot
     *  ring under six concurrent chains). Best-effort anchors pass false.
     *  False (skip) only when !wait_for_slot, the family is disabled, the
     *  volume breaker is tripped, or this identity is already restorable.
     *  `bytes` only needs to live until this call returns. */
    bool spill_page_async(const DiskKVIdentity& id, DiskKVKind kind,
                          std::span<const std::byte> bytes, bool wait_for_slot);

    /** Request-path variant: claim a ring slot waiting AT MOST `max_wait`, then
     *  DROP the page (return false) instead of degrading to the bounded
     *  synchronous disk write. The synchronous fallback is right for
     *  owner-death states (nothing else will ever persist them), but it is
     *  fatal on the engine boundary: the seam anchor calls this from
     *  advance_prefill, and a saturated ring under a QLC folding stall blocked
     *  the boundary for 11-41 s - three decode-ready requests parked with the
     *  GPU idle while one 146 MiB state image write crawled (observed
     *  2026-11-25 23:48, 37/39 boundary stalls in prefill_step, host time 0 us
     *  during the block and ~850% CPU as the write backlog drained). A dropped
     *  anchor only costs the next turn a shallower restore; a stalled boundary
     *  costs every resident request. */
    bool spill_page_async_bounded(const DiskKVIdentity& id, DiskKVKind kind,
                                  std::span<const std::byte> bytes,
                                  std::chrono::milliseconds max_wait);

    // Null ticket = busy; retry without releasing the owner. No store lock.
    // Borrowed bytes MUST remain immutable/alive until poll != Pending,
    // including cancellation. Worker never accesses SequenceState.
    SpillTicket try_probe(const DiskKVIdentity& id, DiskKVKind kind);
    /** Nonblocking queue admission; one homogeneous batch, 1..32 identities.
     *  Identities are COPIED before return; no borrowed owner/page memory.
     *  Null = busy/shutdown: retry the ENTIRE unchanged batch, no drops counted.
     *  Empty/oversized input throws invalid_argument; allocation may throw.
     *  Disabled bridge/family or invalid kind completes every page as Failed.
     *  Results preserve input order (including duplicates); read only after
     *  poll returns true. Present is a contains() snapshot, not a CRC check,
     *  reservation, cross-page atomic snapshot, or durable-write guarantee.
     *  Tickets can outlive bridge destruction, which drains accepted work.
     *  Dropping a ticket does not cancel work; caller must not mutate results.
     *  Like all bridge methods, submission must not race bridge destruction. */
    ProbeBatchTicket try_probe_batch(std::span<const DiskKVIdentity> ids, DiskKVKind kind);
    static bool poll(const ProbeBatchTicket& ticket) noexcept {
        return ticket->ready.load(std::memory_order_acquire);
    }
    SpillTicket try_submit(const DiskKVIdentity& id, DiskKVKind kind,
                           std::span<const std::byte> bytes);
    // Busy preserves bytes; accepted jobs own their payload through completion.
    SpillTicket try_submit_owned(const DiskKVIdentity& id, DiskKVKind kind,
                                 std::vector<std::byte>& bytes);
    // Maintenance lane: same ownership contract, but workers drain it first.
    SpillTicket try_submit_owned_priority(const DiskKVIdentity& id, DiskKVKind kind,
                                          std::vector<std::byte>& bytes);
    static SpillStatus poll(const SpillTicket& ticket) noexcept {
        return ticket->status.load(std::memory_order_acquire);
    }

    /** Wait until queued jobs and their threshold/idle index flushes finish.
     *  Test/diagnostics; tickets alone only acknowledge readable data. */
    // CPU-only worker borrows dst until acquire-poll is terminal. Cancellation
    // does NOT revoke the borrow. Null = busy; no store lock on submission.
    ReadTicket try_read(const DiskKVIdentity& id, DiskKVKind kind, std::span<std::byte> dst);
    // Maintenance lane for the read-back that validates a prepared closure.
    ReadTicket try_read_priority(const DiskKVIdentity& id, DiskKVKind kind, std::span<std::byte> dst);
    // Volume circuit breaker: tripped when a queue-side deadline expires (workers
    // wedged on a hung volume). While tripped, all NEW submissions are rejected
    // instantly (null / false) so callers degrade to recompute instead of piling
    // more IO behind the wedge; after the window the breaker auto-closes (lazy,
    // on the next check) and submissions resume.
    void trip_volume_breaker(std::chrono::milliseconds window) noexcept;
    [[nodiscard]] bool volume_breaker_tripped() const noexcept;
    static DiskReadResult poll(const ReadTicket& ticket) noexcept {
        return ticket->result.load(std::memory_order_acquire);
    }
    // Queue-side deadline: a ticket still Pending after `queue_deadline` since submission
    // was never dequeued by any worker (every worker wedged in deadline-less store IO on a
    // hung volume). The dequeued-side deadline (bounded_large_read, 60s) cannot cover this
    // — it only starts once a worker picks the job up. Treat the expiry as IOFailure so the
    // engine degrades to an honest full recompute instead of waiting forever.
    // (observed: phase-0 seed read Pending for 300s, sentinel exit 75.)
    // Progress-based queue deadline, v2 (2026-11-18): a Pending ticket times
    // out only when NO read has COMPLETED anywhere in the bridge since the
    // ticket was submitted AND its wall age exceeds the deadline. Completion
    // (success or failure) is the only true progress signal: worker dequeues
    // prove nothing (a dequeue of a 154 MiB state read can legitimately run
    // minutes), and pure wall age kills healthy seeds whenever a legal
    // 133K-token prefill occupies the boundary ~21 s (v1 killed 302 seeds in
    // one 6 h window, 2026-11-18 evening — every admission fell to fresh Root).
    // Wedged workers complete nothing, so the deadline only fires on real
    // freezes; busy-but-slow periods never false-fail.
    static DiskReadResult poll(const ReadTicket& ticket,
                               std::chrono::steady_clock::time_point now,
                               std::chrono::milliseconds queue_deadline) noexcept {
        const DiskReadResult result = ticket->result.load(std::memory_order_acquire);
        if (result != DiskReadResult::Pending) { return result; }
        // Duration arithmetic ONLY: the previous form subtracted raw
        // time_since_epoch().count() values (nanoseconds on MSVC AND
        // libstdc++) against queue_deadline.count() (a raw millisecond
        // integer), so "aged" actually meant "30,000 ns = 30 us old" — every
        // Pending ticket timed out at its first poll visit unless another
        // read happened to complete since submission. That masked itself as
        // sporadic seed failures for weeks (v1's 302/6h, the 14/24h and
        // 6/3h windows, 2026-11-21's 31-73ms burst failures) and only
        // survived because busy periods kept advancing last_read_done_ms().
        const bool aged = now - ticket->submitted_at > queue_deadline;
        if (aged && last_read_done_ms().load(std::memory_order_acquire) ==
                        ticket->progress_at_submit) {
            // QueueDeadline (NOT IOFailure): a wedged queue is a different
            // fault from a worker-side read failure, and the seed's forensics
            // must never misname a corrupt page as a queue freeze (the
            // blanket IOFailure here once masked exactly that).
            return DiskReadResult::QueueDeadline;   // aged AND zero completions since submit
        }
        return DiskReadResult::Pending;
    }
    // Milliseconds (steady clock) of the last completed read (success OR
    // failure — any completion proves the worker pool is alive).
    [[nodiscard]] static std::atomic<std::int64_t>& last_read_done_ms() noexcept {
        static std::atomic<std::int64_t> v{0};
        return v;
    }
    static void note_read_done() noexcept {
        last_read_done_ms().store(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count(),
            std::memory_order_release);
    }
    void wait_idle();
    void wait_for_read(const ReadTicket& ticket, std::chrono::milliseconds timeout);

    /** Read one previously spilt page into `dst` (family stride bytes).
     *  Synchronous (reads on the calling thread; the async queue is spill-only),
     *  so the read-side restore never waits on the background writer. Returns
     *  false on miss/evict/corrupt -> caller recomputes. */
    [[nodiscard]] bool restore_page(const DiskKVIdentity& id, DiskKVKind kind,
                                    std::span<std::byte> dst) const;

    /** Permanently drop a page that is indexed but unreadable (stale row,
     *  failed CRC). Self-heal for the restore path: the probe's chain walk
     *  rejects the frontier from then on, so one bad page can never wedge
     *  more than a single request. */
    bool drop_page(const DiskKVIdentity& id, DiskKVKind kind);

    /** Self-heal passthrough: erase an indexed-but-unreadable row regardless
     *  of identity protection (DiskKVStore::heal_drop). The engine calls this
     *  on a seed's data-level read failure AFTER releasing its probe pin —
     *  with the pin still held the store-side readers_ guard refuses
     *  silently and the torn row loops the session into an every-round full
     *  recompute (observed 2026-11-22 12:16: kv-read-badcrc at
     *  fail_frontier=4992/8640 with no self-heal line). */
    bool heal_drop(const DiskKVIdentity& id, DiskKVKind kind) {
        if (!enabled_ || kind_index(kind) >= std::size(families_)) { return false; }
        Family& f = family(kind);
        return f.store != nullptr && f.store->heal_drop(id);
    }

    /** Submit-time read pin (probe-time protection): counter-based, nests with
     *  read_page_result's own pin. Unpin with unpin_read when the read settles
     *  or the owning transaction tears down. False = not indexed. */
    bool pin_read(const DiskKVIdentity& id, DiskKVKind kind) {
        if (!enabled_ || kind_index(kind) >= std::size(families_)) { return false; }
        const Family& f = family(kind);
        return f.store != nullptr && f.store->pin_read(id);
    }
    void unpin_read(const DiskKVIdentity& id, DiskKVKind kind) {
        if (!enabled_ || kind_index(kind) >= std::size(families_)) { return; }
        const Family& f = family(kind);
        if (f.store != nullptr) { f.store->unpin_read(id); }
    }
    // Duplicate detection includes outstanding writes to this family. Restore
    // planning uses indexed() because a write promise has no pinnable slot.
    [[nodiscard]] bool contains(const DiskKVIdentity& id, DiskKVKind kind) const;
    [[nodiscard]] bool indexed(const DiskKVIdentity& id, DiskKVKind kind) const;
    [[nodiscard]] bool state_image_indexed(const DiskKVIdentity& id) const;

    /** Read-only benefit probe: longest contiguous prefix (from page 0) of
     *  `page_ids` that is restorable now. Admission-time Root-path requests
     *  use this to measure how much recompute the tier COULD save. */
    [[nodiscard]] std::size_t probe_prefix(const std::vector<DiskKVIdentity>& page_ids,
                                           DiskKVKind kind) const;

    /** Append one probe record as a JSONL line next to the disk files. */
    void record_probe(std::uint32_t prompt_tokens, std::uint32_t restorable_tokens) const;

    /** Refresh LRU position after a successful restore. */
    void touch(const DiskKVIdentity& id, DiskKVKind kind);

    /** Refresh ONLY the in-memory LRU position (no header write, no index
     *  dirtying): the engine's liveness sweep re-ranks eviction by session
     *  liveness through this, thousands of pages per pass. Returns true when
     *  the identity actually was resident (a row was refreshed) — the sweep's
     *  worked-pass heartbeat keys on this. */
    [[nodiscard]] bool touch_lru(const DiskKVIdentity& id, DiskKVKind kind);

    /** Synchronous in-memory batch probe + LRU refresh (no disk I/O, no write
     *  queue round-trip). Appends indices of identities that are neither
     *  indexed nor in-flight promised to `missing` and returns present count. */
    std::size_t probe_batch_sync(std::span<const DiskKVIdentity> ids, DiskKVKind kind,
                                 std::vector<std::size_t>& missing);

    /** Capacity accounting for one family (diagnostics; see
     *  DiskKVStore::DebugCounts). Zeroed when the family is disabled. */
    [[nodiscard]] DiskKVStore::DebugCounts debug_counts(DiskKVKind kind) const {
        if (!enabled_ || kind_index(kind) >= std::size(families_)) { return {}; }
        const Family& f = family(kind);
        return f.store != nullptr ? f.store->debug_counts() : DiskKVStore::DebugCounts{};
    }

    /** Frontiers of every live StateImage page (the state image at frontier E
     *  is keyed digest(E) — the same key as the partial tail KV page at E, so
     *  a restorable boundary is exactly a live state frontier whose digest the
     *  incoming request's own chain also produces). Empty when the state family
     *  is disabled. */
    [[nodiscard]] std::vector<std::uint32_t> live_state_frontiers() const;

    /** Live queue/worker depths for stall forensics (qmu_-consistent). */
    struct LiveState {
        std::size_t seed_q;
        std::size_t prio_q;
        std::size_t q;
        std::size_t in_flight;
        std::size_t in_flight_reads;
        bool breaker_tripped;
    };
    [[nodiscard]] LiveState live_state();

    [[nodiscard]] DiskKVBridgeStats stats() const;
    [[nodiscard]] std::size_t used_bytes(DiskKVKind kind) const;
    [[nodiscard]] std::uint32_t slot_count(DiskKVKind kind) const;
    [[nodiscard]] const std::string& path(DiskKVKind kind) const;

private:
    struct Family {
        std::unique_ptr<DiskKVStore> store;
        std::size_t stride = 0;
        std::string path;
    };

    void worker_loop(bool read_worker);
    /** Apply one queued job to the store (worker thread / destructor drain). */
    void spill_queued(SpillJob& job);
    /** Deadline-bounded large read (state images): runs the store read into
     *  attempt-owned memory on a transient thread; on timeout the attempt is
     *  abandoned (IOFailure) so the caller never blocks on a wedged volume. */
    DiskReadResult bounded_large_read(SpillJob& job);
    /** Bounded synchronous write used as spill_page_async's saturation
     *  fallback: the payload is copied first, so an abandoned attempt never
     *  touches engine memory. False on timeout. */
    bool bounded_sync_write(const DiskKVIdentity& id, DiskKVKind kind,
                            std::span<const std::byte> bytes);
    /** Ring slot for spill_page_async: one large payload buffer per in-flight
     *  fire-and-forget write. Copy happens on the calling thread, so the
     *  source scratch can be released (or recycled by the next request) the
     *  moment this call returns. */
    struct AsyncWriteSlot {
        std::unique_ptr<std::byte[]> bytes;
        std::size_t capacity = 0;
        bool busy = false;
    };
    static constexpr std::size_t kAsyncWriteSlots = 12;
    std::mutex async_mu_;
    std::array<AsyncWriteSlot, kAsyncWriteSlots> async_slots_{};
    /** Claim a ring slot, copying `bytes` into it (source is releasable the
     *  moment this returns). Waits at most `max_wait` for a free slot; nullptr
     *  when none frees up in time. Shared by spill_page_async (max_wait = 0)
     *  and spill_page_async_bounded. */
    AsyncWriteSlot* try_claim_async_slot(std::size_t bytes,
                                         std::chrono::milliseconds max_wait);
    /** Launch the detached writer for a claimed slot: the store write, the
     *  pair eviction, the index flush, the promise release and the slot
     *  release all live here. */
    void launch_async_write(AsyncWriteSlot* slot, const DiskKVIdentity& id, DiskKVKind kind,
                            DiskKVStore* store, std::size_t bytes);
    // Live fire-and-forget writers; the destructor gives them a bounded
    // window (write deadline) before the stores are torn down.
    std::atomic<std::size_t> async_live_{0};
    // Count asynchronous writes per family: main, MTP and state may use
    // the same identity at a token frontier while storing different bytes.
    using PromiseKey = std::tuple<DiskKVKind, std::uint64_t, std::uint64_t,
                                  std::uint32_t, std::uint32_t>;
    static PromiseKey promise_key(const DiskKVIdentity& id, DiskKVKind kind) noexcept {
        return {kind, id.lo, id.hi, id.tag, id.frontier};
    }
    mutable std::mutex promised_mu_;
    std::map<PromiseKey, int> promised_;
    void promise_add(const DiskKVIdentity& id, DiskKVKind kind) {
        std::lock_guard lock(promised_mu_);
        ++promised_[promise_key(id, kind)];
    }
    void promise_done(const DiskKVIdentity& id, DiskKVKind kind) noexcept {
        std::lock_guard lock(promised_mu_);
        const auto it = promised_.find(promise_key(id, kind));
        if (it != promised_.end() && --it->second == 0) { promised_.erase(it); }
    }
    [[nodiscard]] bool promised(const DiskKVIdentity& id, DiskKVKind kind) const {
        std::lock_guard lock(promised_mu_);
        return promised_.contains(promise_key(id, kind));
    }
    // Pair-evict: a KV page exists as (MainKV, BackendKV) under the SAME
    // identity; evicting one side orphans the other (dead bytes + an
    // independent hole process on chains that must both stay contiguous for
    // a restore at depth E). Main evictions evict the backend twin and
    // vice versa; state images have no twin. One index flush per batch.
    void evict_pairs(DiskKVKind written, const std::vector<DiskKVStore::EvictedPage>& evicted);

    Family& family(DiskKVKind kind);
    const Family& family(DiskKVKind kind) const;
    [[nodiscard]] static std::uint32_t kind_index(DiskKVKind kind) {
        return static_cast<std::uint32_t>(kind);
    }

    Options opts_;
    bool    enabled_ = false;
    Family families_[3];
    mutable std::mutex mu_;   // guards stats (stores are self-locked)
    mutable DiskKVBridgeStats stats_;
    // Index-durability batching: the DATA slots are self-describing (magic +
    // identity + CRC) and the store rebuilds a missing index by scanning them,
    // so an atomic index rewrite per page is pure overhead (a crash loses at
    // most the last batch — the scan recovers the durable slots).
    // Guarded by qmu_: all three workers increment/claim batches. Reset BEFORE
    // flushing outside qmu_; in_flight_ covers that I/O through completion.
    std::uint32_t flush_pending_ = 0;
    // Bounded async spill queue + writer thread.
    std::mutex qmu_;
    std::condition_variable qcv_;
    std::deque<SpillJob> queue_;
    // Maintenance lane drained before the general queue; same capacity budget.
    std::deque<SpillJob> priority_queue_;
    // Request-path lane (seed restore reads) drained before maintenance: a
    // checkpoint/eviction flood used to park in front of the priority lane and
    // stretch every admission's seed to 2.5-5s under load - the single
    // materialization transaction gates admission, so that latency multiplies
    // across every queued request. Same capacity budget.
    std::deque<SpillJob> seed_queue_;
    // Sum of all three lanes; only meaningful under qmu_.
    [[nodiscard]] std::size_t queued_jobs() const noexcept {
        return queue_.size() + priority_queue_.size() + seed_queue_.size();
    }
    // Read-side outstanding (queued + executing read jobs); only meaningful
    // under qmu_. Read admission is judged against kReadBudget ALONE, never
    // against the total: a QLC GC stall parking every write worker must not
    // push the shared total to the cap and refuse the seed's page reads -
    // that refusal stalls the single materialization transaction, and the
    // stall gates admission for every queued request.
    std::size_t queued_reads_ = 0;
    [[nodiscard]] std::size_t read_outstanding() const noexcept {
        return queued_reads_ + in_flight_reads_;
    }
    // Seed-restore read budget: two 128-page seed chunks plus headroom for
    // state-image reads and probe read-backs. Writes cannot eat into it.
    static constexpr std::size_t kReadBudget = 320;
    std::vector<std::thread> workers_;
    bool quit_ = false;
    std::size_t in_flight_ = 0;  // jobs pulled from the queue, not yet applied
    static constexpr std::size_t kQueueCap = 512;  // ~780 MiB in flight at 1.5 MiB/page
    // Priority tier bound (seam chain writes): independent of kQueueCap so a
    // warming-write backlog parked behind the read-phase gate can never
    // refuse a chain page — refused = unpromised AND unwritten = the next
    // turn's probe stops at that hole and restores shallow. Chain volume is
    // per-turn tens of pages; 256 slots is a generous worst case.
    static constexpr std::size_t kPriorityQueueCap = 256;
    // Parallel writers: the store's unlocked data section lets N writers copy
    // pages concurrently; the SSD needs several in-flight streams to reach its
    // bandwidth (single-writer was ~180 MB/s of a ~2 GB/s device through the
    // bind-mount layer). Bookkeeping stays serialized by the store lock.
    // Sixteen workers. The configured read count reserves that many workers
    // for seed reads and leaves at least one worker for maintenance.
    static constexpr std::size_t kWorkerCount = 16;
    // Read/write worker partition: request-path reads (seed page + state
    // reads) execute on dedicated read workers and can never be stuck
    // behind an in-flight checkpoint/spill write that a QLC GC stall is
    // stretching to tens of seconds. Queue priority alone cannot give
    // that isolation - a queued read still waits for every busy write
    // worker to finish its current job. Tunable via NINFER_L3_READ_WORKERS.
    static std::size_t read_worker_count() noexcept {
        static const std::size_t value = [] {
            const char* s = std::getenv("NINFER_L3_READ_WORKERS");
            std::size_t v = s != nullptr ? std::strtoul(s, nullptr, 10) : 8;
            return v == 0 ? 1 : (v < kWorkerCount ? v : kWorkerCount - 1);
        }();
        return value;
    }
    std::size_t in_flight_reads_ = 0;  // read jobs popped, not yet applied
    // Volume-health watch (see spill_queued): consecutive reads slower than
    // kSlowReadMs trip the breaker and fail the restore into a recompute,
    // instead of holding a lane for minutes until the process sentinel.
    static constexpr std::int64_t kSlowReadMs = 20000;   // healthy is 1-10ms
    std::atomic<int> slow_read_streak_{0};
    // Bounded large IO. The mounted volume has wedged single large preads and
    // pwrites indefinitely (twice in production, freezing the engine's single
    // context transaction past recovery). Large reads (state images) run on a
    // transient thread with a deadline; an abandoned attempt settles as
    // IOFailure so the transaction degrades to recompute instead of wedging.
    // Small pages stay on the direct path (thread spawn per 1.5MB page would
    // dominate); the per-syscall chunk cap in the store keeps each wait short.
    static constexpr std::size_t kLargeIOBytes = 8U << 20;
    static constexpr std::uint32_t kMaxAbandonedIO = 16;
    std::atomic<std::uint32_t> abandoned_ios_{0};
    // Volume circuit breaker: steady-clock ticks (time_since_epoch count) of the
    // trip deadline, 0 = closed. Single atomic, lock-free check on every submission.
    std::atomic<std::int64_t> breaker_until_ticks_{0};
};

} // namespace ninfer
