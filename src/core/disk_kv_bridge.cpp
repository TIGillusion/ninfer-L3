#include "core/disk_kv_bridge.h"

#include "core/disk_kv_log.h"

#ifdef _WIN32
#include "core/posix_shim.h"
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace ninfer {

namespace {

std::string family_path(const std::string& base, DiskKVKind kind) {
    const char* name = kind == DiskKVKind::MainKV ? "main"
                     : kind == DiskKVKind::BackendKV ? "backend" : "state";
    return base + "/diskkv_" + name;
}

// Split the total budget across enabled families: 65% main / 10% backend /
// 25% state. Backend (MTP draft) pages are 16x smaller per token than main
// (one layer, 4 heads), so 10% holds several times the draft working set;
// state images are the restore bottleneck — the probe requires the state
// image at the frontier, so an evicted state image orphans a complete KV
// chain (measured: 43 slots vs 24+ sessions × endpoint+rewrite+anchors).
std::size_t family_budget(std::size_t total, std::size_t stride, std::uint32_t share,
                         std::uint32_t denominator) {
    if (stride == 0) { return 0; }
    const std::size_t bytes = total * share / denominator;
    return (bytes / stride) * stride;
}

// Deadlines for the bounded large-IO paths (0 keeps the bound at the default).
std::uint64_t env_ms(const char* name, std::uint64_t fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') { return fallback; }
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (end == value) { return fallback; }
    return static_cast<std::uint64_t>(parsed);
}
std::chrono::milliseconds read_deadline() {
    return std::chrono::milliseconds(env_ms("NINFER_L3_READ_TIMEOUT_MS", 60000));
}
std::chrono::milliseconds write_deadline() {
    return std::chrono::milliseconds(env_ms("NINFER_L3_WRITE_TIMEOUT_MS", 30000));
}
} // namespace

DiskKVBridge::DiskKVBridge(Options opts) : opts_(std::move(opts)) {
    if (opts_.base_path.empty() || opts_.capacity_bytes == 0) {
        enabled_ = false;  // explicit off
        return;
    }
    if (opts_.main_page_stride == 0) {
        throw std::invalid_argument("disk kv bridge needs main_page_stride");
    }
    auto make_family = [&](DiskKVKind kind, std::size_t family_stride, std::size_t budget) {
        Family& f       = families_[kind_index(kind)];
        f.stride        = family_stride;
        f.path          = family_path(opts_.base_path, kind);
        if (family_stride == 0 || budget == 0) { return; }  // family disabled
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(f.path).parent_path(), ec);
        DiskKVStore::Options sopts;
        sopts.path           = f.path;
        sopts.slot_size      = family_stride;
        sopts.capacity_bytes = budget;
        sopts.max_slots      = 0;  // derived from capacity_bytes
        sopts.verify_crc     = opts_.verify_crc;
        sopts.defer_index_updates = true;
        f.store = std::make_unique<DiskKVStore>(sopts);
    };
    const std::size_t total = opts_.capacity_bytes;
    const std::uint32_t main_share    = opts_.backend_page_stride ? 65U : 75U;
    const std::uint32_t backend_share = opts_.backend_page_stride ? 10U : 0U;
    // State images churn hard on multi-session bots (every round of every chat
    // checkpoints one ~146MiB image); the derived 25% (110 slots on a 64G budget)
    // evicted active chains' states within the hour (observed 10-13: probe rejects
    // at the state gate, chain falls back to the shared head). +12 shares grows
    // the state family to ~37% (~165 slots) without touching main/backend, whose
    // budgets — and therefore on-disk geometries — stay byte-identical.
    const std::uint32_t main_denom    = 100U;
    const std::size_t main_budget = opts_.main_budget_override != 0
        ? opts_.main_budget_override
        : family_budget(total, opts_.main_page_stride, main_share, main_denom);
    make_family(DiskKVKind::MainKV, opts_.main_page_stride, main_budget);
    make_family(DiskKVKind::BackendKV, opts_.backend_page_stride,
                family_budget(total, opts_.backend_page_stride, backend_share, 100U));
    // State images are large single blobs (~146 MiB each for the 48-layer GDN
    // state). Give them a slice big enough to hold several, so a restarted
    // multi-turn session can restore its recurrent state at a shared frontier.
    make_family(DiskKVKind::StateImage, opts_.state_page_stride,
                family_budget(total, opts_.state_page_stride,
                              100U - main_share - backend_share + 12U, 100U));
    enabled_ = families_[0].store != nullptr;
    if (!enabled_) {
        throw std::invalid_argument("disk kv bridge budget too small for one main page");
    }
    workers_.reserve(kWorkerCount);
    const std::size_t read_workers = read_worker_count();
    for (std::size_t i = 0; i < kWorkerCount; ++i) {
        const bool read_worker = i < read_workers;
        workers_.emplace_back([this, read_worker] { worker_loop(read_worker); });
    }
}

DiskKVBridge::~DiskKVBridge() {
    {
        std::lock_guard<std::mutex> lock(qmu_);
        quit_ = true;
    }
    qcv_.notify_all();
    for (std::thread& w : workers_) {
        if (w.joinable()) { w.join(); }
    }
    // Give in-flight fire-and-forget writes a bounded window to land before
    // the stores go away. A write still running past the deadline matches the
    // established abandoned-IO residual (its thread touches nothing but the
    // ring slot and the doomed store; best effort by contract).
    {
        const auto deadline = std::chrono::steady_clock::now() + write_deadline();
        while (async_live_.load(std::memory_order_acquire) != 0) {
            if (std::chrono::steady_clock::now() >= deadline) { break; }
            std::unique_lock<std::mutex> lock(qmu_);
            qcv_.wait_for(lock, std::chrono::milliseconds(5));
        }
    }
    // Drain whatever the worker already pulled off the queue so no page is
    // lost between join and destruction (best effort; store is still alive).
    while (true) {
        SpillJob job;
        {
            std::lock_guard<std::mutex> lock(qmu_);
            if (queued_jobs() == 0) { break; }
            if (!seed_queue_.empty()) {
                job = std::move(seed_queue_.front());
                seed_queue_.pop_front();
            } else if (!priority_queue_.empty()) {
                job = std::move(priority_queue_.front());
                priority_queue_.pop_front();
            } else {
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            if (job.read) { queued_reads_ -= (queued_reads_ > 0 ? 1U : 0U); }
        }
        spill_queued(job);
    }
    // Durability barrier before the stores go away (batched index updates).
    for (Family& fam : families_) {
        if (fam.store != nullptr) { fam.store->flush_index(); }
    }
}

void DiskKVBridge::trip_volume_breaker(std::chrono::milliseconds window) noexcept {
    // Volume circuit breaker: tripped by the engine when a queue-side deadline
    // expires (submissions piling up behind workers wedged in deadline-less IO on
    // a hung volume). While tripped, new submissions are rejected instantly so
    // seeds fail fast to recompute; the window closes lazily on the next check
    // and submissions resume — a still-wedged volume simply re-trips.
    const auto ticks =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            (std::chrono::steady_clock::now() + window).time_since_epoch()).count();
    breaker_until_ticks_.store(ticks, std::memory_order_release);
    disk_kv_logf('W', "l3-bridge",
                 "volume breaker TRIPPED | window=%lldms | submissions rejected until close",
                 static_cast<long long>(window.count()));
}

bool DiskKVBridge::volume_breaker_tripped() const noexcept {
    const auto until = breaker_until_ticks_.load(std::memory_order_acquire);
    if (until == 0) { return false; }
    const auto now =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    return now < until;
}

void DiskKVBridge::wait_idle() {
    {
        std::unique_lock<std::mutex> lock(qmu_);
        // Scoped to READ jobs: wait_idle exists so the next seed's
        // fill_batch cannot race a stale pread into the shared seed
        // scratch. WRITE jobs never touch that scratch - waiting for
        // them let a checkpoint backlog stall the failure/teardown path
        // behind minutes of background writes (the isolation this pool
        // split exists for).
        auto wait_started = std::chrono::steady_clock::now();
        auto last_warn = wait_started;
        qcv_.wait(lock, [&] {
            // queued_reads_ covers every queued read job (any lane), so no
            // scan of the write lanes is needed.
            const bool settled = queued_reads_ == 0 && in_flight_reads_ == 0;
            if (!settled && std::chrono::steady_clock::now() - last_warn >
                                std::chrono::seconds(5)) {
                last_warn = std::chrono::steady_clock::now();
                disk_kv_logf('W', "l3-bridge",
                             "wait_idle stuck | queued_reads=%zu in_flight_reads=%zu "
                             "in_flight=%zu queued=%zu/%zu seed_q=%zu",
                             queued_reads_, in_flight_reads_, in_flight_,
                             queue_.size(), priority_queue_.size(), seed_queue_.size());
            }
            return settled;
        });
    }
    // Worker keeps in_flight nonzero through its idle flush.
}

void DiskKVBridge::wait_for_read(const ReadTicket& ticket, std::chrono::milliseconds timeout) {
    std::unique_lock lock(qmu_);
    qcv_.wait_for(lock, timeout, [&] { return poll(ticket) != DiskReadResult::Pending; });
}

namespace {
// NINFER_BRIDGE_TRACE=1 logs submit/dequeue/write milestones for stall forensics.
inline bool bridge_trace() {
    static const bool on = std::getenv("NINFER_BRIDGE_TRACE") != nullptr;
    return on;
}
} // namespace

void DiskKVBridge::worker_loop(bool read_worker) {
    while (true) {
        SpillJob job;
        bool have = false;
        try {
        {
            std::unique_lock<std::mutex> lock(qmu_);
            if (read_worker) {
                // Read workers serve ONLY request-path reads: strict isolation
                // from write jobs, whose store latency can be stretched to tens
                // of seconds by QLC GC stalls. Queue priority alone cannot give
                // that isolation - a queued read still waits for every busy
                // write worker to finish its current job.
                qcv_.wait(lock, [this] { return quit_ || !seed_queue_.empty(); });
                if (seed_queue_.empty()) { return; }   // quit_ and drained
                job = std::move(seed_queue_.front());
                seed_queue_.pop_front();
                queued_reads_ -= (queued_reads_ > 0 ? 1U : 0U);
                in_flight_reads_ += 1;
            } else {
                // Maintenance workers never contend with the restore queue
                // while waiting for writes or probes.
                qcv_.wait(lock, [this] {
                    return quit_ || !queue_.empty() || !priority_queue_.empty();
                });
                if (quit_ && queue_.empty() && priority_queue_.empty()) { return; }
                if (queue_.empty() && priority_queue_.empty()) { continue; }
                job = std::move(priority_queue_.empty() ? queue_.front()
                                                        : priority_queue_.front());
                if (priority_queue_.empty()) { queue_.pop_front(); }
                else { priority_queue_.pop_front(); }
                if (job.read) {
                    queued_reads_ -= (queued_reads_ > 0 ? 1U : 0U);
                    in_flight_reads_ += 1;
                }
                else { in_flight_ += 1; }
            }
            have = true;
            if (bridge_trace()) {
                disk_kv_logf('D', "l3-bridge",
                             "dequeue | id=%llu/%llu kind=%u queued=%zu in_flight=%zu",
                             static_cast<unsigned long long>(job.id.lo), static_cast<unsigned long long>(job.id.hi),
                             static_cast<unsigned>(job.kind), queue_.size(), in_flight_);
            }
        }
        if (!have) {
            std::lock_guard<std::mutex> lock(qmu_);
            if (quit_) { return; }
            continue;
        }
        spill_queued(job);
        bool flush = false;
        if (!read_worker) {
            std::unique_lock<std::mutex> lock(qmu_);
            // Consecutive resumable tickets have scheduler gaps. Coalesce them;
            // waiting releases qmu and never delays try_submit on the engine.
            const auto maintenance_empty = [this] {
                return queue_.empty() && priority_queue_.empty();
            };
            if (maintenance_empty() && flush_pending_ != 0 && !quit_) {
                qcv_.wait_for(lock, std::chrono::milliseconds(10),
                              [&] { return quit_ || !maintenance_empty(); });
            }
            flush = maintenance_empty() && flush_pending_ != 0;
            // Claim this batch under the same lock as every increment. Writes
            // completing after the claim belong to the next batch; never clear
            // their count after the (unlocked) I/O.
            if (flush) { flush_pending_ = 0; }
        }
        if (flush) {
            // The burst drained: land the batched index updates while idle.
            for (Family& fam : families_) {
                if (fam.store != nullptr) { fam.store->flush_index(); }
            }
        }
        {
            std::lock_guard<std::mutex> lock(qmu_);
            if (job.read) { in_flight_reads_ -= (in_flight_reads_ > 0 ? 1U : 0U); }
            else { in_flight_ -= (in_flight_ > 0 ? 1U : 0U); }
        }
        qcv_.notify_all();  // wait_idle includes flush; enqueue never holds a disk lock
        } catch (const std::exception& e) {
            // A worker-side I/O/allocation failure must never terminate the
            // engine — and must never orphan an accepted ticket. Settle every
            // completion this job owns as Failed; otherwise a failed spill
            // drains forever and the engine boundary livelocks (observed: the
            // STALL heartbeat with tickets=32 unacknowledged for 6+ minutes).
            if (have) {
                if (job.completion) { job.completion->status.store(SpillStatus::Failed, std::memory_order_release); }
                if (job.read) { job.read->result.store(DiskReadResult::IOFailure, std::memory_order_release); }
                if (job.probe_batch) { job.probe_batch->ready.store(true, std::memory_order_release); }
                if (!job.read && !job.probe_batch && !job.probe) { promise_done(job.id, job.kind); }
            }
            std::lock_guard<std::mutex> lock(qmu_);
            if (read_worker) { in_flight_reads_ -= (in_flight_reads_ > 0 ? 1 : 0); }
            else { in_flight_ -= (in_flight_ > 0 ? 1 : 0); }
            qcv_.notify_all();
        } catch (...) {
            if (have) {
                if (job.completion) { job.completion->status.store(SpillStatus::Failed, std::memory_order_release); }
                if (job.read) { job.read->result.store(DiskReadResult::IOFailure, std::memory_order_release); }
                if (job.probe_batch) { job.probe_batch->ready.store(true, std::memory_order_release); }
                if (!job.read && !job.probe_batch && !job.probe) { promise_done(job.id, job.kind); }
            }
            std::lock_guard<std::mutex> lock(qmu_);
            if (job.read) { in_flight_reads_ -= (in_flight_reads_ > 0 ? 1U : 0U); }
            else { in_flight_ -= (in_flight_ > 0 ? 1U : 0U); }
            qcv_.notify_all();
        }
    }
}

bool DiskKVBridge::spill_page(const DiskKVIdentity& id, DiskKVKind kind,
                              std::span<const std::byte> bytes) {
    if (!enabled_ || kind_index(kind) >= std::size(families_)) { return false; }
    const Family& f = family(kind);
    if (f.store == nullptr || bytes.size() != f.stride) { return false; }
    {
        std::lock_guard<std::mutex> lock(mu_);
        // touch() returns presence AND refreshes LRU residency: a dedupe hit
        // proves the page is still wanted (its owner chain is being re-spilled),
        // so the verified page must stop aging toward eviction. (contains()
        // deliberately never refreshed — the reason live sessions' deep
        // prefixes used to go cold on disk while their sessions stayed hot.)
        if (f.store->touch(id)) {
            stats_.spill_dups += 1;
            return true;  // already restorable; shared-prefix dedupe
        }
    }
    std::lock_guard<std::mutex> lock(qmu_);
    // kQueueCap bounds TOTAL in-flight work: queued general, queued maintenance,
    // and jobs already dequeued into a worker.
    if (queued_jobs() + in_flight_ + in_flight_reads_ >= kQueueCap) {
        std::lock_guard<std::mutex> stats_lock(mu_);
        stats_.queue_drops += 1;
        return false;  // backpressure: page won't be restorable (recompute later)
    }
    promise_add(id, kind);
    queue_.emplace_back(SpillJob{id, kind, {bytes.begin(), bytes.end()}, {}, {}, false, {}, {}});
    qcv_.notify_all();
    return true;
}

bool DiskKVBridge::spill_page_wait(const DiskKVIdentity& id, DiskKVKind kind,
                                   std::span<const std::byte> bytes,
                                   std::chrono::milliseconds timeout) {
    if (!enabled_ || kind_index(kind) >= std::size(families_)) { return false; }
    const Family& f = family(kind);
    if (f.store == nullptr || bytes.size() != f.stride) { return false; }
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (f.store->touch(id)) {  // presence + LRU refresh (see spill_page)
            stats_.spill_dups += 1;
            return true;  // already restorable; shared-prefix dedupe
        }
    }
    std::unique_lock<std::mutex> lock(qmu_);
    // Bounded backpressure: the owner-death sweep must land a CONTIGUOUS
    // chain, so wait for a free slot instead of dropping the page. The
    // worker notifies qcv_ after every pop; on shutdown we bail out.
    if (!qcv_.wait_for(lock, timeout, [this] {
            return quit_ || queued_jobs() + in_flight_ < kQueueCap;
        })) {
        std::lock_guard<std::mutex> stats_lock(mu_);
        stats_.queue_drops += 1;
        return false;
    }
    if (quit_) { return false; }
    promise_add(id, kind);
    queue_.emplace_back(SpillJob{id, kind, {bytes.begin(), bytes.end()}, {}, {}, false, {}, {}});
    qcv_.notify_all();
    return true;
}

ReadTicket DiskKVBridge::try_read(const DiskKVIdentity& id, DiskKVKind kind,
                                  std::span<std::byte> dst) {
    if (volume_breaker_tripped()) { return {}; }   // volume wedged: reject submission
    std::unique_lock<std::mutex> lock(qmu_, std::try_to_lock);
    if (!lock) {
        // Same contract as try_read_priority: lock contention is not refusal.
        lock.lock();
    }
    // Read admission is judged against the READ budget alone: a write backlog
    // parked on QLC-stalled workers must never refuse a seed page read.
    if (quit_ || read_outstanding() >= kReadBudget) {
        return {};
    }
    auto ticket = std::make_shared<ReadCompletion>();
    ticket->progress_at_submit = last_read_done_ms().load(std::memory_order_acquire);
    if (!enabled_ || kind_index(kind) >= std::size(families_) || !family(kind).store) {
        ticket->result.store(DiskReadResult::Disabled, std::memory_order_release);
        return ticket;
    }
    if (dst.size() != family(kind).stride) {
        ticket->result.store(DiskReadResult::BadSize, std::memory_order_release);
        return ticket;
    }
    // Submit-time pin: once queued, the page can never be stolen by a bulk
    // eviction racing this read. A Missing here is honest (not indexed).
    if (!family(kind).store->pin_read(id)) {
        ticket->result.store(DiskReadResult::Missing, std::memory_order_release);
        return ticket;
    }
    SpillJob job{};
    job.id = id; job.kind = kind; job.read = ticket; job.read_dst = dst;
    job.pre_pinned = true;
    queue_.push_back(std::move(job));
    queued_reads_ += 1;
    lock.unlock();
    qcv_.notify_all();
    return ticket;
}

void DiskKVBridge::spill_queued(SpillJob& job) {
    if (job.read) {
        DiskReadResult result = DiskReadResult::IOFailure;
        try {
            const auto page_started = std::chrono::steady_clock::now();
            if (job.read_dst.size() >= kLargeIOBytes) {
                result = bounded_large_read(job);
            } else {
                result = family(job.kind).store->read_page_result(job.id, job.read_dst);
            }
            const auto page_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - page_started).count();
            // Volume-health watch: a healthy page read is 1-10ms (2.1 GB/s at
            // QD8); a QLC GC mega-stall parks reads for minutes. Two slow
            // pages in a row trip the breaker - the seed's next submissions
            // are refused, the restore fails, and the request degrades to a
            // GPU recompute instead of holding a lane for 5 minutes until
            // the process-level sentinel kills everything (observed: 88s per
            // 1.5 MiB page, 5 minutes of queued reads crawling).
            if (result == DiskReadResult::Success && page_ms > kSlowReadMs) {
                const int slow = slow_read_streak_.fetch_add(1) + 1;
                if (slow >= 2) {
                    slow_read_streak_.store(0);
                    disk_kv_logf('W', "l3-bridge",
                                 "slow read x%d | last=%lldms | trip breaker",
                                 slow, static_cast<long long>(page_ms));
                    trip_volume_breaker(std::chrono::seconds(60));
                }
            } else if (page_ms <= kSlowReadMs) {
                slow_read_streak_.store(0);
            }
            std::lock_guard<std::mutex> lock(mu_);
            if (result == DiskReadResult::Success) {
                ++stats_.restores; stats_.restore_bytes += job.read_dst.size();
            } else { ++stats_.restore_misses; }
        } catch (...) {}
        note_read_done();   // any completion (success or failure) is progress
        // Release the submit-time pin (counter-based; read_page_result's own
        // internal pin/unpin is independent and self-balanced).
        if (job.pre_pinned) {
            family(job.kind).store->unpin_read(job.id);
            job.pre_pinned = false;
        }
        // Self-heal: a queued read holds the submit-time pin while the store
        // read runs, so read_page_result's readers_==0 drop cannot fire for
        // it; drop here instead, with the last pin released. Data-level
        // failures only: Missing is an honest hole, IOFailure is
        // volume-transient (pages must survive a reset storm for later
        // rounds), and a dropped row is simply rewritten by the next spill.
        if (result == DiskReadResult::BadCRC || result == DiskReadResult::BadIdentity ||
            result == DiskReadResult::BadHeader) {
            family(job.kind).store->heal_drop(job.id);
        }
        // Final access to borrowed bytes precedes release acknowledgement.
        job.read_dst = {};
        job.read->result.store(result, std::memory_order_release);
        return;
    }
    if (job.probe_batch) {
        // No queue/stats lock spans store access. Failures are per-page;
        // continue probing the remaining identities and always publish ready.
        auto& batch = *job.probe_batch;
        std::uint64_t present = 0;
        for (std::size_t i = 0; i < job.probe_ids.size(); ++i) {
            try {
                // Verification refreshes residency (see spill_page): Present
                // proves the page is still referenced by a live owner chain,
                // so per-turn checkpoint probes keep active chains hot.
                const bool hit = family(job.kind).store->touch(job.probe_ids[i]);
                batch.results[i] = hit ? SpillStatus::Present : SpillStatus::Missing;
                present += hit;
            } catch (...) {
                batch.results[i] = SpillStatus::Failed;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            stats_.spill_dups += present;
        }
        batch.ready.store(true, std::memory_order_release);
        return;
    }
    Family& f = family(job.kind);
    const auto finish = [&](SpillStatus status) {
        // The write left the promised set (landed, dropped or failed) before
        // the ack: a waiter's read must never block on a settled job.
        if (!job.probe) { promise_done(job.id, job.kind); }
        // Release owned capacity BEFORE ack permits the producer's next buffer.
        // Borrowed owner-spill jobs have an empty vector and are unchanged.
        std::vector<std::byte>().swap(job.bytes);
        if (job.completion) { job.completion->status.store(status, std::memory_order_release); }
    };
    try {
    if (job.probe) {
        // Verification refreshes residency (see spill_page): Present proves
        // the page is still referenced by a live owner chain.
        const bool present = f.store && f.store->touch(job.id);
        if (present) { std::lock_guard<std::mutex> lock(mu_); ++stats_.spill_dups; }
        finish(present ? SpillStatus::Present : SpillStatus::Missing);
        return;
    }
    const auto bytes = job.borrowed.empty() ? std::span<const std::byte>(job.bytes) : job.borrowed;
    if (f.store == nullptr || bytes.size() != f.stride) {
        if (f.store != nullptr) {
            disk_kv_logf('E', "l3-bridge",
                         "FAIL kind=%u | stride mismatch bytes=%zu family=%zu | id=%llu/%llu/%llu",
                         static_cast<unsigned>(job.kind), bytes.size(), f.stride,
                         static_cast<unsigned long long>(job.id.lo),
                         static_cast<unsigned long long>(job.id.hi),
                         static_cast<unsigned long long>(job.id.tag));
        }
        finish(SpillStatus::Failed);
        return;
    }
    std::vector<DiskKVStore::EvictedPage> evicted;
    if (!f.store->upsert_page(job.id, bytes, &evicted)) {
        // The disk tier is a pure cache: a failed write (store full with no
        // evictable victim, or I/O error) must degrade to "page not cached"
        // — a future restore recompute — never a request failure. Settle as
        // Dropped so the demotion completes and the host extents release.
        disk_kv_logf('W', "l3-bridge",
                     "DROP upsert=false | kind=%u size=%zu | id=%llu/%llu/%llu",
                     static_cast<unsigned>(job.kind), bytes.size(),
                     static_cast<unsigned long long>(job.id.lo),
                     static_cast<unsigned long long>(job.id.hi),
                     static_cast<unsigned long long>(job.id.tag));
        finish(SpillStatus::Dropped);
        return;
    }
    // A KV page lives as (MainKV, BackendKV) under one identity: evicting
    // the written side's victims must take the twins with them, or the
    // orphan accumulates as dead bytes while its absence digs an independent
    // hole into the twin chain (probe walks stop at the first hole).
    evict_pairs(job.kind, evicted);
    // Batched index durability (see flush_pending_ in the header): a per-page
    // atomic index rewrite dominated large owner-death sweeps.
    bool flush = false;
    {
        std::lock_guard<std::mutex> lock(qmu_);
        flush = ++flush_pending_ >= 64;
        if (flush) { flush_pending_ = 0; }
    }
    if (flush) {
        for (Family& fam : families_) {
            if (fam.store != nullptr) { fam.store->flush_index(); }
        }
    }
    std::lock_guard<std::mutex> lock(mu_);
    stats_.spills += 1;
    stats_.spill_bytes += bytes.size();
    stats_.evicted_slots += evicted.size();
    finish(SpillStatus::Written);
    } catch (const std::exception& e) {
        disk_kv_logf('E', "l3-bridge",
                     "FAIL exception | kind=%u id=%llu/%llu/%llu | what=%s",
                     static_cast<unsigned>(job.kind),
                     static_cast<unsigned long long>(job.id.lo),
                     static_cast<unsigned long long>(job.id.hi),
                     static_cast<unsigned long long>(job.id.tag), e.what());
        finish(SpillStatus::Failed);
    } catch (...) {
        disk_kv_logf('E', "l3-bridge", "FAIL unknown exception | kind=%u",
                     static_cast<unsigned>(job.kind));
        finish(SpillStatus::Failed);
    }
}

ProbeBatchTicket DiskKVBridge::try_probe_batch(std::span<const DiskKVIdentity> ids,
                                               DiskKVKind kind) {
    if (ids.empty() || ids.size() > kDiskKVProbeBatchMax) {
        throw std::invalid_argument("disk kv probe batch must contain 1..32 identities");
    }
    std::unique_lock<std::mutex> lock(qmu_, std::try_to_lock);
    if (!lock || quit_ ||
        queued_jobs() + in_flight_ + in_flight_reads_ >= kQueueCap) {
        return {};
    }
    auto ticket = std::make_shared<ProbeBatchCompletion>();
    ticket->size = ids.size();
    ticket->results.fill(SpillStatus::Failed);
    if (!enabled_ || kind_index(kind) >= std::size(families_) || !family(kind).store) {
        ticket->ready.store(true, std::memory_order_release);
        return ticket;
    }
    SpillJob job{};
    job.kind = kind;
    job.probe_ids.assign(ids.begin(), ids.end());
    job.probe_batch = ticket;
    queue_.push_back(std::move(job));
    lock.unlock();
    qcv_.notify_all();
    return ticket;
}

SpillTicket DiskKVBridge::try_probe(const DiskKVIdentity& id, DiskKVKind kind) {
    if (kind_index(kind) >= std::size(families_)) { return {}; }
    std::unique_lock<std::mutex> lock(qmu_, std::try_to_lock);
    if (!lock || quit_ ||
        queued_jobs() + in_flight_ + in_flight_reads_ >= kQueueCap) {
        return {};
    }
    auto ticket = std::make_shared<SpillCompletion>();
    SpillJob job{}; job.id = id; job.kind = kind; job.completion = ticket; job.probe = true;
    queue_.push_back(std::move(job));
    qcv_.notify_all();
    return ticket;
}

SpillTicket DiskKVBridge::try_submit(const DiskKVIdentity& id, DiskKVKind kind,
                                    std::span<const std::byte> bytes) {
    if (kind_index(kind) >= std::size(families_)) { return {}; }
    std::unique_lock<std::mutex> lock(qmu_, std::try_to_lock);
    if (!lock || quit_ ||
        queued_jobs() + in_flight_ + in_flight_reads_ >= kQueueCap) {
        return {};
    }
    auto ticket = std::make_shared<SpillCompletion>();
    SpillJob job{}; job.id = id; job.kind = kind; job.completion = ticket; job.borrowed = bytes;
    queue_.push_back(std::move(job));
    promise_add(id, kind);
    if (bridge_trace()) {
        disk_kv_logf('D', "l3-bridge", "submit | id=%llu/%llu kind=%u queued=%zu in_flight=%zu",
                     static_cast<unsigned long long>(id.lo), static_cast<unsigned long long>(id.hi),
                     static_cast<unsigned>(kind), queue_.size(), in_flight_);
    }
    qcv_.notify_all();
    return ticket;
}

SpillTicket DiskKVBridge::try_submit_owned(const DiskKVIdentity& id, DiskKVKind kind,
                                         std::vector<std::byte>& bytes) {
    if (kind_index(kind) >= std::size(families_)) { return {}; }
    std::unique_lock<std::mutex> lock(qmu_, std::try_to_lock);
    if (!lock || quit_ ||
        queued_jobs() + in_flight_ + in_flight_reads_ >= kQueueCap) {
        return {};
    }
    auto ticket = std::make_shared<SpillCompletion>();
    // Allocate queue storage BEFORE transferring ownership (exception-safe retry).
    queue_.emplace_back();
    auto& job = queue_.back();
    job.id = id; job.kind = kind; job.completion = ticket;
    job.bytes.swap(bytes);
    promise_add(id, kind);
    qcv_.notify_all();
    return ticket;
}

SpillTicket DiskKVBridge::try_submit_owned_priority(const DiskKVIdentity& id, DiskKVKind kind,
                                         std::vector<std::byte>& bytes) {
    std::unique_lock<std::mutex> lock(qmu_, std::try_to_lock);
    // Priority submissions (seam chain writes) bypass the shared kQueueCap:
    // a warming-write backlog parked behind the read-phase gate must never
    // refuse a chain page — refused = unpromised = a probe hole that caps the
    // next turn's restore depth. Bound: the priority tier itself (chain
    // volume is per-turn tens of pages; 256 slots ≈ 300 MiB worst case).
    if (!lock || quit_ || priority_queue_.size() >= kPriorityQueueCap) return {};
    auto ticket = std::make_shared<SpillCompletion>();
    // Allocate queue storage BEFORE transferring ownership (exception-safe retry).
    priority_queue_.emplace_back();
    auto& job = priority_queue_.back();
    job.id = id; job.kind = kind; job.completion = ticket; job.priority = true;
    job.bytes.swap(bytes);
    promise_add(id, kind);
    qcv_.notify_all();
    return ticket;
}

ReadTicket DiskKVBridge::try_read_priority(const DiskKVIdentity& id, DiskKVKind kind,
                                           std::span<std::byte> dst) {
    if (volume_breaker_tripped()) { return {}; }   // volume wedged: reject submission
    std::unique_lock<std::mutex> lock(qmu_, std::try_to_lock);
    if (!lock) {
        // A busy queue mutex is NOT a refusal: worker pop sections are µs-scale,
        // but the seed's fill_batch treats a null return as "no capacity this
        // visit" and closes the batch short — measured 8-page batches at
        // ~470MB/s where the device streams 2.5GB/s. Block briefly instead;
        // only real capacity limits (budget) may refuse a seed page read.
        lock.lock();
    }
    // Read admission is judged against the READ budget alone: a write backlog
    // parked on QLC-stalled workers must never refuse a seed page read.
    if (quit_ || read_outstanding() >= kReadBudget) { return {}; }
    auto ticket = std::make_shared<ReadCompletion>();
    ticket->progress_at_submit = last_read_done_ms().load(std::memory_order_acquire);
    if (!enabled_ || kind_index(kind) >= std::size(families_) || !family(kind).store) {
        ticket->result.store(DiskReadResult::Disabled, std::memory_order_release);
        return ticket;
    }
    if (dst.size() != family(kind).stride) {
        ticket->result.store(DiskReadResult::BadSize, std::memory_order_release);
        return ticket;
    }
    // Submit-time pin (same rationale as try_read): the seed lane is the
    // request path — its pages must not be stealable while queued.
    if (!family(kind).store->pin_read(id)) {
        ticket->result.store(DiskReadResult::Missing, std::memory_order_release);
        return ticket;
    }
    SpillJob job{};
    job.id = id; job.kind = kind; job.read = ticket; job.read_dst = dst; job.priority = true;
    job.pre_pinned = true;
    // Request-path lane: ahead of maintenance even inside the priority tier.
    try {
        seed_queue_.push_back(std::move(job));
    } catch (...) {
        family(kind).store->unpin_read(id);
        throw;
    }
    queued_reads_ += 1;
    lock.unlock();
    qcv_.notify_all();
    return ticket;
}

DiskReadResult DiskKVBridge::bounded_large_read(SpillJob& job) {
    // Shared attempt state: an abandoned thread may finish long after this
    // call returned, so everything it touches is heap-owned by the attempt.
    struct Attempt {
        std::unique_ptr<std::byte[]> buffer;
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::atomic<bool> abandoned{false};
        DiskReadResult result = DiskReadResult::IOFailure;
    };
    auto attempt     = std::make_shared<Attempt>();
    const auto n     = job.read_dst.size();
    // Uninitialized allocation: read_page_result overwrites all n bytes,
    // avoiding 146 MiB of zero-fill page faults per state restore.
    attempt->buffer.reset(new std::byte[n]);
    const auto id    = job.id;
    const auto kind  = job.kind;
    auto* store      = family(kind).store.get();
    std::thread worker([this, attempt, id, kind, store, n] {
        const auto res = store->read_page_result(id, {attempt->buffer.get(), n});
        {
            std::lock_guard<std::mutex> lock(attempt->mu);
            attempt->result = res;
            attempt->done = true;
        }
        attempt->cv.notify_one();
        if (attempt->abandoned.exchange(true)) { abandoned_ios_.fetch_sub(1); }
    });
    const auto deadline = std::chrono::steady_clock::now() + read_deadline();
    bool finished = false;
    {
        std::unique_lock<std::mutex> lock(attempt->mu);
        finished = attempt->cv.wait_until(lock, deadline, [&] { return attempt->done; });
    }
    if (finished) {
        worker.join();
        std::memcpy(job.read_dst.data(), attempt->buffer.get(), n);
        return attempt->result;
    }
    // Timeout: settle as IOFailure and leave the syscall behind on its own
    // thread (it cannot be cancelled). The engine's scratch was never touched
    // — the read landed in the attempt buffer — so the transaction's fail()
    // path (honest full recompute) is safe while the abandoned attempt drains.
    if (!attempt->abandoned.exchange(true)) { abandoned_ios_.fetch_add(1); }
    disk_kv_logf('W', "l3-bridge",
                 "read abandoned | kind=%u bytes=%zu id=%llu/%llu outstanding=%u | volume wedged?",
                 static_cast<unsigned>(kind), n,
                 static_cast<unsigned long long>(id.lo),
                 static_cast<unsigned long long>(id.hi),
                 abandoned_ios_.load(std::memory_order_relaxed));
    worker.detach();
    return DiskReadResult::IOFailure;
}

bool DiskKVBridge::bounded_sync_write(const DiskKVIdentity& id, DiskKVKind kind,
                                      std::span<const std::byte> bytes) {
    struct Attempt {
        std::vector<std::byte> bytes;
        std::vector<DiskKVStore::EvictedPage> evicted;
        std::atomic<bool> done{false};
        std::atomic<bool> abandoned{false};
        bool ok = false;
    };
    auto attempt    = std::make_shared<Attempt>();
    attempt->bytes.assign(bytes.begin(), bytes.end());
    auto* store     = family(kind).store.get();
    promise_add(id, kind);
    async_live_.fetch_add(1, std::memory_order_relaxed);
    std::thread worker([this, attempt, id, kind, store] {
        attempt->ok = store->upsert_page(id, attempt->bytes, &attempt->evicted);
        attempt->done.store(true, std::memory_order_release);
        if (attempt->abandoned.exchange(true)) { abandoned_ios_.fetch_sub(1); }
        promise_done(id, kind);
        async_live_.fetch_sub(1, std::memory_order_release);
        qcv_.notify_all();
    });
    const auto deadline = std::chrono::steady_clock::now() + write_deadline();
    bool finished = attempt->done.load(std::memory_order_acquire);
    while (!finished && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        finished = attempt->done.load(std::memory_order_acquire);
    }
    if (!finished) {
        // Attempt owns its payload copy; the abandoned thread touches nothing
        // the caller owns. The state degrades (best-effort by design) and the
        // next round restores from an older frontier.
        if (!attempt->abandoned.exchange(true)) { abandoned_ios_.fetch_add(1); }
        disk_kv_logf('W', "l3-bridge",
                     "sync write abandoned | kind=%u bytes=%zu id=%llu/%llu outstanding=%u",
                     static_cast<unsigned>(kind), bytes.size(),
                     static_cast<unsigned long long>(id.lo),
                     static_cast<unsigned long long>(id.hi),
                     abandoned_ios_.load(std::memory_order_relaxed));
        worker.detach();
        return false;
    }
    worker.join();
    if (!attempt->ok) { return false; }
    const std::size_t evicted_n = attempt->evicted.size();
    evict_pairs(kind, attempt->evicted);
    store->flush_index();
    std::lock_guard<std::mutex> lock(mu_);
    stats_.spills += 1;
    stats_.spill_bytes += bytes.size();
    stats_.evicted_slots += evicted_n;
    return true;
}

DiskKVBridge::AsyncWriteSlot*
DiskKVBridge::try_claim_async_slot(std::size_t bytes, std::chrono::milliseconds max_wait) {
    // Copy happens on the CALLING thread: the source (a D2H scratch or a dying
    // owner's host view) is typically leased and must be releasable the moment
    // the claim returns. The transient writer touches only ring-owned memory
    // and the store.
    const auto deadline = std::chrono::steady_clock::now() + max_wait;
    for (;;) {
        {
            std::lock_guard<std::mutex> lock(async_mu_);
            for (auto& candidate : async_slots_) {
                if (candidate.busy) { continue; }
                candidate.busy = true;
                try {
                    if (candidate.capacity != bytes) {
                        candidate.bytes = std::make_unique<std::byte[]>(bytes);
                        candidate.capacity = bytes;
                    }
                    return &candidate;
                } catch (...) {
                    candidate.busy = false;
                    throw;
                }
            }
        }
        if (max_wait.count() == 0 || std::chrono::steady_clock::now() >= deadline) {
            return nullptr;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

void DiskKVBridge::launch_async_write(AsyncWriteSlot* slot, const DiskKVIdentity& id,
                                      DiskKVKind kind, DiskKVStore* store, std::size_t bytes) {
    promise_add(id, kind);
    const auto payload = std::span<const std::byte>(slot->bytes.get(), bytes);
    async_live_.fetch_add(1, std::memory_order_relaxed);
    std::thread writer([this, slot, id, kind, store, payload] {
        std::vector<DiskKVStore::EvictedPage> evicted;
        const bool ok = store->upsert_page(id, payload, &evicted);
        if (!ok) {
            disk_kv_logf('W', "l3-bridge",
                         "async write failed | kind=%u id=%llu/%llu | degrade to delta recompute",
                         static_cast<unsigned>(kind),
                         static_cast<unsigned long long>(id.lo),
                         static_cast<unsigned long long>(id.hi));
        } else {
            evict_pairs(kind, evicted);
            store->flush_index();
            std::lock_guard<std::mutex> lock(mu_);
            stats_.spills += 1;
            stats_.spill_bytes += payload.size();
            stats_.evicted_slots += evicted.size();
        }
        promise_done(id, kind);   // landed or failed: waiters stop waiting either way
        {
            std::lock_guard<std::mutex> lock(async_mu_);
            slot->busy = false;
        }
        async_live_.fetch_sub(1, std::memory_order_release);
        qcv_.notify_all();
    });
    writer.detach();
}

bool DiskKVBridge::spill_page_async(const DiskKVIdentity& id, DiskKVKind kind,
                                    std::span<const std::byte> bytes, bool wait_for_slot) {
    if (!enabled_ || kind_index(kind) >= std::size(families_)) { return false; }
    if (volume_breaker_tripped()) { return false; }
    const Family& f = family(kind);
    if (f.store == nullptr || bytes.size() != f.stride) { return false; }
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (f.store->contains(id)) {
            stats_.spill_dups += 1;
            return true;  // already restorable (dedupe)
        }
    }
    AsyncWriteSlot* slot = try_claim_async_slot(bytes.size(), std::chrono::milliseconds(0));
    if (slot == nullptr) {
        // Saturated ring. The load-bearing owner-death states must not
        // silently skip - a missing endpoint state orphans the whole
        // persisted chain and the next round pays a full recompute.
        // Degrade to the bounded synchronous write (the pre-async
        // behavior, bounded by the write deadline) instead.
        if (wait_for_slot) { return bounded_sync_write(id, kind, bytes); }
        return false;
    }
    std::memcpy(slot->bytes.get(), bytes.data(), bytes.size());
    launch_async_write(slot, id, kind, f.store.get(), bytes.size());
    return true;
}

bool DiskKVBridge::spill_page_async_bounded(const DiskKVIdentity& id, DiskKVKind kind,
                                            std::span<const std::byte> bytes,
                                            std::chrono::milliseconds max_wait) {
    if (!enabled_ || kind_index(kind) >= std::size(families_)) { return false; }
    if (volume_breaker_tripped()) { return false; }
    const Family& f = family(kind);
    if (f.store == nullptr || bytes.size() != f.stride) { return false; }
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (f.store->contains(id)) {
            stats_.spill_dups += 1;
            return true;  // already restorable (dedupe)
        }
    }
    AsyncWriteSlot* slot = try_claim_async_slot(bytes.size(), max_wait);
    if (slot == nullptr) { return false; }   // drop: never block the request path
    std::memcpy(slot->bytes.get(), bytes.data(), bytes.size());
    launch_async_write(slot, id, kind, f.store.get(), bytes.size());
    return true;
}

bool DiskKVBridge::drop_page(const DiskKVIdentity& id, DiskKVKind kind) {
    if (!enabled_ || kind_index(kind) >= std::size(families_)) { return false; }
    Family& f = family(kind);
    if (f.store == nullptr) { return false; }
    return f.store->evict(id);
}

bool DiskKVBridge::restore_page(const DiskKVIdentity& id, DiskKVKind kind,
                                std::span<std::byte> dst) const {
    if (!enabled_ || kind_index(kind) >= std::size(families_)) { return false; }
    const Family& f = family(kind);
    if (f.store == nullptr || dst.size() != f.stride) { return false; }
    if (!f.store->read_page(id, dst)) {
        std::lock_guard<std::mutex> lock(mu_);
        stats_.restore_misses += 1;
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    stats_.restores += 1;
    stats_.restore_bytes += f.stride;
    return true;
}

DiskKVBridge::LiveState DiskKVBridge::live_state() {
    std::lock_guard<std::mutex> lock(qmu_);
    return {seed_queue_.size(), priority_queue_.size(), queue_.size(),
            in_flight_, in_flight_reads_,
            volume_breaker_tripped()};
}

void DiskKVBridge::evict_pairs(DiskKVKind written,
                               const std::vector<DiskKVStore::EvictedPage>& evicted) {
    if (evicted.empty()) { return; }
    const int wi = static_cast<int>(kind_index(written));
    const int si = wi == static_cast<int>(DiskKVKind::MainKV)
                       ? static_cast<int>(DiskKVKind::BackendKV)
                       : wi == static_cast<int>(DiskKVKind::BackendKV)
                             ? static_cast<int>(DiskKVKind::MainKV)
                             : -1;   // state images have no twin
    if (si < 0) { return; }
    Family& sibling = families_[si];
    if (sibling.store == nullptr) { return; }
    std::vector<DiskKVIdentity> ids;
    ids.reserve(evicted.size());
    for (const auto& page : evicted) { ids.push_back(page.id); }
    sibling.store->evict_identities(ids);
    std::lock_guard<std::mutex> lock(mu_);
    stats_.evicted_slots += ids.size();
}

bool DiskKVBridge::state_image_indexed(const DiskKVIdentity& id) const {
    return indexed(id, DiskKVKind::StateImage);
}

bool DiskKVBridge::indexed(const DiskKVIdentity& id, DiskKVKind kind) const {
    if (!enabled_ || kind_index(kind) >= std::size(families_)) { return false; }
    const Family& f = family(kind);
    return f.store != nullptr && f.store->contains(id);
}

bool DiskKVBridge::contains(const DiskKVIdentity& id, DiskKVKind kind) const {
    if (!enabled_ || kind_index(kind) >= std::size(families_)) { return false; }
    const Family& f = family(kind);
    if (f.store == nullptr) { return false; }
    if (f.store->contains(id)) { return true; }
    return promised(id, kind);   // submitted write still in flight
}

std::size_t DiskKVBridge::probe_prefix(const std::vector<DiskKVIdentity>& page_ids,
                                       DiskKVKind kind) const {
    if (!enabled_ || kind_index(kind) >= std::size(families_)) { return 0; }
    const Family& f = family(kind);
    if (f.store == nullptr) { return 0; }
    // Walk from page 0; the first miss stops the prefix.
    for (std::size_t p = 0; p < page_ids.size(); ++p) {
        if (!f.store->contains(page_ids[p])) { return p; }
    }
    return page_ids.size();
}

void DiskKVBridge::record_probe(std::uint32_t prompt_tokens,
                                std::uint32_t restorable_tokens) const {
    if (!enabled_ || restorable_tokens == 0 || opts_.base_path.empty()) { return; }
    try {
        const std::string path = opts_.base_path + "/diskkv_probe.jsonl";
        std::ofstream out(path, std::ios::app);
        if (!out) { return; }
        out << "{\"event\":\"diskkv_probe\",\"prompt_tokens\":" << prompt_tokens
            << ",\"restorable_tokens\":" << restorable_tokens << "}\n";
    } catch (...) {
    }
}

void DiskKVBridge::touch(const DiskKVIdentity& id, DiskKVKind kind) {
    if (!enabled_ || kind_index(kind) >= std::size(families_)) { return; }
    const Family& f = family(kind);
    if (f.store == nullptr) { return; }
    f.store->touch(id);
}

bool DiskKVBridge::touch_lru(const DiskKVIdentity& id, DiskKVKind kind) {
    if (!enabled_ || kind_index(kind) >= std::size(families_)) { return false; }
    const Family& f = family(kind);
    if (f.store == nullptr) { return false; }
    return f.store->touch_lru(id);
}

std::size_t DiskKVBridge::probe_batch_sync(std::span<const DiskKVIdentity> ids, DiskKVKind kind,
                                           std::vector<std::size_t>& missing) {
    missing.clear();
    if (!enabled_ || kind_index(kind) >= std::size(families_)) {
        missing.reserve(ids.size());
        for (std::size_t i = 0; i < ids.size(); ++i) { missing.push_back(i); }
        return 0;
    }
    const Family& f = family(kind);
    if (f.store == nullptr) {
        missing.reserve(ids.size());
        for (std::size_t i = 0; i < ids.size(); ++i) { missing.push_back(i); }
        return 0;
    }
    std::vector<std::size_t> store_missing;
    store_missing.reserve(ids.size());
    std::size_t hits = f.store->touch_batch_lru(ids, store_missing);
    for (const std::size_t idx : store_missing) {
        if (promised(ids[idx], kind)) {
            ++hits;
        } else {
            missing.push_back(idx);
        }
    }
    if (hits != 0) {
        std::lock_guard<std::mutex> lock(mu_);
        stats_.spill_dups += hits;
    }
    return hits;
}

std::vector<std::uint32_t> DiskKVBridge::live_state_frontiers() const {
    std::vector<std::uint32_t> out;
    if (!enabled_) { return out; }
    const Family& f = family(DiskKVKind::StateImage);
    if (f.store == nullptr) { return out; }
    for (const DiskKVIdentity& id : f.store->live_identities()) {
        if (id.frontier != 0) { out.push_back(id.frontier); }
    }
    return out;
}

DiskKVBridgeStats DiskKVBridge::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

std::size_t DiskKVBridge::used_bytes(DiskKVKind kind) const {
    if (kind_index(kind) >= std::size(families_)) { return 0; }
    const Family& f = family(kind);
    return f.store ? f.store->used_bytes() : 0;
}

std::uint32_t DiskKVBridge::slot_count(DiskKVKind kind) const {
    if (kind_index(kind) >= std::size(families_)) { return 0; }
    const Family& f = family(kind);
    return f.store ? f.store->slot_count() : 0;
}

const std::string& DiskKVBridge::path(DiskKVKind kind) const {
    static const std::string kEmpty;
    if (kind_index(kind) >= std::size(families_)) { return kEmpty; }
    const Family& f = family(kind);
    return f.store ? f.path : kEmpty;
}

DiskKVBridge::Family& DiskKVBridge::family(DiskKVKind kind) {
    return families_[kind_index(kind)];
}
const DiskKVBridge::Family& DiskKVBridge::family(DiskKVKind kind) const {
    return families_[kind_index(kind)];
}

} // namespace ninfer
