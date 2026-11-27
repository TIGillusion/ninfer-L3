#include <vector>
#include "core/disk_kv_store.h"

#include "core/disk_kv_log.h"

#ifdef _WIN32
#include "core/posix_shim.h"
#include <io.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace ninfer {
namespace {

// NINFER_BRIDGE_TRACE=1 logs store write milestones for stall forensics.
inline bool store_trace() {
    static const bool on = std::getenv("NINFER_BRIDGE_TRACE") != nullptr;
    return on;
}

constexpr std::size_t kAlignment = 4096;
constexpr std::size_t kTrailerSize = 128;
// Cap per-syscall IO. A 146 MiB single pread/pwrite against the mounted
// volume (docker-desktop bind mount over VHDX) wedged the VM I/O stack twice
// in production, hanging the caller indefinitely; every wait must be bounded
// and individually restartable. Chunked calls reach the same bandwidth.
constexpr std::size_t kMaxIOChunk = 8U << 20;

// Unbuffered (O_DIRECT) I/O requires sector-aligned offsets, counts, AND
// buffers. The slot region [slot*pitch, +pitch) is 4096-aligned by
// construction, but the 48-byte slot header sits INLINE before the payload,
// so raw payload offsets/sizes are misaligned. All slot I/O therefore
// composes/parses through a per-thread aligned bounce covering the whole
// slot region — zero extra device traffic (one aligned transfer replaces the
// header+payload split), one memcpy of the payload on the CPU side.
constexpr std::size_t kAlign = 4096;
// Small (page-sized) slot regions reuse a per-thread bounce; big regions
// (154 MiB state images) take a transient aligned heap allocation instead —
// a thread_local would pin one image per worker (12 x 154 MiB = 1.8 GiB).
constexpr std::size_t kSmallBounceMax = 8U << 20;

// The bounce allocator must stay portable: the L3 line also builds on Linux,
// where only the POSIX aligned allocation exists.
#if defined(_WIN32)
void* aligned_bounce_alloc(std::size_t bytes) { return _aligned_malloc(bytes, kAlign); }
void aligned_bounce_free(void* ptr) { _aligned_free(ptr); }
#else
void* aligned_bounce_alloc(std::size_t bytes) {
    void* raw = nullptr;
    return posix_memalign(&raw, kAlign, bytes) == 0 ? raw : nullptr;
}
void aligned_bounce_free(void* ptr) { std::free(ptr); }
#endif

struct AlignedBounce {
    std::byte* ptr = nullptr;
    bool heap = false;

    explicit AlignedBounce(std::size_t bytes) {
        if (bytes <= kSmallBounceMax) {
            static thread_local std::vector<std::byte> store;
            if (store.size() < bytes + kAlign) { store.assign(bytes + kAlign, std::byte{0}); }
            auto addr = reinterpret_cast<std::uintptr_t>(store.data());
            ptr = reinterpret_cast<std::byte*>((addr + kAlign - 1) & ~static_cast<std::uintptr_t>(kAlign - 1));
        } else {
            ptr = static_cast<std::byte*>(aligned_bounce_alloc(bytes + kAlign));
            heap = ptr != nullptr;
            // Do not zero-fill the whole 146 MiB buffer here: reads overwrite
            // the entire slot_pitch_ from disk, and upsert_page explicitly
            // zeroes only the <4 KiB trailing alignment pad.
        }
    }
    ~AlignedBounce() {
        if (heap) { aligned_bounce_free(ptr); }
    }
    AlignedBounce(const AlignedBounce&) = delete;
    AlignedBounce& operator=(const AlignedBounce&) = delete;
};

std::size_t round_up(std::size_t v, std::size_t a) { return (v + (a - 1)) & ~(a - 1); }

std::string index_path(const std::string& data_path) {
    return data_path + ".idx";
}

struct CrcTable {
    // Slicing-by-8 tables for the SAME polynomial as the original byte-wise
    // table (0xEDB88320, the reflected CRC-32 / zlib polynomial) — values are
    // bit-identical to the byte-wise implementation, so every page ever
    // written stays valid. (The SSE4.2 _mm_crc32_* instruction computes the
    // *Castagnoli* CRC32C and is NOT value-compatible with this format.)
    std::array<std::array<std::uint32_t, 256>, 8> t{};
    CrcTable() {
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[0][i] = c;
        }
        for (std::size_t s = 1; s < 8; ++s) {
            for (std::uint32_t i = 0; i < 256; ++i) {
                const std::uint32_t prev = t[s - 1][i];
                t[s][i] = (prev >> 8) ^ t[0][prev & 0xFFu];
            }
        }
    }
};
const CrcTable& crc_table() {
    static const CrcTable tbl;
    return tbl;
}

} // namespace

std::uint64_t DiskKVStore::crc32c(std::span<const std::byte> data) {
    const auto& tbl = crc_table();
    const std::byte* p = data.data();
    std::size_t n = data.size();
    std::uint32_t c = 0xFFFFFFFFu;
    // Slicing-by-8: identical values to the original byte-wise loop, ~8-16x
    // faster (the byte-wise loop was the dominant cost of large sweeps).
    auto le32 = [](const std::byte* q) {
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(q[0])) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q[1])) << 8) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q[2])) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q[3])) << 24);
    };
    while (n >= 8) {
        c ^= le32(p);
        const std::uint32_t next = le32(p + 4);
        c = tbl.t[7][c & 0xFFu] ^ tbl.t[6][(c >> 8) & 0xFFu] ^ tbl.t[5][(c >> 16) & 0xFFu] ^
            tbl.t[4][(c >> 24) & 0xFFu] ^ tbl.t[3][next & 0xFFu] ^
            tbl.t[2][(next >> 8) & 0xFFu] ^ tbl.t[1][(next >> 16) & 0xFFu] ^
            tbl.t[0][(next >> 24) & 0xFFu];
        p += 8;
        n -= 8;
    }
    for (; n > 0; --n, ++p) {
        const std::uint8_t v = static_cast<std::uint8_t>(*p);
        c = tbl.t[0][(c ^ v) & 0xFFu] ^ (c >> 8);
    }
    return static_cast<std::uint64_t>(c ^ 0xFFFFFFFFu);
}

// ---------- layout ----------

std::size_t DiskKVStore::slot_bytes() const noexcept {
    return round_up(kSlotHeaderSize + opts_.slot_size, kAlignment);
}
std::size_t DiskKVStore::data_bytes() const noexcept {
    return static_cast<std::size_t>(max_slots_) * slot_bytes();
}
std::size_t DiskKVStore::trailer_off() const noexcept {
    return round_up(data_bytes(), kAlignment);
}
std::size_t DiskKVStore::page_off(std::uint32_t slot) const noexcept {
    return static_cast<std::size_t>(slot) * slot_bytes() + kSlotHeaderSize;
}
const DiskKVStore::Header* DiskKVStore::slot_hdr_c(std::uint32_t slot) const {
    return reinterpret_cast<const Header*>(base_ + static_cast<std::size_t>(slot) * slot_bytes());
}

// ---------- lifecycle ----------

DiskKVStore::DiskKVStore(Options opts) : opts_(std::move(opts)) {
    if (opts_.path.empty()) { throw std::invalid_argument("disk kv store path is empty"); }
    if (opts_.slot_size < kSlotHeaderSize) {
        throw std::invalid_argument("disk kv store slot_size too small");
    }
    if (opts_.max_slots == 0) {
        if (opts_.capacity_bytes == 0) {
            throw std::invalid_argument("disk kv store needs max_slots or capacity_bytes");
        }
        opts_.max_slots = static_cast<std::uint32_t>(
            opts_.capacity_bytes / round_up(kSlotHeaderSize + opts_.slot_size, kAlignment));
        if (opts_.max_slots == 0) { throw std::invalid_argument("capacity too small"); }
    }
    max_slots_ = opts_.max_slots;
    readers_.assign(max_slots_, 0);
    slot_touch_ns_.assign(max_slots_, 0);
    slot_pitch_ = slot_bytes();
    file_bytes_ = trailer_off() + kTrailerSize;

    // Free-pool watermark (see upsert_page). NINFER_L3_FREE_POOL_PCT=0 opts out
    // entirely; the default keeps ~4% of slots as a refill-able free pool so
    // spill writes batch their evictions instead of paying one inline
    // eviction (and one read/write interleave on the NVMe) per page.
    {
        unsigned pct = 4;
        if (const char* e = std::getenv("NINFER_L3_FREE_POOL_PCT")) {
            const unsigned long v = ::strtoul(e, nullptr, 10);
            if (v != 0 || e[0] == '0') { pct = static_cast<unsigned>(v > 25 ? 25 : v); }
        }
        // Clamp to the geometry: the pool must stay a minority of the store on
        // small-capacity fixtures (a 4-slot test store has no 8-slot pool).
        const std::uint32_t low_raw =
            std::max<std::uint32_t>(8, max_slots_ / 100 * pct);
        const std::uint32_t target_raw = low_raw * 2;
        free_pool_low_ = pct == 0 ? 0 : std::min(low_raw, std::max<std::uint32_t>(1, max_slots_ / 4));
        free_pool_target_ = pct == 0 ? 0
                                     : std::min(std::max(target_raw, free_pool_low_ + 1),
                                                std::max<std::uint32_t>(2, max_slots_ / 2));
        if (free_pool_low_ != 0) {
            disk_kv_logf('I', "l3-store",
                         "free pool | low=%u target=%u slots=%u pct=%u",
                         free_pool_low_, free_pool_target_, max_slots_, pct);
        }
    }

    // Occupancy watermark pair (see the header comment). Env-gated, 0 = off.
    // Production geometry observed all three families pinned at 95-97% full,
    // which re-triggers the inline refill on effectively every write; the
    // watermark pair trades a slice of cold-page cache for a deep, stable
    // free pool (one bulk LRU pass per occupancy crossing instead of churn).
    {
        const auto env_pct = [](const char* name) -> unsigned {
            if (const char* e = std::getenv(name)) {
                const unsigned long v = ::strtoul(e, nullptr, 10);
                if (v != 0 || e[0] == '0') { return static_cast<unsigned>(v > 99 ? 99 : v); }
            }
            return 0;
        };
        const unsigned high = env_pct("NINFER_L3_HIGH_WM_PCT");
        const unsigned low  = env_pct("NINFER_L3_LOW_WM_PCT");
        if (high > 0 && low > 0 && low < high) {
            high_wm_slots_ = std::max<std::uint32_t>(1, max_slots_ / 100 * high);
            low_wm_slots_  = std::max<std::uint32_t>(1, max_slots_ / 100 * low);
            disk_kv_logf('I', "l3-store",
                         "occupancy watermark | high=%u low=%u slots=%u (%u%%/%u%%)",
                         high_wm_slots_, low_wm_slots_, max_slots_, high, low);
        }
    }

    // _stat64, not the SDK's 32-bit `struct stat`: the 88 GiB store exceeds
    // the 4-byte st_size and the plain stat would report EOVERFLOW (probe-proven).
    struct _stat64 st{};
    const bool data_exists = (::stat(opts_.path.c_str(), &st) == 0 && st.st_size > 0);
    if (!data_exists) {
        create_fresh();
    } else {
        if (static_cast<std::size_t>(st.st_size) < file_bytes_) {
            throw std::runtime_error("disk kv store " + opts_.path +
                                     " smaller than required by current geometry");
        }
        // Open the EXISTING file: never truncate.
        fd_ = ::open(opts_.path.c_str(), O_RDWR | O_DIRECT, 0644);
        if (fd_ < 0 && (errno == EINVAL || errno == EACCES)) {
            fd_ = ::open(opts_.path.c_str(), O_RDWR, 0644);   // FS without NO_BUFFERING support
        }
        if (fd_ < 0) {
            throw std::runtime_error(std::string("open failed: ") + std::strerror(errno));
        }
        void* mapped = ::mmap(nullptr, file_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (mapped == MAP_FAILED) {
            const int e = errno;
            ::close(fd_); fd_ = -1;
            throw std::runtime_error(std::string("mmap failed: ") + std::strerror(e));
        }
        base_ = static_cast<std::byte*>(mapped);
    }
    for (std::uint32_t s = 0; s < max_slots_; ++s) { free_slots_.push_back(s); }

    // Fast path: load the packed index (a full slot scan here costs minutes on
    // virtiofs-mounted stores; stale rows are checked against slot identities,
    // including interrupted batches). Data CRCs stay lazily verified at
    // read time by design (a corrupted page becomes a restore miss). Without a
    // valid index file a full scan rebuilds it.
    // An EMPTY but structurally-valid index (count=0 .idx written at creation,
    // engine hard-killed before the first flush — observed 2026-11-14: 40min
    // of production chains unreachable after Stop-Process) must NOT satisfy
    // the fast path either: fall back to the scan so hard-killed stores
    // recover. A truly fresh store just pays one cheap parallel scan.
    if (!load_index() || index_.empty()) {
        rebuild_from_scan();
    }
}

void DiskKVStore::create_fresh() {
    fd_ = ::open(opts_.path.c_str(), O_RDWR | O_CREAT | O_DIRECT, 0644);
    if (fd_ < 0 && (errno == EINVAL || errno == EACCES)) {
        fd_ = ::open(opts_.path.c_str(), O_RDWR | O_CREAT, 0644);   // FS fallback
    }
    if (fd_ < 0) {
        throw std::runtime_error(std::string("open failed: ") + std::strerror(errno));
    }
    if (::ftruncate(fd_, static_cast<std::int64_t>(file_bytes_)) != 0) {
        const int e = errno;
        ::close(fd_); fd_ = -1;
        throw std::runtime_error(std::string("ftruncate failed: ") + std::strerror(e));
    }
    void* mapped = ::mmap(nullptr, file_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (mapped == MAP_FAILED) {
        const int e = errno;
        ::close(fd_); fd_ = -1;
        throw std::runtime_error(std::string("mmap failed: ") + std::strerror(e));
    }
    base_ = static_cast<std::byte*>(mapped);
}

DiskKVStore::~DiskKVStore() {
    // Persist the batched index on teardown: the bridge has drained accepted
    // work before destroying its stores, so this flush races nobody. Without
    // it, a graceful SIGTERM shutdown loses every index row written since the
    // last threshold flush and the next open degrades to a full scan.
    try { flush_index(); } catch (...) {}
    if (base_ != nullptr) {
        ::munmap(base_, file_bytes_);
        base_ = nullptr;
    }
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
}

// ---------- index persistence ----------

bool DiskKVStore::load_index() {
    const std::string path = index_path(opts_.path);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { return false; }  // no index yet: caller rebuilds
    IdxHeader hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 ||
        hdr.magic != IdxHeader::kMagic ||
        hdr.version != 1 || hdr.count > max_slots_ ||
        hdr.slot_size != static_cast<std::uint32_t>(slot_bytes()) ||
        hdr.max_slots != max_slots_) {
        std::fclose(f);
        return false;  // foreign/corrupt index: caller rebuilds
    }
    std::vector<IdxEntry> rows(hdr.count);
    if (hdr.count > 0 &&
        std::fread(rows.data(), sizeof(IdxEntry), hdr.count, f) != hdr.count) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);

    index_.clear();
    index_.reserve(hdr.count);
    free_slots_.clear();
    free_slots_.reserve(max_slots_);

    // Header-only check per row: the index row must agree with the slot
    // header. If the slot was repurposed (different identity), drop the row.
    // Data integrity is verified lazily at READ time (read_page CRC) — a
    // corrupted page becomes a restore miss, not a startup cost.
    //
    // The header is pread from a small thread pool, NOT read through the
    // mapping: one random 4 KiB mapping fault per live page serialized this
    // loop into ~10 minutes at startup on the production volume (224K live
    // rows and growing with the store, 83% CPU in fault churn), while the
    // same reads through pread run in parallel. read_page_result still
    // verifies identity and CRC on every restore, so this pass guards only
    // the index's agreement with the data file — never data integrity.
    struct HeaderCheck {
        Header header{};
        bool ok = false;
    };
    std::vector<IdxEntry> candidates;
    candidates.reserve(rows.size());
    for (const IdxEntry& r : rows) {
        if (r.slot < max_slots_) { candidates.push_back(r); }  // defensive: ignore bad row
    }
    std::vector<HeaderCheck> checks(candidates.size());
    const auto validate_range = [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const IdxEntry& r = candidates[i];
            Header h{};
            // O_DIRECT fd: read the whole aligned 4096 header page, parse the
            // 48-byte header from its head. A short/failed read drops the row
            // (rows are recoverable: a later rebuild scan re-homes them).
            alignas(4096) char page[4096];
            const ssize_t n = ::pread(fd_, page, sizeof(page),
                                      static_cast<std::int64_t>(r.slot * slot_pitch_));
            if (n != static_cast<ssize_t>(sizeof(page))) { continue; }
            std::memcpy(&h, page, sizeof(Header));
            const DiskKVIdentity id{r.lo, r.hi, r.tag, r.frontier};
            checks[i].ok = h.magic == Header::kMagic && h.lo == id.lo &&
                           h.hi == id.hi && h.tag == id.tag && h.frontier == id.frontier;
            if (checks[i].ok) { checks[i].header = h; }
        }
    };
    const auto load_started = std::chrono::steady_clock::now();
    const std::size_t total = candidates.size();
    if (total != 0) {
        unsigned workers = std::thread::hardware_concurrency();
        workers = std::clamp(workers == 0 ? 4U : workers, 2U, 8U);
        struct Range {
            std::size_t begin = 0;
            std::size_t end = 0;
        };
        std::vector<Range> ranges;
        for (unsigned t = 0; t < workers; ++t) {
            const std::size_t b = total * t / workers;
            const std::size_t e = total * (t + 1) / workers;
            if (b < e) { ranges.push_back(Range{b, e}); }
        }
        std::vector<std::thread> pool;
        std::size_t spawned = 1;  // range 0 always runs on this thread
        try {
            for (std::size_t i = 1; i < ranges.size(); ++i) {
                pool.emplace_back(validate_range, ranges[i].begin, ranges[i].end);
                spawned = i + 1;
            }
        } catch (...) {
            // A smaller pool than planned is fine; unspawned ranges run below.
        }
        validate_range(ranges[0].begin, ranges[0].end);
        for (auto& worker : pool) { worker.join(); }
        for (std::size_t i = spawned; i < ranges.size(); ++i) {
            validate_range(ranges[i].begin, ranges[i].end);
        }
    }
    std::size_t dropped = 0;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (!checks[i].ok) { ++dropped; continue; }
        // Rebuild the LRU map as well: a restart must never leave the
        // eviction index empty. Observed failure: the fast path filled
        // index_ but not lru_, so a full store failed EVERY upsert with
        // "no victim" after redeploy (208 FAILs / 19 owner-retained 503s
        // in one window) — evict_one_lru had no candidates at all.
        const DiskKVIdentity id{candidates[i].lo, candidates[i].hi,
                                candidates[i].tag, candidates[i].frontier};
        record_live(id, checks[i].header.crc, candidates[i].slot, checks[i].header.last_used);
    }
    disk_kv_logf('I', "l3-store",
                 "index fast-path | rows=%zu dropped=%zu took=%.1fs",
                 candidates.size(), dropped,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - load_started).count());

    // Rebuild the free pool from the (verified) live slots.
    std::vector<bool> live(max_slots_, false);
    for (const auto& [id, s] : index_) { live[s] = true; }
    for (std::uint32_t s = 0; s < max_slots_; ++s) {
        if (!live[s]) { free_slots_.push_back(s); }
    }
    return true;
}

void DiskKVStore::rebuild_from_scan() {
    index_.clear();
    readers_.assign(max_slots_, 0);
    slot_touch_ns_.assign(max_slots_, 0);
    free_slots_.clear();
    free_slots_.reserve(max_slots_);
    clock_ = 0;
    std::vector<bool> live(max_slots_, false);
    for (std::uint32_t s = 0; s < max_slots_; ++s) {
        const Header& h = *slot_hdr_c(s);
        if (h.magic != Header::kMagic) { continue; }
        const std::uint64_t crc =
            crc32c(std::span<const std::byte>(base_ + page_off(s), opts_.slot_size));
        if (crc != h.crc) { continue; }  // torn/corrupt slot: dead
        const DiskKVIdentity id{h.lo, h.hi, h.tag, h.frontier};
        record_live(id, h.crc, s, h.last_used);  // index_ + slot_ids_ + lru_
        live[s] = true;
    }
    for (std::uint32_t s = 0; s < max_slots_; ++s) {
        if (!live[s]) { free_slots_.push_back(s); }
    }
    rebuilt_from_scan_ = true;
    index_dirty_ = true;
    flush_index();
}

void DiskKVStore::serialize_index_unlocked(std::string& blob) {
    // Caller holds mu_. Serialize the FULL index into memory (header + entries,
    // ~1-3MB for production geometries): the file write itself happens outside mu_
    // (see flush_index) so a wedged volume cannot hold the store lock.
    IdxHeader hdr{};
    hdr.magic     = IdxHeader::kMagic;
    hdr.version   = 1;
    hdr.count     = static_cast<std::uint32_t>(index_.size());
    hdr.slot_size = static_cast<std::uint32_t>(slot_bytes());
    hdr.max_slots = max_slots_;
    hdr.clock     = clock_;
    blob.append(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    IdxEntry r{};
    for (const auto& [id, s] : index_) {
        r.lo = id.lo;
        r.hi = id.hi;
        r.tag = id.tag;
        r.frontier = id.frontier;
        r.slot = s;
        blob.append(reinterpret_cast<const char*>(&r), sizeof(r));
    }
}

bool DiskKVStore::write_index_blob(const std::string& blob) {
    // Atomic publication only: no fsync on the hot path. A torn index is
    // recovered by a full header rescan on next open (cheap: slots are
    // CRC-verified), and the spill worker would otherwise stall behind fsync
    // latency per page.
    const std::string path = index_path(opts_.path);
    const std::string tmp  = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) { return false; }
    bool ok = std::fwrite(blob.data(), 1, blob.size(), f) == blob.size();
    if (std::fflush(f) != 0) { ok = false; }
    if (std::fclose(f) != 0) { ok = false; }
    // POSIX rename() REPLACES an existing destination; the CRT rename() on
    // Windows does NOT (MoveFile semantics), so after the very first flush
    // created an empty .idx every later publication failed silently here and
    // every restart degraded to the full header scan (production logged
    // "index fast-path | rows=0" at every start, 2026-11-16 onward;
    // 2-4 minute rebuild each boot). std::filesystem::rename carries the
    // POSIX replace semantics on both platforms (MSVC maps it to
    // MOVEFILE_REPLACE_EXISTING) — the same pattern context_cost.cpp already
    // uses for its atomic publication.
    std::error_code ec;
    if (!ok) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

// ---------- internals ----------

std::uint64_t DiskKVStore::bump_clock() noexcept {
    return ++clock_;
}

bool DiskKVStore::pwrite_full(const std::byte* data, std::size_t bytes, std::int64_t off) {
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pwrite(fd_, data + done, bytes - done, off + static_cast<std::int64_t>(done));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) { continue; }
            return false;
        }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

std::int64_t DiskKVStore::eviction_grace_ns() noexcept {
    // 0 = off (upstream behavior). Seconds -> ns, read once.
    static const std::int64_t v = [] {
        const char* s = std::getenv("NINFER_L3_EVICTION_GRACE_S");
        return (s != nullptr && *s != 0) ? std::atoll(s) * 1000000000LL : 0;
    }();
    return v;
}

void DiskKVStore::stamp_slot_wall(std::uint32_t slot) noexcept {
    // Caller holds mu_ (or is otherwise serialized against evictions).
    if (slot < slot_touch_ns_.size()) {
        slot_touch_ns_[slot] = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
}

void DiskKVStore::record_live(const DiskKVIdentity& id, std::uint32_t crc, std::uint32_t slot,
                              std::uint64_t last_used) {
    index_[id] = slot;
    slot_ids_[slot] = SlotMeta{.id = id, .crc = crc};
    if (last_used > clock_) { clock_ = last_used; }
    lru_insert(slot, last_used);
    stamp_slot_wall(slot);
}

void DiskKVStore::lru_insert(std::uint32_t slot, std::uint64_t last_used) {
    // Caller holds mu_.
    lru_erase(slot);
    auto it = lru_.emplace(last_used, slot).first;
    lru_slot_[slot] = it;
}

void DiskKVStore::lru_erase(std::uint32_t slot) noexcept {
    // Caller holds mu_.
    const auto sit = lru_slot_.find(slot);
    if (sit != lru_slot_.end()) {
        lru_.erase(sit->second);
        lru_slot_.erase(sit);
    }
}

void DiskKVStore::release_slot(std::uint32_t slot) {
    free_slots_.push_back(slot);
}

std::optional<DiskKVStore::EvictedPage> DiskKVStore::evict_one_lru() {
    // Caller holds mu_. The LRU map yields the coldest eligible slot in
    // O(log n) amortized; a protected or mid-read victim is skipped. (The
    // previous full-index scan touched every slot's mmap header page — ~26K
    // faults per scan on a store larger than VM memory — and held mu_ for
    // minutes once the store was full, starving every other store op.)
    //
    // Pure in-memory: the victim's identity comes from slot_ids_, and the
    // stale on-disk header is invalidated at slot reuse (pwrite, outside
    // mu_) instead of here. Nothing under mu_ touches the mmap, so a bulk
    // refill can no longer freeze admission/prefill/restore for the seconds
    // the header faults used to take.
    //
    // Eviction grace (NINFER_L3_EVICTION_GRACE_S, 0 = off): pages touched
    // within the window are skipped so an idle session's chain survives a
    // capacity burst and is intact when the session returns. The scan is
    // bounded — after kGraceScanBound fresh entries the grace is waived and
    // the coldest eligible (or the next eligible beyond the bound) is taken,
    // so a store saturated with fresh pages always makes forward progress.
    const std::int64_t grace_ns = eviction_grace_ns();
    const std::int64_t now_ns = grace_ns > 0
        ? std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now().time_since_epoch()).count()
        : 0;
    constexpr std::size_t kGraceScanBound = 512;
    std::size_t scanned = 0;
    bool grace_active = grace_ns > 0;
    auto cold_it = lru_.end();   // coldest eligible seen while grace holds
    for (auto it = lru_.begin(); it != lru_.end(); ++it) {
        const std::uint32_t s = it->second;
        if (s >= readers_.size()) { continue; }
        if (readers_[s] != 0) { continue; }                  // mid-read: do not recycle
        const auto mit = slot_ids_.find(s);
        if (mit == slot_ids_.end()) { continue; }            // never stamped: skip
        if (protected_identity(mit->second.id)) { continue; }
        if (cold_it == lru_.end()) { cold_it = it; }
        if (grace_active) {
            if (++scanned > kGraceScanBound) { break; }      // waive: take coldest eligible
            const std::int64_t age = now_ns - slot_touch_ns_[s];
            if (age >= 0 && age < grace_ns) { continue; }    // within grace: keep it
            grace_active = false;                            // this victim is old enough
        }
        const EvictedPage victim{mit->second.id, s};
        lru_.erase(it);
        lru_slot_.erase(s);
        index_.erase(mit->second.id);
        slot_ids_.erase(mit);
        release_slot(s);
        return victim;
    }
    if (grace_ns > 0 && cold_it != lru_.end()) {
        const std::uint32_t s = cold_it->second;
        const auto mit = slot_ids_.find(s);
        const EvictedPage victim{mit->second.id, s};
        lru_.erase(cold_it);
        lru_slot_.erase(s);
        index_.erase(mit->second.id);
        slot_ids_.erase(mit);
        release_slot(s);
        return victim;
    }
    return std::nullopt;
}

// ---------- API ----------

std::uint32_t DiskKVStore::live_slots() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return static_cast<std::uint32_t>(index_.size());
}
std::size_t DiskKVStore::used_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return index_.size() * slot_pitch_;
}
std::size_t DiskKVStore::free_bytes() const noexcept {
    return static_cast<std::size_t>(max_slots_ - live_slots()) * slot_pitch_;
}

bool DiskKVStore::upsert_page(const DiskKVIdentity& id, std::span<const std::byte> bytes,
                             std::vector<EvictedPage>* evicted) {
    if (bytes.size() != opts_.slot_size || max_slots_ == 0) { return false; }
    const bool trace = store_trace();
    const auto t0 = std::chrono::steady_clock::now();
    if (trace) {
        disk_kv_logf('D', "l3-store", "upsert enter | id=%llu/%llu",
                     static_cast<unsigned long long>(id.lo), static_cast<unsigned long long>(id.hi));
    }
    std::uint32_t slot = 0;
    std::uint64_t stamp = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);

        const auto it = index_.find(id);
        if (it != index_.end()) {
            // Already restorable: refresh LRU in memory only. The on-disk
            // header timestamp goes stale, which only flattens the
            // post-restart LRU order (same tradeoff as touch_lru).
            lru_insert(it->second, bump_clock());
            return true;
        }

        if (!free_slots_.empty()) {
            slot = free_slots_.back();
            free_slots_.pop_back();
        } else {
            // Pool exhausted (store at capacity): refill it in one LRU pass so
            // this write and the following free_pool_target_-1 writes take
            // pre-made slots instead of each paying an inline eviction (and a
            // read/write interleave on the NVMe). Filling a fresh store never
            // enters here — it only runs once the store is genuinely full.
            // evict_one_lru keeps the eviction discipline: protected identities
            // and mid-read slots are skipped; no candidates at all is the same
            // EVICT-FAIL as before. free_pool_target_ == 0 restores the old
            // exactly-one-eviction-per-page path.
            const std::size_t before = free_slots_.size();
            while (free_slots_.empty() || free_slots_.size() < free_pool_target_) {
                auto victim = evict_one_lru();
                if (!victim.has_value()) { break; }
                if (evicted != nullptr) {
                    evicted->push_back(*victim);
                }
            }
            if (free_slots_.size() != before) { index_dirty_ = true; }
            if (!free_slots_.empty()) {
                const std::size_t refilled = free_slots_.size() - before;
                if (refilled > 1) {
                    disk_kv_logf('I', "l3-store",
                                 "free pool refill | evicted=%zu pool=%zu/%u",
                                 refilled, free_slots_.size(), max_slots_);
                }
            }
            // Occupancy watermark (user-directed): pool refill alone pins
            // occupancy just under capacity, so every write re-triggers this
            // branch. Crossing HIGH bulk-evicts down to LOW in the same
            // pass — one pure-RAM LRU sweep (sub-10ms even at 10k slots)
            // buys a deep pool for thousands of subsequent writes.
            if (high_wm_slots_ != 0 && index_.size() >= high_wm_slots_) {
                const std::size_t before_wm = free_slots_.size();
                const std::size_t occupancy = index_.size();
                while (index_.size() > low_wm_slots_) {
                    auto victim = evict_one_lru();
                    if (!victim.has_value()) { break; }
                    if (evicted != nullptr) { evicted->push_back(*victim); }
                }
                const std::size_t evicted_wm = free_slots_.size() - before_wm;
                if (evicted_wm > 0) {
                    index_dirty_ = true;
                    disk_kv_logf('I', "l3-store",
                                 "watermark evict | occupancy %zu->%zu evicted=%zu pool=%zu/%u",
                                 occupancy, index_.size(), evicted_wm,
                                 free_slots_.size(), max_slots_);
                }
            }
            if (free_slots_.empty()) {
                // Name WHY the store cannot make room: a saturated family whose
                // every slot is pinned (in-flight readers / pins) or protected
                // (live owner keys) cannot evict, so every new spill is dropped
                // (observed 2026-11-26: 1,367 state-image drops in one day, and
                // the saturated condition later fed a pressure-planning
                // inconsistency). Counts are cheap: a single walk of readers_.
                std::size_t pinned = 0;
                for (const std::uint32_t r : readers_) { if (r != 0) { pinned += 1; } }
                disk_kv_logf('E', "l3-store",
                             "upsert EVICT-FAIL no-victim | id=%llu/%llu | slots=%u live=%zu "
                             "free=0 pinned=%zu lru=%zu",
                             static_cast<unsigned long long>(id.lo),
                             static_cast<unsigned long long>(id.hi), max_slots_,
                             index_.size(), pinned, lru_.size());
                return false;
            }
            slot = free_slots_.back();
            free_slots_.pop_back();
        }
        stamp = bump_clock();
        // The recycled slot's stale header is invalidated below, in the
        // unlocked region (pwrite) — clearing it here would touch the mmap
        // under mu_ and fault-storm the store during bulk refills.
    }
    if (trace) {
        disk_kv_logf('D', "l3-store", "upsert stage-mu1 | id=%llu/%llu | took=%.3fs",
                     static_cast<unsigned long long>(id.lo), static_cast<unsigned long long>(id.hi),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    // ---- Unlocked region: the slot is off free_slots_ and absent from
    // index_, so no reader, probe or LRU evictor can observe or reclaim it.
    //
    // O_DIRECT composed write: header (48B, stamped) + payload + zero pad go
    // out as ONE sector-aligned transfer covering the whole slot region — a
    // torn (partially written) slot fails its header/payload CRC at the next
    // scan or load and is skipped, which preserves the old 3-phase
    // invalidate/payload/stamp torn-write protection. Payload writes bypass
    // the mmap (fault-storm history, see upsert comment above) and bypass the
    // cache manager (probe 2026-11-16: buffered mixed R+W collapsed writes to
    // 91 MB/s; NO_BUFFERING runs them at 1444 MB/s on the same NVMe).
    const std::uint32_t crc =
        static_cast<std::uint32_t>(crc32c(std::span<const std::byte>(bytes.data(),
                                                                    opts_.slot_size)));
    Header nh{};
    nh.magic     = Header::kMagic;
    nh.lo        = id.lo;
    nh.hi        = id.hi;
    nh.tag       = id.tag;
    nh.frontier  = id.frontier;
    nh.crc       = crc;
    nh.last_used = stamp;
    {
        AlignedBounce bounce(slot_pitch_);
        const std::int64_t region_off = static_cast<std::int64_t>(
            static_cast<std::size_t>(slot) * slot_pitch_);
        std::memcpy(bounce.ptr, &nh, sizeof(nh));
        std::memcpy(bounce.ptr + kSlotHeaderSize, bytes.data(), opts_.slot_size);
        std::memset(bounce.ptr + kSlotHeaderSize + opts_.slot_size, 0,
                    slot_pitch_ - kSlotHeaderSize - opts_.slot_size);
        std::size_t written = 0;
        while (written < slot_pitch_) {
            const ssize_t n = ::pwrite(fd_, bounce.ptr + written, slot_pitch_ - written,
                                       region_off + static_cast<std::int64_t>(written));
            if (n <= 0) {
                if (n < 0 && errno == EINTR) { continue; }
                disk_kv_logf('E', "l3-store", "upsert PWRITE-FAIL | errno=%d written=%zu/%zu | id=%llu/%llu",
                             errno, written, slot_pitch_,
                             static_cast<unsigned long long>(id.lo),
                             static_cast<unsigned long long>(id.hi));
                // The slot is off free_slots_ and absent from index_, so
                // returning it here loses nothing: the store is full-capacity
                // again instead of leaking one slot per I/O error.
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    release_slot(slot);
                }
                return false;
            }
            written += static_cast<std::size_t>(n);
        }
    }
    if (trace) {
        disk_kv_logf('D', "l3-store", "upsert stage-write | id=%llu/%llu | took=%.3fs",
                     static_cast<unsigned long long>(id.lo), static_cast<unsigned long long>(id.hi),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    if (trace) {
        disk_kv_logf('D', "l3-store", "upsert stage-mu2-enter | id=%llu/%llu | took=%.3fs",
                     static_cast<unsigned long long>(id.lo), static_cast<unsigned long long>(id.hi),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (trace) {
            disk_kv_logf('D', "l3-store", "upsert stage-mu2-got | id=%llu/%llu | took=%.3fs",
                         static_cast<unsigned long long>(id.lo), static_cast<unsigned long long>(id.hi),
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        if (index_.find(id) != index_.end()) {
            // Lost a race with another writer of the same id (both passed the
            // pre-check): the id is written; return our slot instead of
            // leaking it or double-linking. Our slot carries a valid stamped
            // page (content-addressed, identical to the winner's); it is
            // unreachable until reused, and reuse invalidates the header.
            free_slots_.push_back(slot);
            return true;
        }
        record_live(id, crc, slot, stamp);
        index_dirty_ = true;
    }
    // Preserve eager publication for direct users; batch workers opt in
    // (defer_index_updates). The flush writes the index OUTSIDE mu_.
    if (!opts_.defer_index_updates) { flush_index(); }
    if (trace) {
        disk_kv_logf('D', "l3-store", "upsert done | id=%llu/%llu | took=%.3fs",
                     static_cast<unsigned long long>(id.lo), static_cast<unsigned long long>(id.hi),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return true;
}

bool DiskKVStore::read_page(const DiskKVIdentity& id, std::span<std::byte> dst) {
    return read_page_result(id, dst) == DiskReadResult::Success;
}

DiskReadResult DiskKVStore::read_page_result(const DiskKVIdentity& id, std::span<std::byte> dst) {
    if (dst.size() != opts_.slot_size) { return DiskReadResult::BadSize; }
    // Test-only wedge injection (NINFER_TEST_STORE_IO_HANG_READS ×
    // NINFER_TEST_STORE_IO_HANG_S): hang the first N small (<8MB) reads so the
    // queue-side ticket deadline can be exercised deterministically — the 8 workers
    // wedge exactly like a hung volume, later tickets queue behind them, and the seed
    // must degrade to an honest recompute instead of wedging. Zero cost when unset.
    {
        static const std::int64_t hang_reads = [] {
            const char* s = std::getenv("NINFER_TEST_STORE_IO_HANG_READS");
            return s != nullptr ? std::atoll(s) : 0;
        }();
        static const std::chrono::seconds hang_s = [] {
            const char* s = std::getenv("NINFER_TEST_STORE_IO_HANG_S");
            return std::chrono::seconds(s != nullptr ? std::atoll(s) : 0);
        }();
        static std::atomic<std::int64_t> budget{hang_reads};
        if (hang_reads > 0 && hang_s.count() > 0 && dst.size() < (std::size_t{8} << 20)) {
            const std::int64_t taken = budget.fetch_sub(1, std::memory_order_relaxed);
            if (taken > 0) {
                disk_kv_logf('W', "l3-store",
                             "TEST IO HANG | sleeping %llds | budget was=%lld bytes=%zu",
                             static_cast<long long>(hang_s.count()), taken, dst.size());
                std::this_thread::sleep_for(hang_s);
            }
        }
    }
    std::size_t off = 0;
    std::uint32_t slot = 0;
    std::uint64_t expected_crc = 0;
    // Self-heal forensics: non-null when a data-level corrupt row was erased
    // during this read (WARN + index flush run outside mu_). A torn payload
    // under a valid header — the hard-kill-mid-spill shape the scan rebuild
    // then resurrects — is indexed-but-unreadable, and the restore stack
    // keeps it alive forever: the probe walks indexed rows regardless of
    // readability, and the spill skips identities that contains() reports as
    // restorable, so one bad row wedged its whole chain into an every-round
    // full recompute (observed 2026-11-21: a ~150K-token session recomputed
    // on every admission for hours — probe depth ~2900 pages, seed dead at
    // page 0 in 31-55ms each round). The failed read therefore DROPS the row
    // (the StateImage path already did this via drop_page; this heals every
    // reader). Unlike evict() the drop ignores identity protection — an
    // unreadable protected page protects nothing — and a concurrent second
    // reader merely delays the drop to its own exit. IOFailure is NOT
    // dropped: a pread error is volume-transient, and pages must survive a
    // reset storm for later rounds.
    const char* heal_mode = nullptr;
    DiskReadResult early = DiskReadResult::Pending;
    {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = index_.find(id);
        if (it == index_.end()) { early = DiskReadResult::Missing; }
        else {
            slot = it->second;
            if (slot >= readers_.size()) {
                index_.erase(id);            // impossible slot: drop the bogus mapping
                index_dirty_ = true;
                heal_mode = "badheader";
                early = DiskReadResult::BadHeader;
            } else {
                // Identity + CRC come from slot_ids_ (RAM), not the mmap header: a
                // header touch here faults per restore page when the cache is trimmed.
                // RAM and disk cannot disagree — the header is stamped via pwrite
                // before record_live publishes the slot, and reuse invalidates first.
                const auto mit = slot_ids_.find(slot);
                if (mit == slot_ids_.end()) {
                    index_.erase(id);        // unmapped row: drop the bogus mapping
                    index_dirty_ = true;
                    heal_mode = "badheader";
                    early = DiskReadResult::BadHeader;
                } else if (!(mit->second.id == id)) {
                    index_.erase(id);        // recycled-slot mismatch: drop the stale row
                    if (slot_ids_.erase(slot) > 0) { lru_erase(slot); release_slot(slot); }
                    index_dirty_ = true;
                    heal_mode = "badidentity";
                    early = DiskReadResult::BadIdentity;
                } else {
                    expected_crc = mit->second.crc;
                    off = page_off(slot);
                    ++readers_[slot];                    // pin: eviction must not recycle it
                    lru_insert(slot, bump_clock());      // in-memory LRU only (no mmap write)
                }
            }
        }
    }
    if (early != DiskReadResult::Pending) {
        if (heal_mode != nullptr) {
            disk_kv_logf('W', "l3-store",
                         "self-heal drop | lo=%llu hi=%llu frontier=%u slot=%u mode=%s",
                         static_cast<unsigned long long>(id.lo),
                         static_cast<unsigned long long>(id.hi),
                         id.frontier, slot, heal_mode);
            flush_index();
        }
        return early;
    }
    // Payload validation and copy happen OUTSIDE the store lock so concurrent
    // readers actually run in parallel (see readers_ in the header). Read via
    // pread, not the mmap: the store file is far larger than the VM's memory
    // and mmap reads fault-storm the same way writes do (see upsert_page).
    bool io_ok = true;
    const auto io_t0 = std::chrono::steady_clock::now();
    {
        // O_DIRECT slot read: one aligned transfer of the whole slot region
        // (header page + payload + pad), then the payload is copied out. The
        // raw payload offset (+48) and size are sector-misaligned by layout.
        AlignedBounce bounce(slot_pitch_);
        const std::int64_t region_off = static_cast<std::int64_t>(
            static_cast<std::size_t>(slot) * slot_pitch_);
        std::size_t got = 0;
        while (got < slot_pitch_) {
            const ssize_t n = ::pread(fd_, bounce.ptr + got, slot_pitch_ - got,
                                      region_off + static_cast<std::int64_t>(got));
            if (n <= 0) {
                if (n < 0 && errno == EINTR) { continue; }
                io_ok = false;
                break;
            }
            got += static_cast<std::size_t>(n);
        }
        if (io_ok) {
            std::memcpy(dst.data(), bounce.ptr + kSlotHeaderSize, opts_.slot_size);
        }
    }
    const auto io_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - io_t0).count();
    const bool crc_failed = io_ok && opts_.verify_crc &&
        crc32c(std::span<const std::byte>(dst.data(), opts_.slot_size)) != expected_crc;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto& pinned = readers_[slot];
        if (pinned) { --pinned; }
        if (crc_failed && readers_[slot] == 0) {
            // Last reader out drops the torn row (self-heal note above): the
            // next probe rejects at this frontier and the next spill rewrites
            // the identity instead of skipping it as "already restorable".
            index_.erase(id);
            if (slot_ids_.erase(slot) > 0) { lru_erase(slot); release_slot(slot); }
            index_dirty_ = true;
            heal_mode = "badcrc";
        } else if (io_ok) {
            stamp_slot_wall(slot);
        }
    }
    // Volume-health forensics: when a page read crawls (healthy: 1-10ms for
    // 1.5 MiB at QD8), re-read the SAME bytes from the SAME offset with a
    // fresh fd, bypassing the caller's concurrency. Normal raw latency with
    // the engine path stalled names our own lock/queue as the culprit;
    // equally slow raw names the volume stack. Logged at most once per slow
    // event, after the read - never blocks the path itself.
    if (io_ok && io_ms > 20000) {
        const int raw_fd = ::open(opts_.path.c_str(), O_RDONLY);
        if (raw_fd >= 0) {
            std::vector<std::byte> probe(dst.size());
            const auto raw_t0 = std::chrono::steady_clock::now();
            ssize_t rn = 0;
            while (rn >= 0 && rn < static_cast<ssize_t>(probe.size())) {
                const ssize_t n2 = ::pread(raw_fd, probe.data() + rn,
                                           probe.size() - static_cast<std::size_t>(rn),
                                           static_cast<std::int64_t>(off + rn));
                if (n2 <= 0) { if (n2 < 0 && errno == EINTR) { continue; } break; }
                rn += n2;
            }
            const auto raw_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - raw_t0).count();
            ::close(raw_fd);
            disk_kv_logf('W', "l3-store",
                         "slow page read | io=%lldms raw_same_offset=%lldms(%zd) | "
                         "raw_ok=engine-internal raw_slow=volume",
                         static_cast<long long>(io_ms),
                         static_cast<long long>(raw_ms), rn);
        }
    }
    if (heal_mode != nullptr) {
        disk_kv_logf('W', "l3-store",
                     "self-heal drop | lo=%llu hi=%llu frontier=%u slot=%u mode=%s",
                     static_cast<unsigned long long>(id.lo),
                     static_cast<unsigned long long>(id.hi),
                     id.frontier, slot, heal_mode);
        flush_index();
    }
    // A pread failure is an I/O problem (disk, mount, short file), not data
    // corruption: report it as its own class so triage does not chase CRC ghosts.
    if (!io_ok) { return DiskReadResult::IOFailure; }
    if (crc_failed) { return DiskReadResult::BadCRC; }
    return DiskReadResult::Success;
}

DiskKVStore::DebugCounts DiskKVStore::debug_counts() const {
    std::lock_guard<std::mutex> lock(mu_);
    DebugCounts out;
    out.max_slots = max_slots_;
    out.live      = index_.size();
    out.free_slots = free_slots_.size();
    out.lru       = lru_.size();
    for (const std::uint32_t r : readers_) { if (r != 0) { out.pinned += 1; } }
    if (auto keys = std::atomic_load(&protected_keys_)) { out.protected_n = keys->size(); }
    return out;
}

bool DiskKVStore::contains(const DiskKVIdentity& id) const {
    std::lock_guard<std::mutex> lock(mu_);
    return index_.find(id) != index_.end();
}

std::size_t DiskKVStore::touch_batch_lru(std::span<const DiskKVIdentity> ids,
                                         std::vector<std::size_t>& missing) {
    std::lock_guard<std::mutex> lock(mu_);
    std::size_t hits = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto it = index_.find(ids[i]);
        if (it == index_.end()) {
            missing.push_back(i);
            continue;
        }
        const std::uint32_t slot = it->second;
        lru_insert(slot, bump_clock());
        stamp_slot_wall(slot);
        ++hits;
    }
    return hits;
}

bool DiskKVStore::heal_drop(const DiskKVIdentity& id) {
    bool dirty = false;
    {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = index_.find(id);
        if (it == index_.end()) { return false; }
        const std::uint32_t slot = it->second;
        if (slot < readers_.size() && readers_[slot] != 0) { return false; }   // reader exits drop it
        index_.erase(it);
        if (slot_ids_.erase(slot) > 0) { lru_erase(slot); release_slot(slot); }
        index_dirty_ = true;
        dirty = true;
        disk_kv_logf('W', "l3-store",
                     "self-heal drop | lo=%llu hi=%llu frontier=%u slot=%u mode=queued-read",
                     static_cast<unsigned long long>(id.lo),
                     static_cast<unsigned long long>(id.hi),
                     id.frontier, slot);
    }
    if (dirty) { flush_index(); }
    return true;
}

void DiskKVStore::flush_index() {
    // Snapshot under mu_, file write OUTSIDE mu_ (serialized by index_io_mu_ across the
    // whole cycle so a slower writer can never overwrite a newer snapshot with an older
    // one). Holding mu_ across the index rewrite meant one hung fopen/rename on a wedged
    // volume froze every worker's next mu_ section — the entire store — for as long as
    // the volume stayed stuck. mu_ now only covers the ~1-3MB in-memory serialization.
    std::lock_guard<std::mutex> io(index_io_mu_);
    std::string blob;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!index_dirty_) { return; }
        serialize_index_unlocked(blob);
        index_dirty_ = false;
    }
    if (!write_index_blob(blob)) {
        std::lock_guard<std::mutex> lock(mu_);
        index_dirty_ = true;   // publish failed: retry on the next flush
    }
}

bool DiskKVStore::touch(const DiskKVIdentity& id) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = index_.find(id);
    if (it == index_.end()) { return false; }
    // The in-memory LRU map decides eviction; the on-disk header timestamp
    // goes stale (same tradeoff as touch_lru — no mmap write, no fault).
    lru_insert(it->second, bump_clock());
    stamp_slot_wall(it->second);
    return true;
}

bool DiskKVStore::touch_lru(const DiskKVIdentity& id) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = index_.find(id);
    if (it == index_.end()) { return false; }
    // In-memory only by design (see the header comment): no mmap header write
    // (each would cost one 4 KiB mapping fault — the sweep touches thousands
    // of pages per pass) and no index dirtying (nothing persistent changed).
    lru_insert(it->second, bump_clock());
    stamp_slot_wall(it->second);
    return true;
}

bool DiskKVStore::evict(const DiskKVIdentity& id) {
    bool dirty = false;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (protected_identity(id)) return false;
        const auto it = index_.find(id);
        if (it == index_.end()) { return false; }
        const std::uint32_t slot = it->second;
        if (slot < readers_.size() && readers_[slot] != 0) { return false; }   // mid-read
        index_.erase(it);
        slot_ids_.erase(slot);
        lru_erase(slot);
        release_slot(slot);
        index_dirty_ = true;
        dirty = true;
        // The stale on-disk header stays until the slot is reused; reuse
        // invalidates it via pwrite before any new payload lands. No mmap
        // write under mu_ (see invalidate_slot_header).
    }
    if (dirty) { flush_index(); }
    return true;
}

std::vector<DiskKVIdentity> DiskKVStore::evict_until_free(std::uint32_t free) {
    std::vector<DiskKVIdentity> gone;
    {
        std::lock_guard<std::mutex> lock(mu_);
        // live + free == capacity normally; requests above capacity saturate.
        while (free_slots_.size() < free && !index_.empty()) {
            auto v = evict_one_lru();
            if (!v.has_value()) { break; }
            gone.push_back(v->id);
        }
        if (!gone.empty()) { index_dirty_ = true; }
    }
    if (!gone.empty()) { flush_index(); }
    return gone;
}

void DiskKVStore::evict_identities(const std::vector<DiskKVIdentity>& ids) {
    // Bulk pair-eviction entry (DiskKVBridge::evict_pairs): mirror of evict()
    // with ONE index flush at the end instead of one per page — a churn burst
    // hands over hundreds of evicted main pages whose backend twins must go
    // with them. Skips protected and mid-read pages exactly like evict().
    bool dirty = false;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto& id : ids) {
            if (protected_identity(id)) { continue; }
            const auto it = index_.find(id);
            if (it == index_.end()) { continue; }
            const std::uint32_t slot = it->second;
            if (slot < readers_.size() && readers_[slot] != 0) { continue; }
            index_.erase(it);
            slot_ids_.erase(slot);
            lru_erase(slot);
            release_slot(slot);
            dirty = true;
        }
        if (dirty) { index_dirty_ = true; }
    }
    if (dirty) { flush_index(); }
}

std::vector<DiskKVIdentity> DiskKVStore::live_identities() const {
    // Short-TTL cache (see the member comment): the admission probe hammers
    // this while a transaction stalls, and each full index copy under mu_
    // starved the bridge workers' mu2 sections.
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(mu_);
    if (now - live_cache_at_ < std::chrono::milliseconds(250)) { return live_cache_; }
    std::vector<DiskKVIdentity> out;
    out.reserve(index_.size());
    for (const auto& [id, s] : index_) { (void)s; out.push_back(id); }
    live_cache_ = out;
    live_cache_at_ = now;
    return out;
}

std::vector<std::uint32_t> DiskKVStore::live_slot_list() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::uint32_t> out;
    out.reserve(index_.size());
    for (const auto& [id, s] : index_) { out.push_back(s); }
    return out;
}

} // namespace ninfer
