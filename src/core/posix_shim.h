// Windows portability shim for the small POSIX surface NInfer actually uses.
// Included only by translation units that need it, guarded by _WIN32; the
// Linux build never sees any of this. Goal: a native-Windows engine binary
// that eliminates the WSL2 GPU-PV channel (the source of CUDA 999 crashes).
//
// Every shim keeps the EXACT POSIX name and signature so Linux call sites
// compile unchanged. pread/pwrite are positioned I/O that never moves the
// shared file pointer (OVERLAPPED on the fd's HANDLE). mmap/munmap support
// PROT_READ|PROT_WRITE MAP_SHARED via MapViewOfFile; a static registry pairs
// views with their mapping handles for munmap.
#pragma once

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>   // FSCTL_SET_SPARSE (windows.h LEAN_AND_MEAN excludes it)

// Probe-proven (2026-11-14, offt_probe): this SDK typedefs off_t as 32-bit
// long even under _WIN64 (sizeof==4, max 2147483647). Project file offsets are
// 64-bit (16.3 GiB artifact tensors, 88 GiB L3 store), so the shim signatures
// below take std::int64_t explicitly instead of off_t — a per-TU off_t
// redefinition would split ODR across headers that see different widths.
// Callers must hold offsets in std::int64_t (or 64-bit off_t platforms keep
// compiling unchanged since int64_t == off_t there).
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cerrno>
#include <mutex>
#include <unordered_map>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <share.h>

using ssize_t = __int64;
#ifndef STDERR_FILENO
#define STDERR_FILENO 2
#endif
using mode_t  = int;

#ifndef O_BINARY
#define O_BINARY _O_BINARY
#endif
// POSIX mmap flags consumed by the store (semantics fixed by the shim).
#ifndef PROT_READ
#define PROT_READ  0x1
#endif
#ifndef PROT_WRITE
#define PROT_WRITE 0x2
#endif
#ifndef MAP_SHARED
#define MAP_SHARED 0x01
#endif
#ifndef MAP_FAILED
#define MAP_FAILED reinterpret_cast<void*>(-1)
#endif
// The artifact reader's MAP_PRIVATE read-only mapping has no CRT equivalent;
// the shim mmap serves the mapping.
#ifndef MAP_PRIVATE
#define MAP_PRIVATE 0x02
#endif
#ifndef O_RDONLY
#define O_RDONLY _O_RDONLY
#endif
#ifndef O_WRONLY
#define O_WRONLY _O_WRONLY
#endif
#ifndef O_RDWR
#define O_RDWR _O_RDWR
#endif
#ifndef O_CREAT
#define O_CREAT _O_CREAT
#endif
#ifndef O_TRUNC
#define O_TRUNC _O_TRUNC
#endif
#ifndef O_APPEND
#define O_APPEND _O_APPEND
#endif
// POSIX close-on-exec maps to the CRT no-inherit flag on Windows.
#ifndef O_CLOEXEC
#define O_CLOEXEC _O_NOINHERIT
#endif

// Shim-private O_DIRECT: routed to CreateFileW with
// FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED.
// Both flags are load-bearing on Windows:
//   - FILE_FLAG_NO_BUFFERING bypasses Cache Manager lock serialization
//     (probe 2026-11-16: mixed 1.18MB R+W buffered 91 MB/s vs unbuffered 1444 MB/s).
//   - FILE_FLAG_OVERLAPPED prevents ntoskrnl from serializing concurrent ReadFile/
//     WriteFile calls on FileObject->Lock (without it, 11 reader threads run at QD1).
#ifndef O_DIRECT
#define O_DIRECT 0x01000000
#endif

namespace ninfer_win32_detail {

inline std::atomic<std::uint8_t>& overlapped_flag(int fd) noexcept {
    static std::array<std::atomic<std::uint8_t>, 4096> flags{};
    static std::atomic<std::uint8_t> overflow{0};
    if (fd >= 0 && static_cast<std::size_t>(fd) < flags.size()) {
        return flags[static_cast<std::size_t>(fd)];
    }
    return overflow;
}

inline HANDLE thread_io_event() noexcept {
    struct Holder {
        HANDLE h = nullptr;
        Holder() noexcept { h = ::CreateEventW(nullptr, TRUE, FALSE, nullptr); }
        ~Holder() noexcept { if (h != nullptr) { ::CloseHandle(h); } }
    };
    static thread_local Holder holder;
    return holder.h;
}

struct MmapRegistry {
    std::mutex mu;
    std::unordered_map<const void*, HANDLE> map;
};
inline MmapRegistry& mmap_registry() {
    static MmapRegistry reg;
    return reg;
}

} // namespace ninfer_win32_detail

inline int open(const char* path, int flags, ...) {
    int mode = _S_IREAD | _S_IWRITE;
    va_list ap;
    va_start(ap, flags);
    mode = va_arg(ap, int);
    va_end(ap);
    if (flags & O_DIRECT) {
        const int base = flags & ~(O_DIRECT | O_CREAT | O_TRUNC | O_EXCL | O_APPEND);
        DWORD access = GENERIC_READ;
        if (base & O_RDWR) { access = GENERIC_READ | GENERIC_WRITE; }
        else if (base & O_WRONLY) { access = GENERIC_WRITE; }
        DWORD disp = OPEN_EXISTING;
        if (flags & O_CREAT) { disp = (flags & O_EXCL) ? CREATE_NEW : OPEN_ALWAYS; }
        else if (flags & O_TRUNC) { disp = TRUNCATE_EXISTING; }
        int wn = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
        if (wn <= 0) { errno = EINVAL; return -1; }
        std::wstring wp(static_cast<std::size_t>(wn - 1), wchar_t(0));
        MultiByteToWideChar(CP_UTF8, 0, path, -1, wp.data(), wn - 1);
        HANDLE h = CreateFileW(wp.c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               nullptr, disp,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            const DWORD e = GetLastError();
            errno = (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) ? ENOENT
                    : (e == ERROR_ACCESS_DENIED) ? EACCES
                    : (e == ERROR_INVALID_PARAMETER) ? EINVAL : EIO;
            return -1;
        }
        const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), 0);
        if (fd < 0) { CloseHandle(h); errno = EMFILE; return -1; }
        ninfer_win32_detail::overlapped_flag(fd).store(1, std::memory_order_release);
        return fd;
    }
    const int fd = ::_open(path, flags | _O_BINARY, mode);
    if (fd >= 0) {
        ninfer_win32_detail::overlapped_flag(fd).store(0, std::memory_order_release);
    }
    return fd;
}
inline int close(int fd) {
    ninfer_win32_detail::overlapped_flag(fd).store(0, std::memory_order_release);
    return ::_close(fd);
}
inline int unlink(const char* path) { return ::_unlink(path); }
inline int fsync(int fd) { return ::_commit(fd); }
inline int ftruncate(int fd, std::int64_t length) {
    // _chsize_s/SetEndOfFile extends with REAL zeroed allocation on Windows
    // (an 88 GiB L3 store consumed ~97 GiB of C: immediately). Marking the
    // file sparse first keeps Linux ftruncate semantics: blocks are committed
    // only where pages actually land. No-op on files the FS won't sparsify.
    const HANDLE h = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    const bool overlapped =
        ninfer_win32_detail::overlapped_flag(fd).load(std::memory_order_acquire) != 0;
    if (h != INVALID_HANDLE_VALUE) {
        DWORD dummy = 0;
        if (overlapped) {
            OVERLAPPED ov{};
            ov.hEvent = ninfer_win32_detail::thread_io_event();
            if (ov.hEvent != nullptr) { ::ResetEvent(ov.hEvent); }
            if (!::DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &dummy, &ov) &&
                ::GetLastError() == ERROR_IO_PENDING) {
                (void)::GetOverlappedResult(h, &ov, &dummy, TRUE);
            }
            LARGE_INTEGER li{};
            li.QuadPart = length;
            if (!::SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !::SetEndOfFile(h)) {
                errno = EIO;
                return -1;
            }
            return 0;
        }
        (void)::DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &dummy, nullptr);
    }
    return ::_chsize_s(fd, length);
}

inline ssize_t pread(int fd, void* dst, size_t bytes, std::int64_t off) {
    if (bytes == 0) { return 0; }
    HANDLE h = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    const bool overlapped =
        ninfer_win32_detail::overlapped_flag(fd).load(std::memory_order_acquire) != 0;
    HANDLE ev = overlapped ? ninfer_win32_detail::thread_io_event() : nullptr;
    size_t done = 0;
    while (done < bytes) {
        const unsigned long long abs = static_cast<unsigned long long>(off) + done;
        const DWORD chunk = static_cast<DWORD>((bytes - done) > 0x40000000ULL
                                                   ? 0x40000000ULL : (bytes - done));
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(abs & 0xFFFFFFFFu);
        ov.OffsetHigh = static_cast<DWORD>(abs >> 32);
        if (overlapped) {
            if (ev == nullptr) { errno = EIO; return done > 0 ? static_cast<ssize_t>(done) : -1; }
            ::ResetEvent(ev);
            ov.hEvent = ev;
        }
        DWORD got = 0;
        if (!::ReadFile(h, static_cast<char*>(dst) + done, chunk, &got, &ov)) {
            const DWORD err = ::GetLastError();
            if (overlapped && err == ERROR_IO_PENDING) {
                if (!::GetOverlappedResult(h, &ov, &got, TRUE)) {
                    const DWORD oerr = ::GetLastError();
                    if (oerr == ERROR_HANDLE_EOF) { break; }
                    errno = EIO;
                    return done > 0 ? static_cast<ssize_t>(done) : -1;
                }
            } else if (err == ERROR_HANDLE_EOF) {
                break;
            } else {
                errno = EIO;
                return done > 0 ? static_cast<ssize_t>(done) : -1;
            }
        }
        if (got == 0) { break; }   // EOF
        done += got;
    }
    return static_cast<ssize_t>(done);
}

inline ssize_t pwrite(int fd, const void* src, size_t bytes, std::int64_t off) {
    if (bytes == 0) { return 0; }
    HANDLE h = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    const bool overlapped =
        ninfer_win32_detail::overlapped_flag(fd).load(std::memory_order_acquire) != 0;
    HANDLE ev = overlapped ? ninfer_win32_detail::thread_io_event() : nullptr;
    size_t done = 0;
    while (done < bytes) {
        const unsigned long long abs = static_cast<unsigned long long>(off) + done;
        const DWORD chunk = static_cast<DWORD>((bytes - done) > 0x40000000ULL
                                                   ? 0x40000000ULL : (bytes - done));
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(abs & 0xFFFFFFFFu);
        ov.OffsetHigh = static_cast<DWORD>(abs >> 32);
        if (overlapped) {
            if (ev == nullptr) { errno = EIO; return done > 0 ? static_cast<ssize_t>(done) : -1; }
            ::ResetEvent(ev);
            ov.hEvent = ev;
        }
        DWORD put = 0;
        if (!::WriteFile(h, static_cast<const char*>(src) + done, chunk, &put, &ov)) {
            const DWORD err = ::GetLastError();
            if (overlapped && err == ERROR_IO_PENDING) {
                if (!::GetOverlappedResult(h, &ov, &put, TRUE)) {
                    errno = EIO;
                    return done > 0 ? static_cast<ssize_t>(done) : -1;
                }
            } else {
                errno = EIO;
                return done > 0 ? static_cast<ssize_t>(done) : -1;
            }
        }
        done += put;
    }
    return static_cast<ssize_t>(done);
}

// mmap via MapViewOfFile. Read-only mappings (the artifact reader maps an
// O_RDONLY handle PROT_READ|MAP_PRIVATE) use PAGE_READONLY/FILE_MAP_READ,
// which work on any read-capable handle; PROT_WRITE upgrades to
// PAGE_READWRITE/FILE_MAP_ALL_ACCESS, which require a write-capable handle —
// same constraint as POSIX. Failures return MAP_FAILED per the POSIX contract
// so callers' `== MAP_FAILED` checks actually fire.
inline void* mmap(void* addr, size_t length, int prot, int flags, int fd, std::int64_t off) {
    (void)addr;
    (void)flags;
    if (length == 0) { errno = EINVAL; return MAP_FAILED; }
    HANDLE h = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return MAP_FAILED; }
    const bool writable = (prot & PROT_WRITE) != 0;
    const HANDLE mapping = ::CreateFileMappingW(
        h, nullptr, writable ? PAGE_READWRITE : PAGE_READONLY,
        static_cast<DWORD>(static_cast<unsigned long long>(length) >> 32),
        static_cast<DWORD>(length & 0xFFFFFFFFu), nullptr);
    if (mapping == nullptr) { errno = EIO; return MAP_FAILED; }
    const void* view = ::MapViewOfFile(mapping,
                                       writable ? FILE_MAP_ALL_ACCESS : FILE_MAP_READ,
                                       static_cast<DWORD>(static_cast<unsigned long long>(off) >> 32),
                                       static_cast<DWORD>(static_cast<unsigned long long>(off) & 0xFFFFFFFFu),
                                       0);
    if (view == nullptr) { ::CloseHandle(mapping); errno = EIO; return MAP_FAILED; }
    auto& reg = ninfer_win32_detail::mmap_registry();
    { std::lock_guard<std::mutex> lock(reg.mu); reg.map[view] = mapping; }
    return const_cast<void*>(view);
}

inline int munmap(void* view, size_t length) {
    (void)length;
    if (view == nullptr) { errno = EINVAL; return -1; }
    auto& reg = ninfer_win32_detail::mmap_registry();
    HANDLE mapping = nullptr;
    { std::lock_guard<std::mutex> lock(reg.mu);
      const auto it = reg.map.find(view);
      if (it != reg.map.end()) { mapping = it->second; reg.map.erase(it); } }
    if (view != nullptr && !::UnmapViewOfFile(view)) { return -1; }
    if (mapping != nullptr) { ::CloseHandle(mapping); }
    return 0;
}

inline ssize_t write(int fd, const void* buf, size_t bytes) {
    HANDLE h = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    DWORD put = 0;
    if (!::WriteFile(h, buf, static_cast<DWORD>(bytes), &put, nullptr)) { errno = EIO; return -1; }
    return static_cast<ssize_t>(put);
}
inline ssize_t read(int fd, void* buf, size_t bytes) {
    HANDLE h = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    DWORD got = 0;
    if (!::ReadFile(h, buf, static_cast<DWORD>(bytes), &got, nullptr)) { errno = EIO; return -1; }
    return static_cast<ssize_t>(got);
}
inline void sched_yield() { ::SwitchToThread(); }

// fstat/stat 64-bit: MSVC default fstat returns 32-bit st_size which
// overflows for the 16.3 GiB model file (EOVERFLOW → "value too large").
// Map to _fstat64/_stat64 which use 64-bit sizes.
#include <sys/stat.h>
inline int fstat(int fd, struct _stat64* buf) { return ::_fstat64(fd, buf); }
inline int stat(const char* path, struct _stat64* buf) { return ::_stat64(path, buf); }

// localtime_r: MSVC localtime_s reorders arguments.
inline tm* localtime_r(const time_t* clock, tm* result) {
    return ::localtime_s(result, clock) == 0 ? result : nullptr;
}

// gettimeofday: wall clock microseconds since epoch.
struct ninfer_win32_posix_timeval { long tv_sec; long tv_usec; };
inline int gettimeofday(ninfer_win32_posix_timeval* tv, void* /*tz*/) {
    if (tv == nullptr) { errno = EINVAL; return -1; }
    FILETIME ft{};
    ::GetSystemTimeAsFileTime(&ft);
    const unsigned long long ft64 =
        (static_cast<unsigned long long>(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
    // FILETIME: 100ns since 1601-01-01; POSIX: us since 1970-01-01.
    const unsigned long long us = (ft64 - 116444736000000000ULL) / 10ULL;
    tv->tv_sec  = static_cast<long>(us / 1000000ULL);
    tv->tv_usec = static_cast<long>(us % 1000000ULL);
    return 0;
}

#endif // _WIN32
