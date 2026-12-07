#include "core/io/file.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <utility>

#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ninfer::io {
namespace {

[[noreturn]] void fail(const std::filesystem::path& path, const char* operation,
                       int error = errno) {
    throw std::system_error(error, std::generic_category(), path.string() + ": " + operation);
}

#ifdef _WIN32
using FileOffset = std::int64_t;
constexpr auto kMaxRead = std::numeric_limits<DWORD>::max();

[[noreturn]] void fail_windows(const std::filesystem::path& path, const char* operation,
                               DWORD error = GetLastError()) {
    throw std::system_error(error, std::system_category(), path.string() + ": " + operation);
}

void close_file(int descriptor) { _close(descriptor); }

std::size_t read_at(FileView file, const std::filesystem::path& path, std::uint64_t offset,
                    std::span<std::byte> destination) {
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(file.descriptor));
    OVERLAPPED request{};
    request.Offset = static_cast<DWORD>(offset);
    request.OffsetHigh = static_cast<DWORD>(offset >> 32);
    const std::unique_ptr<void, decltype(&CloseHandle)> event(
        CreateEventW(nullptr, TRUE, FALSE, nullptr), &CloseHandle);
    if (!event) fail_windows(path, "create read event");
    request.hEvent = event.get();
    DWORD count = 0;
    if (ReadFile(handle, destination.data(), static_cast<DWORD>(destination.size()), &count,
                 &request))
        return count;
    auto error = GetLastError();
    if (error == ERROR_IO_PENDING) {
        if (GetOverlappedResult(handle, &request, &count, TRUE)) return count;
        error = GetLastError();
    }
    if (error == ERROR_HANDLE_EOF) return 0;
    fail_windows(path, "ReadFile", error);
}
#else
using FileOffset = off_t;
constexpr auto kMaxRead = std::numeric_limits<ssize_t>::max();

void close_file(int descriptor) { ::close(descriptor); }

std::size_t read_at(FileView file, const std::filesystem::path& path, std::uint64_t offset,
                    std::span<std::byte> destination) {
    ssize_t count;
    do {
        count = ::pread(file.descriptor, destination.data(), destination.size(),
                        static_cast<FileOffset>(offset));
    } while (count < 0 && errno == EINTR);
    if (count < 0) fail(path, "pread");
    return static_cast<std::size_t>(count);
}
#endif

void validate_position(std::uint64_t value) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<FileOffset>::max()))
        throw std::invalid_argument("file offset exceeds signed file position range");
}

} // namespace

ReadOnlyFile::ReadOnlyFile(const std::filesystem::path& path, ReadMode mode) : path_(path) {
    if (mode != ReadMode::Buffered && mode != ReadMode::Direct)
        throw std::invalid_argument("invalid file read mode");
#ifdef _WIN32
    const auto flags = FILE_FLAG_OVERLAPPED |
                       (mode == ReadMode::Direct ? FILE_FLAG_NO_BUFFERING : 0);
    const auto handle = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                    OPEN_EXISTING, flags, nullptr);
    if (handle == INVALID_HANDLE_VALUE) fail_windows(path, "CreateFileW");
    view_.descriptor = _open_osfhandle(reinterpret_cast<std::intptr_t>(handle), _O_BINARY);
    if (view_.descriptor < 0) {
        const auto error = errno;
        CloseHandle(handle);
        fail(path, "_open_osfhandle", error);
    }
#else
    view_.descriptor =
        ::open(path.c_str(), O_RDONLY | O_CLOEXEC | (mode == ReadMode::Direct ? O_DIRECT : 0));
    if (view_.descriptor < 0) fail(path, "open");
#endif
    view_.mode = mode;
    try {
#ifdef _WIN32
        LARGE_INTEGER size{};
        if (GetFileType(handle) != FILE_TYPE_DISK)
            fail(path, "expected regular file", EINVAL);
        if (!GetFileSizeEx(handle, &size)) fail_windows(path, "GetFileSizeEx");
        view_.bytes = static_cast<std::uint64_t>(size.QuadPart);
        if (mode == ReadMode::Direct) {
            FILE_ALIGNMENT_INFO alignment{};
            FILE_STORAGE_INFO storage{};
            if (!GetFileInformationByHandleEx(handle, FileAlignmentInfo, &alignment,
                                               sizeof(alignment)) ||
                !GetFileInformationByHandleEx(handle, FileStorageInfo, &storage, sizeof(storage)))
                fail_windows(path, "query direct I/O alignment");
            view_.memory_alignment = static_cast<std::size_t>(alignment.AlignmentRequirement) + 1;
            view_.offset_alignment = storage.LogicalBytesPerSector;
            if (!std::has_single_bit(view_.memory_alignment) ||
                !std::has_single_bit(view_.offset_alignment))
                fail(path, "unsupported direct I/O alignment", EINVAL);
        }
#else
        struct stat status {};

        if (::fstat(view_.descriptor, &status)) fail(path, "fstat");
        if (status.st_size < 0 || !S_ISREG(status.st_mode))
            fail(path, "expected regular file", EINVAL);
        view_.bytes = static_cast<std::uint64_t>(status.st_size);
        if (mode == ReadMode::Direct) {
            struct statx alignment {};

            const bool reported = ::statx(view_.descriptor, "", AT_EMPTY_PATH | AT_STATX_DONT_SYNC,
                                          STATX_DIOALIGN, &alignment) == 0 &&
                                  (alignment.stx_mask & STATX_DIOALIGN);
            view_.memory_alignment = reported ? alignment.stx_dio_mem_align : 4096;
            view_.offset_alignment = reported ? alignment.stx_dio_offset_align : 4096;
            if (!std::has_single_bit(view_.memory_alignment) ||
                !std::has_single_bit(view_.offset_alignment))
                fail(path, "unsupported direct I/O alignment", EOPNOTSUPP);
            if (!reported && view_.bytes) {
                // Local filesystems without DIOALIGN use the engine's 4 KiB read unit.
                std::unique_ptr<void, decltype(&std::free)> probe(std::aligned_alloc(4096, 4096),
                                                                  &std::free);
                if (!probe) throw std::bad_alloc();
                (void)read_direct(0, {static_cast<std::byte*>(probe.get()), 4096});
            }
        }
#endif
    } catch (...) {
        close_file(view_.descriptor);
        view_.descriptor = -1;
        throw;
    }
}

ReadOnlyFile::~ReadOnlyFile() {
    if (view_.descriptor >= 0) close_file(view_.descriptor);
}

ReadOnlyFile::ReadOnlyFile(ReadOnlyFile&& other) noexcept
    : path_(std::move(other.path_)), view_(std::exchange(other.view_, {})) {}

ReadOnlyFile& ReadOnlyFile::operator=(ReadOnlyFile&& other) noexcept {
    if (this != &other) {
        if (view_.descriptor >= 0) close_file(view_.descriptor);
        path_ = std::move(other.path_);
        view_ = std::exchange(other.view_, {});
    }
    return *this;
}

void ReadOnlyFile::read_exact(std::uint64_t offset, std::span<std::byte> destination) const {
    if (view_.mode != ReadMode::Buffered || view_.descriptor < 0)
        throw std::invalid_argument("read_exact requires a buffered file");
    if (offset > view_.bytes || destination.size() > view_.bytes - offset)
        fail(path_, "read exceeds file length", ENODATA);
    while (!destination.empty()) {
        const auto count = std::min<std::size_t>(destination.size(), 64ULL * 1024 * 1024);
        validate_position(offset);
        const auto n = read_at(view_, path_, offset, destination.first(count));
        if (!n) fail(path_, "unexpected EOF", ENODATA);
        offset += static_cast<std::uint64_t>(n);
        destination = destination.subspan(static_cast<std::size_t>(n));
    }
}

void validate_direct_read(FileView file, std::uint64_t offset, std::span<std::byte> destination) {
    if (file.descriptor < 0 || file.mode != ReadMode::Direct ||
        !std::has_single_bit(file.memory_alignment) ||
        !std::has_single_bit(file.offset_alignment) || offset % file.offset_alignment ||
        destination.size() % file.offset_alignment ||
        (!destination.empty() &&
         (!destination.data() ||
          reinterpret_cast<std::uintptr_t>(destination.data()) % file.memory_alignment)) ||
        destination.size() > static_cast<std::size_t>(kMaxRead))
        throw std::invalid_argument("invalid direct read range or alignment");
    validate_position(offset);
}

std::size_t ReadOnlyFile::read_direct(std::uint64_t offset,
                                      std::span<std::byte> destination) const {
    validate_direct_read(view_, offset, destination);
    if (destination.empty()) return 0;
    return read_at(view_, path_, offset, destination);
}

#ifdef _WIN32
std::size_t read_direct(FileView file, std::uint64_t offset, std::span<std::byte> destination) {
    validate_direct_read(file, offset, destination);
    if (destination.empty()) return 0;
    return read_at(file, {}, offset, destination);
}
#endif

DirectReadWindow direct_read_window(FileView file, std::uint64_t offset, std::size_t bytes) {
    if (file.descriptor < 0 || file.mode != ReadMode::Direct || !bytes ||
        !std::has_single_bit(file.offset_alignment) || offset > file.bytes ||
        bytes > file.bytes - offset)
        throw std::invalid_argument("invalid direct read window");
    const auto alignment = file.offset_alignment;
    const auto prefix    = offset % alignment;
    if (bytes > std::numeric_limits<std::size_t>::max() - prefix - (alignment - 1))
        throw std::overflow_error("direct read window size overflow");
    const auto required = bytes + prefix;
    const auto count    = (required + alignment - 1) / alignment * alignment;
    validate_position(offset - prefix);
    return {offset - prefix, count, prefix, required};
}

} // namespace ninfer::io
