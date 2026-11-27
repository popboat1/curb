#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include "curb/core/compact_event.hpp"

#if defined(__unix__) || defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#else
#include <windows.h>
#endif

namespace curb {

// memory-mapped binary feed streaming 64-byte little-endian CompactMarketEvent records
class BinaryMmapFeed {
private:
    std::string path_;
    size_t file_size_{0};
    size_t total_events_{0};
    size_t cursor_{0};
    bool has_header_{false};
    const std::byte* data_bytes_{nullptr};
    // separate caches keep next() and peek() pointers valid until the next call of that method
    CompactMarketEvent cached_next_{};
    mutable CompactMarketEvent cached_peek_{};

#if defined(__unix__) || defined(__APPLE__) || defined(__linux__)
    int fd_{-1};
    void* raw_mmap_{nullptr};
#else
    HANDLE file_handle_{INVALID_HANDLE_VALUE};
    HANDLE mapping_handle_{NULL};
    void* raw_mmap_{nullptr};
#endif

    void cleanup() noexcept {
#if defined(__unix__) || defined(__APPLE__) || defined(__linux__)
        if (raw_mmap_ != nullptr && raw_mmap_ != MAP_FAILED) {
            munmap(raw_mmap_, file_size_);
        }
        raw_mmap_ = nullptr;
        if (fd_ >= 0) {
            close(fd_);
            fd_ = -1;
        }
#else
        if (raw_mmap_) {
            UnmapViewOfFile(raw_mmap_);
            raw_mmap_ = nullptr;
        }
        if (mapping_handle_) {
            CloseHandle(mapping_handle_);
            mapping_handle_ = NULL;
        }
        if (file_handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_handle_);
            file_handle_ = INVALID_HANDLE_VALUE;
        }
#endif
        data_bytes_ = nullptr;
        file_size_ = 0;
        total_events_ = 0;
        cursor_ = 0;
        has_header_ = false;
    }

    void parse_mapped_buffer(const std::string& path) {
        if (reinterpret_cast<std::uintptr_t>(raw_mmap_) % alignof(CompactMarketEvent) != 0) {
            cleanup();
            throw std::runtime_error("BinaryMmapFeed: mmap base address misaligned for 64-byte records: " + path);
        }

        const auto* base = static_cast<const std::byte*>(raw_mmap_);
        has_header_ = false;
        size_t payload_offset = 0;

        if (file_size_ >= sizeof(CompactFileHeader)) {
            CompactFileHeader hdr{};
            std::memcpy(&hdr, base, sizeof(CompactFileHeader));
            if (hdr.has_valid_magic()) {
                if (hdr.version != CompactFileHeader::kVersion) {
                    cleanup();
                    throw std::runtime_error("BinaryMmapFeed: unsupported header version in: " + path);
                }
                if (hdr.endian != CompactFileHeader::kLittleEndian) {
                    cleanup();
                    throw std::runtime_error("BinaryMmapFeed: unsupported non-little-endian file: " + path);
                }
                if (hdr.record_size != sizeof(CompactMarketEvent)) {
                    cleanup();
                    throw std::runtime_error("BinaryMmapFeed: unexpected record size in header: " + path);
                }
                size_t remaining = file_size_ - sizeof(CompactFileHeader);
                if (remaining != static_cast<size_t>(hdr.event_count) * sizeof(CompactMarketEvent)) {
                    cleanup();
                    throw std::runtime_error("BinaryMmapFeed: header event_count mismatch in: " + path);
                }
                has_header_ = true;
                payload_offset = sizeof(CompactFileHeader);
                total_events_ = static_cast<size_t>(hdr.event_count);
                data_bytes_ = base + payload_offset;
                return;
            }
        }

        if (file_size_ % sizeof(CompactMarketEvent) != 0) {
            cleanup();
            throw std::runtime_error(
                "BinaryMmapFeed: file size (" + std::to_string(file_size_) +
                ") is not a multiple of CompactMarketEvent size (" +
                std::to_string(sizeof(CompactMarketEvent)) + ")");
        }

        total_events_ = file_size_ / sizeof(CompactMarketEvent);
        data_bytes_ = base;
    }

    void map_file(const std::string& path) {
        path_ = path;

#if defined(__unix__) || defined(__APPLE__) || defined(__linux__)
        fd_ = open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("BinaryMmapFeed: cannot open file: " + path);
        }

        struct stat sb{};
        if (fstat(fd_, &sb) < 0) {
            cleanup();
            throw std::runtime_error("BinaryMmapFeed: cannot stat file: " + path);
        }
        if (!S_ISREG(sb.st_mode)) {
            cleanup();
            throw std::runtime_error("BinaryMmapFeed: path is not a regular file: " + path);
        }
        if (sb.st_size < 0) {
            cleanup();
            throw std::runtime_error("BinaryMmapFeed: negative file size: " + path);
        }

        file_size_ = static_cast<size_t>(sb.st_size);
        if (file_size_ == 0) {
            close(fd_);
            fd_ = -1;
            total_events_ = 0;
            data_bytes_ = nullptr;
            return;
        }

        void* mapped = mmap(nullptr, file_size_, PROT_READ, MAP_SHARED, fd_, 0);
        // close fd immediately; linux retains the mapping until munmap
        close(fd_);
        fd_ = -1;

        if (mapped == MAP_FAILED) {
            raw_mmap_ = nullptr;
            cleanup();
            throw std::runtime_error("BinaryMmapFeed: mmap failed for: " + path);
        }
        raw_mmap_ = mapped;

#if defined(MADV_SEQUENTIAL) && defined(MADV_WILLNEED)
        madvise(raw_mmap_, file_size_, MADV_SEQUENTIAL | MADV_WILLNEED);
#endif
        parse_mapped_buffer(path);
#else
        file_handle_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
        if (file_handle_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("BinaryMmapFeed: cannot open file: " + path);
        }

        LARGE_INTEGER size;
        if (!GetFileSizeEx(file_handle_, &size)) {
            cleanup();
            throw std::runtime_error("BinaryMmapFeed: cannot get file size: " + path);
        }

        file_size_ = static_cast<size_t>(size.QuadPart);
        if (file_size_ == 0) {
            CloseHandle(file_handle_);
            file_handle_ = INVALID_HANDLE_VALUE;
            total_events_ = 0;
            data_bytes_ = nullptr;
            return;
        }

        mapping_handle_ = CreateFileMappingA(file_handle_, NULL, PAGE_READONLY, 0, 0, NULL);
        if (!mapping_handle_) {
            cleanup();
            throw std::runtime_error("BinaryMmapFeed: CreateFileMapping failed for: " + path);
        }

        raw_mmap_ = MapViewOfFile(mapping_handle_, FILE_MAP_READ, 0, 0, 0);
        if (!raw_mmap_) {
            cleanup();
            throw std::runtime_error("BinaryMmapFeed: MapViewOfFile failed for: " + path);
        }

        parse_mapped_buffer(path);
#endif
    }

public:
    explicit BinaryMmapFeed(const std::string& path) {
        map_file(path);
    }

    ~BinaryMmapFeed() {
        cleanup();
    }

    BinaryMmapFeed(const BinaryMmapFeed&) = delete;
    BinaryMmapFeed& operator=(const BinaryMmapFeed&) = delete;

    BinaryMmapFeed(BinaryMmapFeed&& other) noexcept
        : path_(std::move(other.path_)),
          file_size_(other.file_size_),
          total_events_(other.total_events_),
          cursor_(other.cursor_),
          has_header_(other.has_header_),
          data_bytes_(other.data_bytes_) {
#if defined(__unix__) || defined(__APPLE__) || defined(__linux__)
        fd_ = other.fd_;
        raw_mmap_ = other.raw_mmap_;
        other.fd_ = -1;
        other.raw_mmap_ = nullptr;
#else
        file_handle_ = other.file_handle_;
        mapping_handle_ = other.mapping_handle_;
        raw_mmap_ = other.raw_mmap_;
        other.file_handle_ = INVALID_HANDLE_VALUE;
        other.mapping_handle_ = NULL;
        other.raw_mmap_ = nullptr;
#endif
        other.data_bytes_ = nullptr;
        other.file_size_ = 0;
        other.total_events_ = 0;
        other.cursor_ = 0;
        other.has_header_ = false;
    }

    BinaryMmapFeed& operator=(BinaryMmapFeed&& other) noexcept {
        if (this != &other) {
            cleanup();
            path_ = std::move(other.path_);
            file_size_ = other.file_size_;
            total_events_ = other.total_events_;
            cursor_ = other.cursor_;
            has_header_ = other.has_header_;
            data_bytes_ = other.data_bytes_;
#if defined(__unix__) || defined(__APPLE__) || defined(__linux__)
            fd_ = other.fd_;
            raw_mmap_ = other.raw_mmap_;
            other.fd_ = -1;
            other.raw_mmap_ = nullptr;
#else
            file_handle_ = other.file_handle_;
            mapping_handle_ = other.mapping_handle_;
            raw_mmap_ = other.raw_mmap_;
            other.file_handle_ = INVALID_HANDLE_VALUE;
            other.mapping_handle_ = NULL;
            other.raw_mmap_ = nullptr;
#endif
            other.data_bytes_ = nullptr;
            other.file_size_ = 0;
            other.total_events_ = 0;
            other.cursor_ = 0;
            other.has_header_ = false;
        }
        return *this;
    }

    // thread-safe indexed copy avoiding c++20 implicit-lifetime ub on raw mmap bytes
    inline bool read_at(size_t index, CompactMarketEvent& out) const noexcept {
        if (index >= total_events_ || data_bytes_ == nullptr) [[unlikely]] {
            return false;
        }
        std::memcpy(&out, data_bytes_ + index * sizeof(CompactMarketEvent), sizeof(CompactMarketEvent));
        return true;
    }

    [[nodiscard]] CompactMarketEvent at(size_t index) const {
        CompactMarketEvent ev{};
        if (!read_at(index, ev)) {
            throw std::out_of_range("BinaryMmapFeed: index out of range");
        }
        return ev;
    }

    // advance cursor and materialize event via memcpy
    inline const CompactMarketEvent* next() noexcept {
        if (!read_at(cursor_, cached_next_)) [[unlikely]] {
            return nullptr;
        }
        ++cursor_;
        return &cached_next_;
    }

    // inspect current event without advancing cursor
    [[nodiscard]] inline const CompactMarketEvent* peek() const noexcept {
        if (!read_at(cursor_, cached_peek_)) [[unlikely]] {
            return nullptr;
        }
        return &cached_peek_;
    }

    [[nodiscard]] inline bool has_next() const noexcept {
        return cursor_ < total_events_;
    }

    inline void seek_to(size_t index) {
        if (index > total_events_) {
            throw std::out_of_range(
                "BinaryMmapFeed: seek index out of range: " +
                std::to_string(index) + " > " + std::to_string(total_events_));
        }
        cursor_ = index;
    }

    inline void reset() noexcept {
        cursor_ = 0;
    }

    [[nodiscard]] inline size_t total_events() const noexcept { return total_events_; }
    [[nodiscard]] inline size_t current_index() const noexcept { return cursor_; }
    [[nodiscard]] inline bool has_header() const noexcept { return has_header_; }
    [[nodiscard]] inline const std::byte* raw_payload_bytes() const noexcept { return data_bytes_; }
    [[nodiscard]] inline const std::string& path() const noexcept { return path_; }
};

} // namespace curb
