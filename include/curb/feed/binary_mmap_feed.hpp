#pragma once

#include <cstdint>
#include <string>
#include <stdexcept>
#include <span>
#include <cstring>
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

// zero-copy memory-mapped binary feed streaming 64-byte CompactMarketEvent records
class BinaryMmapFeed {
private:
    std::string path_;
    size_t file_size_{0};
    size_t total_events_{0};
    size_t cursor_{0};
    const CompactMarketEvent* events_{nullptr};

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
        if (raw_mmap_ && raw_mmap_ != MAP_FAILED) {
            munmap(raw_mmap_, file_size_);
            raw_mmap_ = nullptr;
        }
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
        events_ = nullptr;
        file_size_ = 0;
        total_events_ = 0;
        cursor_ = 0;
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

        file_size_ = static_cast<size_t>(sb.st_size);
        if (file_size_ == 0) {
            total_events_ = 0;
            events_ = nullptr;
            return;
        }

        if (file_size_ % sizeof(CompactMarketEvent) != 0) {
            cleanup();
            throw std::runtime_error("BinaryMmapFeed: file size (" + std::to_string(file_size_) + 
                                     ") is not a multiple of CompactMarketEvent size (" + 
                                     std::to_string(sizeof(CompactMarketEvent)) + ")");
        }

        total_events_ = file_size_ / sizeof(CompactMarketEvent);
        raw_mmap_ = mmap(nullptr, file_size_, PROT_READ, MAP_SHARED, fd_, 0);
        if (raw_mmap_ == MAP_FAILED) {
            cleanup();
            throw std::runtime_error("BinaryMmapFeed: mmap failed for: " + path);
        }

        // advise sequential streaming and prefetching to maximize cache hits
#if defined(MADV_SEQUENTIAL) && defined(MADV_WILLNEED)
        madvise(raw_mmap_, file_size_, MADV_SEQUENTIAL | MADV_WILLNEED);
#endif

        events_ = reinterpret_cast<const CompactMarketEvent*>(raw_mmap_);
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
            total_events_ = 0;
            events_ = nullptr;
            return;
        }

        if (file_size_ % sizeof(CompactMarketEvent) != 0) {
            cleanup();
            throw std::runtime_error("BinaryMmapFeed: file size is not a multiple of 64 bytes");
        }

        total_events_ = file_size_ / sizeof(CompactMarketEvent);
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

        events_ = reinterpret_cast<const CompactMarketEvent*>(raw_mmap_);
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
          events_(other.events_) {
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
        other.events_ = nullptr;
        other.file_size_ = 0;
        other.total_events_ = 0;
        other.cursor_ = 0;
    }

    BinaryMmapFeed& operator=(BinaryMmapFeed&& other) noexcept {
        if (this != &other) {
            cleanup();
            path_ = std::move(other.path_);
            file_size_ = other.file_size_;
            total_events_ = other.total_events_;
            cursor_ = other.cursor_;
            events_ = other.events_;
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
            other.events_ = nullptr;
            other.file_size_ = 0;
            other.total_events_ = 0;
            other.cursor_ = 0;
        }
        return *this;
    }

    // zero-copy forward cursor advance returning direct memory-mapped pointer
    inline const CompactMarketEvent* next() noexcept {
        if (cursor_ >= total_events_) [[unlikely]] {
            return nullptr;
        }
        return &events_[cursor_++];
    }

    // inspect current event without cursor progression
    [[nodiscard]] inline const CompactMarketEvent* peek() const noexcept {
        if (cursor_ >= total_events_) [[unlikely]] {
            return nullptr;
        }
        return &events_[cursor_];
    }

    [[nodiscard]] inline bool has_next() const noexcept {
        return cursor_ < total_events_;
    }

    inline void seek_to(size_t index) {
        if (index > total_events_) {
            throw std::out_of_range("BinaryMmapFeed: seek index out of range: " + 
                                    std::to_string(index) + " > " + std::to_string(total_events_));
        }
        cursor_ = index;
    }

    inline void reset() noexcept {
        cursor_ = 0;
    }

    [[nodiscard]] inline size_t total_events() const noexcept {
        return total_events_;
    }

    [[nodiscard]] inline size_t current_index() const noexcept {
        return cursor_;
    }

    [[nodiscard]] inline const CompactMarketEvent* data() const noexcept {
        return events_;
    }

    [[nodiscard]] inline std::span<const CompactMarketEvent> events() const noexcept {
        return std::span<const CompactMarketEvent>(events_, total_events_);
    }

    [[nodiscard]] inline const std::string& path() const noexcept {
        return path_;
    }
};

} // namespace curb
