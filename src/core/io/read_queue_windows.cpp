#include "core/io/read_queue.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace ninfer::io {

struct DirectReadQueue::Impl {
    std::vector<FileView> files;
    std::vector<MemorySpan> buffers;
    std::vector<bool> busy;
    std::vector<DirectRead> staged, submitted;
    std::vector<ReadCompletion> completed;
    std::mutex mutex;
    std::condition_variable work, ready;
    bool signalled = false;
    bool closed = false;
    bool stopping = false;
    std::size_t capacity = 0;
    std::size_t pending = 0;
    std::thread worker;

    void run() {
        std::unique_lock lock(mutex);
        for (;;) {
            work.wait(lock, [&] { return stopping || !submitted.empty(); });
            if (stopping) return;
            const auto request = submitted.front();
            submitted.erase(submitted.begin());
            lock.unlock();
            ReadCompletion result{request.tag, request.buffer_index, 0, 0};
            try {
                const auto buffer = static_cast<std::byte*>(buffers[request.buffer_index].data);
                result.bytes = static_cast<std::uint32_t>(read_direct(
                    files[request.file_index], request.file_offset, {buffer, request.bytes}));
            } catch (const std::exception&) {
                result.error = EIO;
            }
            lock.lock();
            completed.push_back(result);
            ready.notify_one();
        }
    }
};

DirectReadQueue::DirectReadQueue(std::span<const FileView> files,
                                 std::span<const MemorySpan> buffers, std::uint32_t capacity)
    : impl_(std::make_unique<Impl>()) {
    if (!capacity || capacity > buffers.size() || files.empty() ||
        files.size() > INT_MAX || buffers.size() > 65535)
        throw std::invalid_argument("invalid direct read queue capacity");
    auto& p = *impl_;
    p.capacity = capacity;
    p.files.assign(files.begin(), files.end());
    p.buffers.assign(buffers.begin(), buffers.end());
    p.busy.resize(buffers.size());
    p.staged.reserve(capacity);
    p.submitted.reserve(capacity);
    p.completed.reserve(capacity);
    for (std::size_t i = 0; i < buffers.size(); ++i) {
        const auto buffer = buffers[i];
        validate_memory(buffer);
        if (buffer.device != Device::cpu() || !buffer.bytes)
            throw std::invalid_argument("read queue requires nonempty Host buffers");
        for (const auto file : files)
            validate_direct_read(file, 0, {static_cast<std::byte*>(buffer.data), buffer.bytes});
        const auto begin = reinterpret_cast<std::uintptr_t>(buffer.data);
        for (std::size_t j = 0; j < i; ++j) {
            const auto other = reinterpret_cast<std::uintptr_t>(buffers[j].data);
            if (begin < other + buffers[j].bytes && other < begin + buffer.bytes)
                throw std::invalid_argument("read queue buffers overlap");
        }
    }
    p.worker = std::thread([&p] { p.run(); });
}

DirectReadQueue::~DirectReadQueue() {
    close();
    drain();
    auto& p = *impl_;
    {
        std::lock_guard lock(p.mutex);
        p.stopping = true;
    }
    p.work.notify_one();
    p.worker.join();
}

ReadAdmission DirectReadQueue::try_enqueue(DirectRead request) {
    auto& p = *impl_;
    if (p.closed) return ReadAdmission::Closed;
    if (p.pending == p.capacity) return ReadAdmission::Full;
    if (request.file_index >= p.files.size() || request.buffer_index >= p.buffers.size() ||
        !request.bytes)
        throw std::invalid_argument("invalid direct read request");
    const auto buffer = p.buffers[request.buffer_index];
    if (p.busy[request.buffer_index] || request.bytes > buffer.bytes)
        throw std::invalid_argument("direct read buffer is busy or too small");
    validate_direct_read(p.files[request.file_index], request.file_offset,
                         {static_cast<std::byte*>(buffer.data), request.bytes});
    p.staged.push_back(request);
    p.busy[request.buffer_index] = true;
    ++p.pending;
    return ReadAdmission::Accepted;
}

void DirectReadQueue::submit() {
    auto& p = *impl_;
    {
        std::lock_guard lock(p.mutex);
        p.submitted.insert(p.submitted.end(), p.staged.begin(), p.staged.end());
    }
    p.staged.clear();
    p.work.notify_one();
}

std::size_t DirectReadQueue::poll(std::span<ReadCompletion> output) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex);
    const auto count = std::min(output.size(), p.completed.size());
    for (std::size_t i = 0; i < count; ++i) {
        output[i] = p.completed[i];
        p.busy[output[i].buffer_index] = false;
    }
    p.completed.erase(p.completed.begin(), p.completed.begin() + count);
    p.pending -= count;
    return count;
}

ReadWake DirectReadQueue::wait() {
    auto& p = *impl_;
    std::unique_lock lock(p.mutex);
    p.ready.wait(lock, [&] { return p.signalled || !p.completed.empty(); });
    if (p.signalled) {
        p.signalled = false;
        return ReadWake::Signalled;
    }
    return ReadWake::Completion;
}

void DirectReadQueue::wake() {
    auto& p = *impl_;
    {
        std::lock_guard lock(p.mutex);
        p.signalled = true;
    }
    p.ready.notify_one();
}

void DirectReadQueue::close() {
    impl_->closed = true;
    submit();
}

void DirectReadQueue::drain() {
    submit();
    std::array<ReadCompletion, 128> completions;
    while (impl_->pending)
        if (!poll(completions)) (void)wait();
}

std::size_t DirectReadQueue::outstanding() const noexcept { return impl_->pending; }

} // namespace ninfer::io
