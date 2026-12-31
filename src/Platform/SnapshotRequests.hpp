#pragma once

#include "Snapshot.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <string>
#include <unistd.h>

// The control and service threads share one slot. The request itself is the generation token:
// a waiter can never cancel a successor or read another rewind's result.
class SnapshotRequests
{
public:
    using Clock = std::chrono::steady_clock;
    enum class Kind { Save, Rewind, WorkingSet };
    struct Request
    {
        Kind kind;
        std::string path;
        Clock::time_point deadline;
        int output = -1;
        bool pagesOnly = false; // see Snapshot::SaveOptions
        bool started = false;
        bool done = false;
        bool ok = false;
        std::string error;
        Types::U64 elapsedMs = 0;
    };
    using Token = std::shared_ptr<Request>;

    Token Submit(Kind kind, const char* path, const std::atomic<bool>& stopped,
                 Clock::duration timeout = std::chrono::seconds(30), bool pagesOnly = false)
    {
        std::lock_guard lock(mutex);
        if (current || stopped.load()) return {};
        auto request = std::make_shared<Request>();
        request->path = path;
        request->kind = kind;
        request->pagesOnly = pagesOnly;
        request->deadline = Clock::now() + timeout;
        if (kind == Kind::Save)
        {
            // The caller unlinks this path on timeout. Never recreate it from a stale queued request.
            request->output = open(path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0644);
            if (request->output < 0) return {};
        }
        current = request;
        request->started = kind == Kind::WorkingSet; // synchronous; not serviced by the vCPU loop
        queued.store(!request->started);
        return request;
    }

    Token Start()
    {
        if (!queued.load()) return {};
        std::lock_guard lock(mutex);
        if (!current || current->started) return {};
        if (Clock::now() >= current->deadline ||
            (current->output >= 0 && !Snapshot::ReservationMatches(current->path.c_str(), current->output)))
        {
            Finish(false, "snapshot or rewind request expired");
            return {};
        }
        current->started = true;
        queued.store(false);
        return current;
    }

    void CancelQueued()
    {
        std::lock_guard lock(mutex);
        if (current && !current->started) Finish(false, "VM stopped");
    }

    void Complete(const Token& request, bool ok, const std::string& error = {}, Types::U64 elapsedMs = 0)
    {
        std::lock_guard lock(mutex);
        if (current == request) Finish(ok, error, elapsedMs);
    }

    void Wait(const Token& request)
    {
        std::unique_lock lock(mutex);
        if (!wake.wait_until(lock, request->deadline, [&]() { return request->done; }))
        {
            if (current == request && !request->started) Finish(false, "rewind timed out before starting");
            // The service thread owns the files until it completes, even during a VM stop.
            else wake.wait(lock, [&]() { return request->done; });
        }
    }

private:
    void Finish(bool ok, const std::string& error, Types::U64 elapsedMs = 0)
    {
        if (current->output >= 0)
        {
            if (!ok && Snapshot::ReservationMatches(current->path.c_str(), current->output)) unlink(current->path.c_str());
            close(current->output);
            current->output = -1;
        }
        current->done = true;
        current->ok = ok;
        current->error = error;
        current->elapsedMs = elapsedMs;
        queued.store(false);
        current.reset();
        wake.notify_all();
    }

    std::mutex mutex;
    std::condition_variable wake;
    std::atomic<bool> queued{false};
    Token current;
};
