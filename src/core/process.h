#pragma once

#include <cstdlib>
#include <system_error>

#ifdef _WIN32
#include <process.h>
#else
#include <cerrno>
#include <unistd.h>
#endif

namespace ninfer {

inline auto process_id() noexcept {
#ifdef _WIN32
    return ::_getpid();
#else
    return ::getpid();
#endif
}

inline void set_local_rank_environment(const char* key, const char* value) {
#ifdef _WIN32
    const auto error = ::_putenv_s(key, value);
#else
    const auto error = ::setenv(key, value, 1) ? errno : 0;
#endif
    if (error)
        throw std::system_error(error, std::generic_category(), "set local rank environment");
}

} // namespace ninfer
