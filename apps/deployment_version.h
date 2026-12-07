#pragma once

#include <iostream>
#include <string_view>

namespace ninfer {

inline bool print_deployment_version(int argc, char** argv) {
#ifdef NINFER_DEPLOYMENT_VERSION
    if (argc == 2 && std::string_view(argv[1]) == "--version") {
        std::cout << NINFER_DEPLOYMENT_VERSION << '\n';
        return true;
    }
    // Keep generated text and machine-readable output on stdout unchanged.
    std::cerr << "NInfer deployment: " << NINFER_DEPLOYMENT_VERSION << '\n';
#endif
    return false;
}

} // namespace ninfer
