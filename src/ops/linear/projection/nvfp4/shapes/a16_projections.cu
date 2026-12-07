#include "ops/linear/projection/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/projection/nvfp4/nvfp4_shapes.h"

namespace ninfer::ops::detail {
namespace {

template <int N, int K>
void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    using Geometry = Nvfp4Geometry<N, K>;
    using Schedule = Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>;
    nvfp4_linear_a16_mma<Geometry, Schedule>(x, w, y, stream);
}

bool no_a4(std::int32_t, std::int32_t) { return false; }

} // namespace

const Nvfp4LinearShape kNvfp4N256K5120{256, 5120, launch_a16<256, 5120>, nullptr, no_a4};
const Nvfp4LinearShape kNvfp4N5120K4096{5120, 4096, launch_a16<5120, 4096>, nullptr, no_a4};
const Nvfp4LinearShape kNvfp4N5120K25600{5120, 25600, launch_a16<5120, 25600>, nullptr, no_a4};

} // namespace ninfer::ops::detail
