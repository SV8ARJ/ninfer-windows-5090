#include "ops/linear/split/dispatch.h"
#include "ops/linear/kernels/nvfp4/nvfp4_template_launch.cuh"

namespace ninfer::ops::detail::linear_split {
namespace {

void launch(const Tensor& x, Weights weights, std::span<const Tensor> outputs, MemoryArena*,
            cudaStream_t stream) {
    using Schedule =
        Nvfp4ScheduleInstance<Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>, 5120>;
    const LinearBf16SegmentedOutput<4096, 1024, 1024> output{
        static_cast<__nv_bfloat16*>(outputs[0].data),
        static_cast<__nv_bfloat16*>(outputs[1].data),
        static_cast<__nv_bfloat16*>(outputs[2].data)};
    launch_nvfp4_a16_mma<Schedule>(nvfp4_a16_operands(x, weights.first), output,
                                   LinearIdentityEpilogue{}, stream);
}

} // namespace

const SplitShape kNvfp4SplitN6144K5120{6144, 5120, kSplitRows<4096, 1024, 1024>, launch};

} // namespace ninfer::ops::detail::linear_split
