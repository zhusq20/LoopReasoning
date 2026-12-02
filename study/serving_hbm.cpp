// Build against NVIDIA CUDA 12.8's CUPTI samples/range_profiling and samples/common headers.
// Counters cover one real forward, including the full-vocabulary readout, on its current context.
#include "range_profiling.h"
#include <stdexcept>

namespace {
CuptiProfilerHost host;
std::unique_ptr<RangeProfilerTarget> target;
std::vector<const char*> metrics{"dram__bytes_read.sum", "gpu__time_duration.sum"};
std::string chip;
std::vector<uint8_t> available, configuration, counters;
}

extern "C" void begin_forward(const char* label) {
    if (!target) {
        CUcontext context;
        CUdevice device;
        DRIVER_API_CALL(cuCtxGetCurrent(&context));
        DRIVER_API_CALL(cuCtxGetDevice(&device));
        RangeProfilerConfig config{1, 1, 1};
        target = std::make_unique<RangeProfilerTarget>(context, config);
        CUPTI_API_CALL(target->GetChipName(device, chip));
        CUPTI_API_CALL(target->GetCounterAvailabilityImage(context, available));
        host.SetUp(chip, available);
        CUPTI_API_CALL(host.CreateConfigImage(metrics, configuration));
    }
    CUPTI_API_CALL(target->EnableRangeProfiler());
    CUPTI_API_CALL(target->CreateCounterDataImage(metrics, counters));
    CUPTI_API_CALL(target->SetConfig(CUPTI_UserRange, CUPTI_UserReplay, configuration, counters));
    CUPTI_API_CALL(target->StartRangeProfiler());
    CUPTI_API_CALL(target->PushRange(label));
}

extern "C" void end_forward() {
    CUPTI_API_CALL(target->PopRange());
    CUPTI_API_CALL(target->StopRangeProfiler());
    if (!target->IsAllPassSubmitted()) throw std::runtime_error("Counters require multiple passes");
    CUPTI_API_CALL(target->DecodeCounterData());
    size_t ranges = 0;
    CUPTI_API_CALL(host.GetNumOfRanges(counters, ranges));
    if (ranges != 1) throw std::runtime_error("Expected one forward range");
    // Use a fresh evaluator for each printout, so the NVIDIA helper prints exactly this range.
    CuptiProfilerHost reader;
    reader.SetUp(chip, available);
    CUPTI_API_CALL(reader.EvaluateCounterData(0, metrics, counters));
    reader.PrintProfilerRanges();
    reader.TearDown();
    CUPTI_API_CALL(target->DisableRangeProfiler());
    counters.clear();
    std::cout.flush();
}
