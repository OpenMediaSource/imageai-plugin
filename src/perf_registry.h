#ifndef IMAGEAI_PERF_REGISTRY_H
#define IMAGEAI_PERF_REGISTRY_H

// Plugin-side half of IVP_OP_QUERY_PERF: the host never times a call itself, it
// asks and the plugin serializes its own counters (imageplugin/perf.h).
//
// P0 keeps aggregates only. The sample ring exists in the contract and stays
// empty (sample_count = 0), which a host must already handle: it draws the
// aggregate table and no per-call rows until a plugin reports samples.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ImageAI {

class PerfRegistry
{
public:
    PerfRegistry();

    // Monotonic microseconds from the plugin's own steady clock.
    uint64_t NowUs() const;

    // `count` includes failures, as the contract defines; failures never add to
    // it. Callers pass the start taken before the operation ran.
    void Record(uint32_t opcode, uint64_t startUs, uint64_t durationUs, bool ok);

    // Serializes IvpPerfHeader + IvpPerfRecord[] into `out`. Returns the bytes
    // written, or 0 when not even the header fits. Records that do not fit are
    // dropped whole.
    std::size_t Serialize(void* out, std::size_t capacity,
        uint32_t opcodeFilter, uint32_t maxSamples) const;

    void Reset();

private:
    // Not named `Record`: a nested type and the Record() member would collide in
    // class scope.
    struct OpRecord
    {
        uint32_t opcode = 0;
        uint64_t count = 0;
        uint64_t failures = 0;
        double lastUs = 0.0;
        double minUs = 0.0;
        double maxUs = 0.0;
        double totalUs = 0.0;
    };

    OpRecord* Find(uint32_t opcode);

    std::vector<OpRecord> records_;
    uint64_t createdUs_ = 0;
    uint64_t totalCalls_ = 0;
};

} // namespace ImageAI

#endif // IMAGEAI_PERF_REGISTRY_H
