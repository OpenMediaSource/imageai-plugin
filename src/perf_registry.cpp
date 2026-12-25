#include "perf_registry.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#include "imageplugin/perf.h"

namespace ImageAI {
namespace {

double ToMicros(uint64_t value)
{
    return static_cast<double>(value);
}

const char* OpcodeName(uint32_t opcode)
{
    switch (opcode)
    {
    case IVP_OP_AI_SUPERRES: return "ai.superres";
    case IVP_OP_AI_RESTORE: return "ai.restore";
    case IVP_OP_AI_DENOISE: return "ai.denoise";
    case IVP_OP_AI_MATTING: return "ai.matting";
    case IVP_OP_AI_INPAINT: return "ai.inpaint";
    case IVP_OP_AI_SEGMENT: return "ai.segment";
    case IVP_OP_AI_CAPTION: return "ai.caption";
    case IVP_OP_QUERY_MODELS: return "query.models";
    case IVP_OP_QUERY_PERF: return "query.perf";
    default: return "";
    }
}

} // namespace

PerfRegistry::PerfRegistry()
    : createdUs_(NowUs())
{
}

uint64_t PerfRegistry::NowUs() const
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

PerfRegistry::OpRecord* PerfRegistry::Find(uint32_t opcode)
{
    for (OpRecord& record : records_)
    {
        if (record.opcode == opcode)
            return &record;
    }
    return nullptr;
}

void PerfRegistry::Record(uint32_t opcode, uint64_t startUs, uint64_t durationUs, bool ok)
{
    (void)startUs; // samples are not kept in P0; the argument stays for that ring
    OpRecord* record = Find(opcode);
    if (record == nullptr)
    {
        OpRecord fresh;
        fresh.opcode = opcode;
        records_.push_back(fresh);
        record = &records_.back();
    }

    ++record->count;
    if (!ok)
        ++record->failures;
    record->lastUs = ToMicros(durationUs);
    record->totalUs += ToMicros(durationUs);
    if (record->count == 1 || record->minUs > record->lastUs)
        record->minUs = record->lastUs;
    if (record->lastUs > record->maxUs)
        record->maxUs = record->lastUs;
    ++totalCalls_;
}

std::size_t PerfRegistry::Serialize(void* out, std::size_t capacity,
    uint32_t opcodeFilter, uint32_t maxSamples) const
{
    if (out == nullptr || capacity < sizeof(IvpPerfHeader))
        return 0;

    uint8_t* base = static_cast<uint8_t*>(out);
    std::size_t offset = sizeof(IvpPerfHeader);
    uint32_t recordCount = 0;

    for (const OpRecord& record : records_)
    {
        if (opcodeFilter != 0 && record.opcode != opcodeFilter)
            continue;
        if (offset + sizeof(IvpPerfRecord) > capacity)
            break;

        IvpPerfRecord wire{};
        wire.struct_size = sizeof(IvpPerfRecord);
        wire.opcode = record.opcode;
        wire.count = record.count;
        wire.failures = record.failures;
        wire.last_us = record.lastUs;
        wire.min_us = record.minUs;
        wire.max_us = record.maxUs;
        wire.total_us = record.totalUs;
        // GPU time is the engine's to report and no engine is linked in P0, so
        // the contract's "hide the column" rule applies.
        wire.gpu_last_us = 0.0;
        wire.gpu_total_us = 0.0;
        const char* name = OpcodeName(record.opcode);
        std::memcpy(wire.name, name, std::min(sizeof(wire.name) - 1, std::strlen(name)));

        std::memcpy(base + offset, &wire, sizeof(wire));
        offset += sizeof(wire);
        ++recordCount;
    }

    IvpPerfHeader header{};
    header.magic = IVP_PERF_MAGIC;
    header.version = IVP_PERF_VERSION;
    header.struct_size = sizeof(IvpPerfHeader);
    header.record_size = sizeof(IvpPerfRecord);
    header.record_count = recordCount;
    header.sample_size = sizeof(IvpPerfSample);
    header.sample_count = 0; // no ring in P0
    header.flags = 0;
    header.uptime_us = NowUs() - createdUs_;
    header.total_calls = totalCalls_;
    header.dropped_samples = 0;
    header.capabilities = 0;

    (void)maxSamples; // only meaningful once the ring exists
    std::memcpy(base, &header, sizeof(header));
    return offset;
}

void PerfRegistry::Reset()
{
    records_.clear();
    totalCalls_ = 0;
    createdUs_ = NowUs();
}

} // namespace ImageAI
