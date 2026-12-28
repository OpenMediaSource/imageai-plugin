#ifndef IMAGEAI_AI_BACKEND_H
#define IMAGEAI_AI_BACKEND_H

// The inference-engine seam.
//
// Exactly one implementation is linked into the plugin, which is why the
// factory never returns nullptr: "no engine linked" is itself a backend
// (backend_null.cpp), not a missing pointer. That keeps every caller free of
// null checks and makes the failure mode a named IVP_STATUS_NOT_AVAILABLE with
// a reason instead of a crash in a sandbox nobody is watching.

#include <cstdint>
#include <memory>
#include <string>

#include "imageplugin/configs.h"

namespace ImageAI {

// One tile to run. The caller (ai_ops.cpp) has already padded the input and
// cropped nothing yet: `inWidth/inHeight` are the padded dimensions and
// `outWidth/outHeight` the matching targets, i.e. `scale` times as large for an
// upscaler and identical for a 1:1 op.
struct TileRequest
{
    uint32_t opcode = 0;      // IVP_OP_AI_*
    const uint8_t* in = nullptr;
    int inWidth = 0;
    int inHeight = 0;
    int inStride = 0;         // bytes per row, always tight RGBA8 for now
    uint8_t* out = nullptr;
    int outWidth = 0;
    int outHeight = 0;
    int outStride = 0;
    int scale = 1;            // 1 for restore/denoise, 2/4 for super-resolution
    int32_t backend = IVP_AI_BACKEND_AUTO;
    int32_t precision = IVP_AI_PRECISION_AUTO;
    // Nonzero: a freshly created session gets one throwaway inference before the
    // call it was created for, so the caller's first tile is not the one paying
    // for graph compilation. It changes timing only, never pixels.
    int32_t warmup = 0;
    // 0 = no budget. A backend that caches sessions must respect it rather than
    // report it back: the host sets it exactly when it cannot afford a second
    // model resident next to the running one.
    int32_t maxVramMb = 0;
    std::string modelId;
    // Absolute path of the weight file the backend must load. The backend keeps
    // one session per path, so this - not the model id - is the cache key.
    std::string weights;
};

class AiBackend
{
public:
    virtual ~AiBackend() = default;

    // Runs one tile and writes exactly outWidth * outHeight RGBA8 pixels at
    // outStride. Must be callable with a tile smaller than the model's
    // preferred input size: padding is the caller's job.
    virtual IvpStatus Run(const TileRequest& request, std::string& error) = 0;

    // Drops every cached session, e.g. after the host changed max_vram_mb or
    // switched backend. Cheap to call, never fails.
    virtual void Reset() = 0;

    // IVP_AI_BACKEND_* bits this build can actually execute. Zero means "this
    // build has no engine", which is what the model manifest reports so the
    // host does not offer a model that cannot run.
    virtual uint32_t SupportedBackends() const = 0;

    // The input size the exporter baked into these weights, without running
    // anything. `0` on either axis means "dynamic" - and also "this backend
    // cannot say", which is why this cannot fail and why the caller keeps the
    // manifest as its fallback. A fixed size is a real constraint: the padded
    // tile has to be exactly that, so the halo is derived from it rather than
    // from the manifest's `overlap` hint.
    virtual void InputSize(const TileRequest& request, int& width, int& height)
    {
        (void)request;
        width = 0;
        height = 0;
    }
};

std::unique_ptr<AiBackend> CreateAiBackend();

} // namespace ImageAI

#endif // IMAGEAI_AI_BACKEND_H
