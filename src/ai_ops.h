#ifndef IMAGEAI_AI_OPS_H
#define IMAGEAI_AI_OPS_H

// One AI tile, from config bytes to written pixels.
//
// The unit of work is exactly one tile, never a whole image: the host keeps the
// tiling loop (SDK design note, "AI operations"), so this file owns only the
// part a host cannot do correctly on its own -- padding a tile by the model's
// receptive field, running it, and cropping the padded result back so no seam
// appears at the tile borders.

#include <cstdint>
#include <string>

#include "ai_backend.h"
#include "imageplugin/plugin.h"
#include "model_registry.h"

namespace ImageAI {

// Reads and validates the config blob of an AI call, including `struct_size`.
IvpStatus ParseAiConfig(const IvpConfigBlob& blob, IvpAiConfig& config,
    std::string& error);

// Upscale factor for this call: 1 for 1:1 ops, the configured or the model's
// factor for super-resolution.
int ResolveScale(uint32_t opcode, const IvpAiConfig& config, const ModelSpec& model,
    std::string& error);

// Padding per side, clamped so a small tile still has interior pixels: config
// wins over the model default, and the result is always < min(width, height)/2.
uint32_t ResolveOverlap(const IvpAiConfig& config, const ModelSpec& model,
    int width, int height);

// The manifest's size window, applied to the padded footprint the engine sees.
// A weight file exported for 64 px patches misbehaves on an 8 px one, and a
// silent 3000 px activation is a memory blow-up, so both ends are refused with a
// reason instead of being discovered inside the runtime.
bool CheckModelGeometry(const ModelSpec& model, int width, int height,
    std::string& error);

// Pads `input` (RGBA8, `width` x `height`) by the resolved overlap with edge
// replication, runs one tile on `backend`, crops the padded result and writes
// `width * scale` x `height * scale` pixels to `output`.
IvpStatus RunTile(uint32_t opcode, const IvpAiConfig& config, const ModelSpec& model,
    AiBackend& backend, const uint8_t* input, int width, int height,
    int inputStride, uint8_t* output, int outputStride, std::string& error);

} // namespace ImageAI

#endif // IMAGEAI_AI_OPS_H
