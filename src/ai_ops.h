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

// The halo one tile actually needs, which is not always the manifest's hint: a
// weight file exported for a fixed 224x224 input accepts nothing else, so the
// padded footprint has to land exactly on that size and the halo follows from
// the tile. When the caller left the halo to the plugin this is derived and the
// manifest only breaks ties; when the caller named one, a conflict is reported
// rather than silently overruled. `config.overlap < 0` (real halo pixels already
// cut by the host) is a named choice too, and is checked against the fixed size.
IvpStatus ResolveHalo(const IvpAiConfig& config, const ModelSpec& model,
    AiBackend& backend, int width, int height, uint32_t& halo, std::string& error);

// The manifest's size window, applied to the padded footprint the engine sees.
// A weight file exported for 64 px patches misbehaves on an 8 px one, and a
// silent 3000 px activation is a memory blow-up, so both ends are refused with a
// reason instead of being discovered inside the runtime.
bool CheckModelGeometry(const ModelSpec& model, int width, int height,
    std::string& error);

// The largest square tile side the request's VRAM budget can sustain, or 0 for
// "no opinion". The manifest's `vram_mb` is the model's own estimate of its
// footprint at the declared `tile`, so whatever exceeds the weight file is the
// activation cost of one tile and it scales with area; a budget below that gets
// turned into a smaller tile. 0 - which is what every manifest with `vram_mb = 0`
// and every request with `max_vram_mb = 0` produces - leaves behaviour unchanged.
int BudgetedTileLimit(const IvpAiConfig& config, const ModelSpec& model);

// The tile a host should run instead of the one it asked for, or 0 for "run your
// own plan". `RunTile` refuses a tile the budget cannot carry and names the
// largest that fits; a host that stops there aborts a pass it could have
// finished, because the same pixels come out of a smaller tile - only in more of
// them. Which tile to actually walk is the host's decision (progress, cancel and
// the copy-back rectangle all follow it), so this answers the question without
// taking it: the plugin still refuses, it just no longer ends the run.
//
// A fixed-shape export has one canvas whatever the tile, and a minimum tile
// above the budget has nowhere to shrink to; both return 0 with `note` saying
// why, so the caller's own plan fails with RunTile's refusal and its numbers
// rather than with one made up here.
//
// The answer is the interior when the plugin derives the halo (overlap >= 0). A
// caller that sends -1 supplies its own halo pixels, so nothing here can know how
// much of the budget its padding eats: the answer is then the whole buffer it may
// hand in, and the interior is that minus twice its own halo.
int FittedTile(const IvpAiConfig& config, const ModelSpec& model, AiBackend& backend,
    int tile, std::string& note);

// Pads `input` (RGBA8, `width` x `height`) by the resolved overlap with edge
// replication, runs one tile on `backend`, crops the padded result and writes
// `width * scale` x `height * scale` pixels to `output`.
IvpStatus RunTile(uint32_t opcode, const IvpAiConfig& config, const ModelSpec& model,
    AiBackend& backend, const uint8_t* input, int width, int height,
    int inputStride, uint8_t* output, int outputStride, std::string& error);

} // namespace ImageAI

#endif // IMAGEAI_AI_OPS_H
