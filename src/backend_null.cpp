// The P0 backend: no inference engine is linked yet.
//
// It exists so the plugin can be built, packaged and exercised end to end
// before ONNX Runtime is wired in: every AI opcode answers IVP_STATUS_NOT_AVAILABLE
// with a reason the UI can show, the manifest reports zero supported backends so
// no model is offered, and nothing can be mistaken for real output. Replacing it
// is a single factory body once the runtime is in place; no caller changes.

#include "ai_backend.h"

// Compiles out when a real engine is linked, so CreateAiBackend() has exactly
// one definition in every configuration.
#ifndef IMAGEAI_WITH_ORT

namespace ImageAI {
namespace {

class NullBackend final : public AiBackend
{
public:
    IvpStatus Run(const TileRequest& request, std::string& error) override
    {
        (void)request;
        error = "no inference engine is linked into this build";
        return IVP_STATUS_NOT_AVAILABLE;
    }

    void Reset() override {}

    uint32_t SupportedBackends() const override { return 0; }
};

} // namespace

std::unique_ptr<AiBackend> CreateAiBackend()
{
    return std::make_unique<NullBackend>();
}

} // namespace ImageAI

#endif // IMAGEAI_WITH_ORT
