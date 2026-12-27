// Bare ONNX Runtime session, outside the plugin, to answer one question: can this
// runtime build open this model on a given provider?
//
// Written for the DirectML investigation: `imageai_compare --backend dml` reports
// the provider's own message, but that message comes through the plugin's session
// key, options and budgeted-session logic. When a provider refuses a graph, the
// first thing worth ruling out is "our code did it", and a 40-line program with
// default options is the cheapest way to do that.
//
//   cl /nologo /std:c++17 /EHsc /MD /I<ort>\include dml_probe.cpp ^
//      /link /LIBPATH:<ort> onnxruntime.lib
//   dml_probe <model.onnx> <cpu|dml> [device_id]
//
// Run it from the directory that holds onnxruntime.dll (and DirectML.dll for the
// dml provider). Exit 0 means the session was created; 1 means it threw, and the
// message on stdout is the provider's own.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <onnxruntime_cxx_api.h>

// The deprecated entry point: it is what the plugin resolves at load time, so
// probing it keeps this program honest about the path it is standing in for.
extern "C" OrtStatus* OrtSessionOptionsAppendExecutionProvider_DML(OrtSessionOptions*, int);

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: dml_probe <model.onnx> <cpu|dml> [device_id]\n");
        return 2;
    }
    const bool wantDml = std::string(argv[2]) == "dml";
    const int device = argc > 3 ? std::atoi(argv[3]) : 0;

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "dml_probe");
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (wantDml)
        Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(options, device));

    try
    {
        std::wstring wide(argv[1], argv[1] + std::strlen(argv[1]));
        Ort::Session session(env, wide.c_str(), options);
        std::printf("session ok (%s)\n", wantDml ? "dml" : "cpu");
    }
    catch (const std::exception& ex)
    {
        std::printf("session failed (%s): %s\n", wantDml ? "dml" : "cpu", ex.what());
        return 1;
    }
    return 0;
}
