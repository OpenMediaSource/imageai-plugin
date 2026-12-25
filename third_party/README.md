# third_party

`image-plugin-sdk` is a git submodule and is the single declaration site for the
plugin contract: the C ABI (`imageplugin/plugin.h`), the wire protocol, the
opcode/config space and the AI model manifest (`imageplugin/ai.h`). This
repository implements those declarations; it never carries a copy of them.

Check it out before configuring, and pin the tag the whole family uses:

```bash
git submodule update --init --recursive
cd third_party/image-plugin-sdk
git checkout sdk-v1.5.0
```

`-DIMAGEAI_SDK_DIR=<path>` overrides the submodule for local work (for example
while the SDK change that this plugin needs is still a local commit and not yet
pushed). It only affects the build tree, never the pinned pointer.

No other third-party code is vendored here. The inference runtime
(ONNX Runtime) is not a submodule: it is either a system install passed in with
`-DIMAGEAI_ONNXRUNTIME_DIR=` or shipped inside the release bundle, because its
binaries are large and platform-specific.
