#!/bin/sh
# Compile every Vulkan kernel (src/vulkan/shaders/*.comp) to SPIR-V. Usage: tools/gen_spirv.sh [absolute out dir]
# (default src/vulkan/spv, which is committed). Those committed artifacts predate every available
# toolchain and must NOT be regenerated here: tests/backend.rs::spirv_is_fresh verifies the source
# and include manifest in src/vulkan/spv/manifest.json instead of byte-comparing compiler output
# (issue #87). Refresh that manifest explicitly and with review when a shader or artifact changes.
set -e
cd "$(dirname "$0")/../src/vulkan/shaders"
out=${1:-../spv}
mkdir -p "$out"
for f in *.comp; do glslc --target-env=vulkan1.3 -O -o "$out/${f%.comp}.spv" "$f"; done
