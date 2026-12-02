#!/usr/bin/env bash
# Smoke test for this fork's additions to the image, without a GPU: maya-ik2 and maya-vision, the entrypoint, and
# the /data layout the Unraid template mounts. Upstream's own checks (the other engines, the server, the pack
# builders, the Python packages) are docker/build.sh's, run before this.
#
#   .github/scripts/smoke-test.sh <image>
set -euo pipefail

IMAGE=${1:?usage: smoke-test.sh <image>}
pass() { printf 'PASS  %s\n' "$1"; }
die()  { printf 'FAIL  %s\n' "$1" >&2; exit 1; }
run()  { docker run --rm --entrypoint "$@"; }

# libcuda and libnvidia-* come from the host driver at run time, so only those may be missing here
for e in /opt/maya/build/maya-ik2 /opt/maya/build-vision/bin/maya-vision; do
  run test "$IMAGE" -x "$e" || die "$e is missing"
  missing=$(run ldd "$IMAGE" "$e" | grep 'not found' | grep -v -E 'libcuda\.so|libnvidia' || true)
  [ -z "$missing" ] || die "libraries of $e missing from the image: $missing"
done
pass "maya-ik2 and maya-vision are there and every library resolves except the host driver's"

run sh "$IMAGE" -c '[ "$(readlink /opt/maya/models)" = /data/models ] && [ "$(readlink /opt/maya/ik2)" = /data/ik2 ]' \
  || die "/opt/maya/models and /opt/maya/ik2 do not point into /data"
run /opt/maya/.venv/bin/hf "$IMAGE" --help >/dev/null 2>&1 || die "the hf CLI does not start"
pass "models and ik2 live on /data, and the hf CLI starts"

out=$(docker run --rm -e CONFIG=nope "$IMAGE" 2>&1) && die "an unknown CONFIG started: $out"
grep -q 'CONFIG takes one of: .*ik2-mini' <<<"$out" || die "an unknown CONFIG did not list the configs: $out"
out=$(docker run --rm -e MAX_CONTEXT=lots "$IMAGE" 2>&1) && die "MAX_CONTEXT=lots started: $out"
grep -q 'MAX_CONTEXT takes a number' <<<"$out" || die "MAX_CONTEXT=lots was not refused: $out"
pass "the entrypoint refuses an unknown CONFIG and a MAX_CONTEXT that is not a number"

# The whole entrypoint, with the model files stubbed so nothing downloads and the server asked for --help only:
# the config it writes must carry the variables and run the encoder without a text model.
out=$(docker run --rm --entrypoint sh -e MAX_CONTEXT=4096 -e PARALLEL=2 -e IDLE_UNLOAD=60 "$IMAGE" -c '
  set -e
  mkdir -p /data/models /data/ik2/tokenizer
  for f in Inkling-2-Mini-UD-Q4_K_XL.gguf mtp.safetensors mmproj-BF16.gguf; do echo stub > "/data/models/$f"; done
  /usr/local/bin/maya-entrypoint --help >/tmp/entrypoint.log 2>&1 || { cat /tmp/entrypoint.log; exit 1; }
  /opt/maya/.venv/bin/python - <<"PY"
import json
c = json.load(open("/tmp/maya-config.json"))
a, v = c["args"], c.get("vision") or {}
bad = []
if a[a.index("--max-context") + 1] != "4096": bad.append("MAX_CONTEXT not applied")
if "--parallel" not in a or a[a.index("--parallel") + 1] != "2": bad.append("PARALLEL not applied")
if c.get("idle_unload_s") != 60: bad.append("IDLE_UNLOAD not applied")
if "model" in v: bad.append("the encoder still names a text model")
if v.get("mmproj") != "models/mmproj-BF16.gguf": bad.append("the encoder lost its mmproj")
print("\n".join(bad) or "ok")
PY
  [ "$(stat -c %u:%g /data/models)" = 99:100 ] || echo "/data/models is not owned by 99:100"
' 2>&1) || die "the entrypoint failed: $out"
[ "$out" = ok ] || die "the entrypoint's config is wrong: $out"
pass "the entrypoint applies MAX_CONTEXT, PARALLEL, and IDLE_UNLOAD, drops the encoder's text model, and owns /data as 99:100"
