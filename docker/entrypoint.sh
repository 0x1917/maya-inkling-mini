#!/bin/sh
# The image's entrypoint: fetch what the chosen config needs into /data on the first start, then run the server.
# docs/DOCKER.md lists the variables. Arguments are passed on to serve/server.py.
#
#   CONFIG       a config of docs/inkling2-mini/ by name (default ik2-mini), or the path of your own
#   MAX_CONTEXT  replaces the config's --max-context (less context, less VRAM)
#   PARALLEL     adds --parallel N (2 to 8 concurrent requests)
#   IDLE_UNLOAD  seconds without a request before the engine ends and gives its VRAM back (default 0: never)
#   PORT         the server's port (default 18000)
#   PUID, PGID   the owner given to what lands in /data (default 99:100, Unraid's nobody:users)
set -eu
cd /opt/maya
PY=/opt/maya/.venv/bin/python
say() { echo "[maya] $*"; }

CONFIG="${CONFIG:-ik2-mini}"
case "$CONFIG" in
  /*) base="$CONFIG" ;;
  *) base="docs/inkling2-mini/${CONFIG%.json}.json" ;;
esac
[ -f "$base" ] || { say "no config $base: CONFIG takes one of: $(cd docs/inkling2-mini && ls *.json | sed 's/\.json$//' | tr '\n' ' ')"; exit 1; }
mkdir -p /data/models /data/ik2

# The config the server runs: the chosen one with MAX_CONTEXT / PARALLEL / IDLE_UNLOAD applied. Prints the model files
# it names, the image encoder's included.
needed="$("$PY" - "$base" /tmp/maya-config.json <<'PY'
import json, os, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
args = cfg.setdefault("args", [])
def put(flag, value):
    if flag in args:
        args[args.index(flag) + 1] = value
    else:
        args.extend([flag, value])
for env, flag in (("MAX_CONTEXT", "--max-context"), ("PARALLEL", "--parallel")):
    value = os.environ.get(env, "").strip()
    if value:
        if not value.isdigit():
            sys.exit(f"[maya] {env} takes a number, not {value!r}")
        put(flag, value)
idle = os.environ.get("IDLE_UNLOAD", "").strip()
if idle:
    if not idle.isdigit():
        sys.exit(f"[maya] IDLE_UNLOAD takes a number of seconds, not {idle!r}")
    cfg["idle_unload_s"] = int(idle)
json.dump(cfg, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
vision = cfg.get("vision") or {}
# Inkling 2's encoder reads pictures from the mmproj alone; a text model makes the pinned llama.cpp's maya-vision stop
# ("cannot open the text model": its libllama has no inkling2 architecture, serve/server.py's Vision and
# tools/vision/inkling2v_patch.py)
vision.pop("model", None)
files =[a for a in args + [vision.get("mmproj"), vision.get("model")] if isinstance(a, str) and a.startswith("models/")]
print("\n".join(sorted(set(f[len("models/"):] for f in files))))
PY
)"

# Each file from where the README downloads it; hf writes to a .incomplete file first, so a file that's there is whole
for f in $needed; do
  [ -s "/data/models/$f" ] && continue
  case "$f" in
    mtp.safetensors) repo=thinkingmachines/Inkling-2-Mini ;;
    *) repo=unsloth/Inkling-2-Mini-GGUF ;;
  esac
  say "downloading $f from $repo"
  /opt/maya/.venv/bin/hf download "$repo" "$f" --local-dir /data/models
done

# The tokenizer files, built into a temporary folder so an interrupted run doesn't leave half of them
if [ ! -d /data/ik2/tokenizer ]; then
  say "building the tokenizer"
  rm -rf /data/ik2.tmp
  "$PY" tools/strata_tokenizer.py --gguf /data/models/Inkling-2-Mini-UD-Q4_K_XL.gguf --out /data/ik2.tmp --chat-template tools/ik2/chat_template.jinja --check
  mv /data/ik2.tmp/tokenizer /data/ik2/tokenizer
  rm -rf /data/ik2.tmp
fi

if [ "$(id -u)" = 0 ]; then
  chown -R "${PUID:-99}:${PGID:-100}" /data/models /data/ik2 /data/hf-cache 2>/dev/null || true
fi

say "starting $(basename "$base" .json) on port ${PORT:-18000}"
exec "$PY" serve/server.py --engine maya --config /tmp/maya-config.json --host 0.0.0.0 --port "${PORT:-18000}" "$@"
