#!/usr/bin/env bash
# Rebuilds ../engine.js from engine.c and cubiomes. Only needed when engine.c changes.
# Needs: git, python3 and "pip install ziglang==0.17.1" (the compiler)
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d cubiomes ]; then git clone https://github.com/xpple/cubiomes.git cubiomes; fi
git -C cubiomes checkout -q c46948910da94c7a1cd4747ac1db78474dc1a531
C=cubiomes
python3 -m ziglang cc -target wasm32-wasi -mexec-model=reactor -O3 -ffast-math -msimd128 -w -I$C \
  engine.c $C/{biomenoise,biomes,generator,layers,noise,xrms}.c \
  -Wl,--gc-sections -Wl,--strip-all -o engine.wasm
python3 - <<'PY'
import base64
b = base64.b64encode(open('engine.wasm', 'rb').read()).decode()
open('../engine.js', 'w').write('// Biome engine, compiled from engine/engine.c and cubiomes (MIT, (c) 2020 Cubitect) to WebAssembly.\nwindow.ENGINE="' + b + '";\n')
PY
