#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
envdir=${YEOUL_VENV:-/tmp/yeoul-moc3-venv}
node tools/layers.cjs
"$envdir/bin/python" -B native/export.py
"$envdir/bin/python" -B native/validate.py "$envdir/libpsm.dylib" --render /tmp/yeoul-checks.png --icon
node tools/bundle.cjs
node tools/expressions.cjs
