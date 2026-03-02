#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$SCRIPT_DIR/venv/bin/activate"
CKPTS_DIR="$SCRIPT_DIR/rynnvla-002/ckpts"

source "$VENV"

echo "=== Downloading starting_point checkpoint ==="
huggingface-cli download Alibaba-DAMO-Academy/WorldVLA \
    --include "chameleon/starting_point/*" \
    --local-dir "$CKPTS_DIR/_tmp_worldvla"

mkdir -p "$CKPTS_DIR/starting_point"
mv "$CKPTS_DIR/_tmp_worldvla/chameleon/starting_point/"* "$CKPTS_DIR/starting_point/"
rm -rf "$CKPTS_DIR/_tmp_worldvla"

echo ""
echo "=== Done ==="
echo "Files saved to: $CKPTS_DIR/starting_point/"
ls -lh "$CKPTS_DIR/starting_point/"
