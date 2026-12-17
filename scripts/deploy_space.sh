#!/bin/sh
# Publish the committed code to the Hugging Face Space (log in once with `hf auth login`).
# The Space needs a README with Hugging Face's header, so this adds one to a copy of the repo.
set -eu
SPACE=${SPACE:-andrewboldi/markovinoff}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive HEAD | tar -x -C "$tmp"
rm -rf "$tmp/tests" "$tmp/scripts"
{
  cat <<'HEADER'
---
title: Markovinoff
emoji: 🎻
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Video textures for sound, on any performance video.
---

HEADER
  cat "$tmp/README.md"
} > "$tmp/README.space"
mv "$tmp/README.space" "$tmp/README.md"
hf upload "$SPACE" "$tmp" . --repo-type space --delete "*" --commit-message "Deploy $(git rev-parse --short HEAD)"
