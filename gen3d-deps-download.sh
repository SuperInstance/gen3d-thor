#!/usr/bin/env bash
# Paint-stage dependency downloads, queued BEHIND the running gen3d downloads.
# Waits for TRIPOSG-DONE in gen3d-downloads.log, then fetches serially:
#   1. facebook/dinov2-giant model.safetensors (sha256-gated) -> ~/models/dinov2-giant-local/
#   2. RealESRGAN_x4plus.pth (size-gated 67,040,989; no official sha256 published;
#      admitted by load test, measured hash recorded) -> hy3dpaint/ckpt/
set -u
LOG="$HOME/thor-recovery-logs/gen3d-downloads.log"
Q="$HOME/gen3d-studio/quarantine"
mkdir -p "$Q" "$HOME/models/dinov2-giant-local"
log() { echo "[$(date -u +%FT%TZ)] $*"; }

log "WAITING for TRIPOSG-DONE in $LOG"
while ! grep -q "TRIPOSG-DONE" "$LOG" 2>/dev/null; do sleep 30; done
log "TRIPOSG-DONE seen; starting dependency downloads"

fetch() { # url sha256(or -) dest expected_bytes(or -)
  local url="$1" sha="$2" dest="$3" expbytes="$4"
  local name; name="$(basename "$dest")"
  local part="$Q/$name.part"
  for attempt in 1 2 3; do
    log "FETCH $name attempt $attempt"
    curl -L --fail --limit-rate 6000k -C - --retry 3 --retry-delay 10 -o "$part" "$url" \
      >>"$Q/$name.curl.log" 2>&1
    rc=$?
    bytes=$(stat -c%s "$part" 2>/dev/null || echo 0)
    log "FETCH $name curl_rc=$rc bytes=$bytes"
    if [ "$expbytes" != "-" ] && [ "$bytes" != "$expbytes" ]; then
      echo "{\"file\":\"$name\",\"attempt\":$attempt,\"kept\":0,\"discarded\":$bytes,\"reason\":\"size-mismatch\"}" >> "$Q/waste-ledger.jsonl"
      continue
    fi
    measured=$(sha256sum "$part" | awk '{print $1}')
    if [ "$sha" != "-" ]; then
      log "HASH $name measured=$measured expected=$sha"
      if [ "$measured" != "$sha" ]; then
        echo "{\"file\":\"$name\",\"attempt\":$attempt,\"kept\":0,\"discarded\":$bytes,\"reason\":\"hash-mismatch\"}" >> "$Q/waste-ledger.jsonl"
        continue
      fi
    else
      log "HASH $name measured=$measured (no official hash; size-gated, admit by load test)"
    fi
    mkdir -p "$(dirname "$dest")"
    mv "$part" "$dest"
    printf '{"file":"%s","sha256":"%s","source":"%s","admitted":"%s"}\n' \
      "$name" "$measured" "$url" "$(date -u +%FT%TZ)" > "$dest.receipt.json"
    echo "{\"file\":\"$name\",\"attempt\":$attempt,\"kept\":$bytes,\"discarded\":0}" >> "$Q/waste-ledger.jsonl"
    log "ADMITTED $name -> $dest"
    return 0
  done
  log "FAILED $name after 3 attempts"
  return 1
}

HF="https://huggingface.co/facebook/dinov2-giant/resolve/main"
fetch "$HF/config.json" - "$HOME/models/dinov2-giant-local/config.json" 548
fetch "$HF/preprocessor_config.json" - "$HOME/models/dinov2-giant-local/preprocessor_config.json" 436
fetch "$HF/model.safetensors" 917d3c470db999d32a312f8542149be91c7cbac61ee8fb4b67ae3d82b79ce21f \
  "$HOME/models/dinov2-giant-local/model.safetensors" 4546005432
log "DINOV2-DONE"
fetch "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth" - \
  "$HOME/sitka-distill/gen3d/hy21-buildtest/src/hy3dpaint/ckpt/RealESRGAN_x4plus.pth" 67040989
log "REALESRGAN-DONE"
log "GEN3D-DEPS-DONE"
