#!/usr/bin/env bash
set -uo pipefail

OUT_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/segy_data}"
mkdir -p "$OUT_DIR"

PASSED=()
FAILED=()

log() {
  printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"
}

fetch_file() {
  local name="$1"
  local url="$2"
  local dest="$3"
  local part="${dest}.part"

  if [[ -s "$dest" ]]; then
    log "Skipping $name (already exists: $dest)"
    PASSED+=("$name")
    return 0
  fi

  mkdir -p "$(dirname "$dest")"
  log "Downloading $name -> $dest"
  if curl -fSL --retry 3 --retry-delay 3 -C - -o "$part" "$url"; then
    mv -f "$part" "$dest"
    PASSED+=("$name")
    return 0
  else
    log "ERROR: Failed to download $name ($url)"
    rm -f "$part"
    FAILED+=("$name")
    return 1
  fi
}

fetch_segy_gz() {
  local name="$1"
  local url="$2"
  local final_path="$3"
  local gz_path="${final_path}.gz"

  if [[ -s "$final_path" ]]; then
    log "Skipping $name (already exists: $final_path)"
    PASSED+=("$name")
    return 0
  fi

  mkdir -p "$(dirname "$final_path")"
  log "Downloading $name -> $gz_path"
  if curl -fSL --retry 3 --retry-delay 3 -C - -o "$gz_path" "$url"; then
    log "Decompressing $gz_path"
    if gunzip -f "$gz_path"; then
      PASSED+=("$name")
      return 0
    else
      log "ERROR: Failed to decompress $gz_path"
      FAILED+=("$name")
      return 1
    fi
  else
    log "ERROR: Failed to download $name ($url)"
    rm -f "$gz_path"
    FAILED+=("$name")
    return 1
  fi
}

decompress_nested_segy() {
  local dir="$1"
  while IFS= read -r -d '' f; do
    log "Extracting nested archive: $f"
    if tar -xzf "$f" -C "$(dirname "$f")"; then
      rm -f "$f"
    else
      log "WARNING: Could not extract $f"
    fi
  done < <(find "$dir" -type f \( -iname '*.segy.tar.gz' -o -iname '*.sgy.tar.gz' \) -print0)

  while IFS= read -r -d '' f; do
    log "Decompressing nested archive: $f"
    gunzip -f "$f" || log "WARNING: Could not gunzip $f"
  done < <(find "$dir" -type f \( -iname '*.segy.gz' -o -iname '*.sgy.gz' \) -print0)
}

fetch_targz() {
  local name="$1"
  local url="$2"
  local target_dir="$3"
  local archive="$target_dir/$(basename "$url")"
  local marker="$target_dir/.extracted"

  if [[ -f "$marker" ]]; then
    log "Skipping $name (already extracted in $target_dir)"
    PASSED+=("$name")
    return 0
  fi

  mkdir -p "$target_dir"
  log "Downloading $name -> $archive"
  if curl -fSL --retry 3 --retry-delay 3 -C - -o "$archive" "$url"; then
    log "Extracting $archive -> $target_dir"
    if tar -xzf "$archive" -C "$target_dir"; then
      rm -f "$archive"
      decompress_nested_segy "$target_dir"
      touch "$marker"
      PASSED+=("$name")
      return 0
    else
      log "ERROR: Failed to extract $archive"
      FAILED+=("$name")
      return 1
    fi
  else
    log "ERROR: Failed to download $name ($url)"
    rm -f "$archive"
    FAILED+=("$name")
    return 1
  fi
}

fetch_zip() {
  local name="$1"
  local url="$2"
  local target_dir="$3"
  local archive="$target_dir/$(basename "$url")"
  local marker="$target_dir/.extracted"

  if [[ -f "$marker" ]]; then
    log "Skipping $name (already extracted in $target_dir)"
    PASSED+=("$name")
    return 0
  fi

  mkdir -p "$target_dir"
  log "Downloading $name -> $archive"
  if curl -fSL --retry 3 --retry-delay 3 -C - -o "$archive" "$url"; then
    log "Extracting $archive -> $target_dir"
    if unzip -o -q "$archive" -d "$target_dir"; then
      rm -f "$archive"
      decompress_nested_segy "$target_dir"
      touch "$marker"
      PASSED+=("$name")
      return 0
    else
      log "ERROR: Failed to extract $archive"
      FAILED+=("$name")
      return 1
    fi
  else
    log "ERROR: Failed to download $name ($url)"
    rm -f "$archive"
    FAILED+=("$name")
    return 1
  fi
}

log "Output directory: $OUT_DIR"
df -h "$OUT_DIR" || true

# 1. Small sample SEG-Y cubes (GitHub - Equinor)
fetch_file "Equinor f3 sample" \
  "https://raw.githubusercontent.com/equinor/segyio/main/test-data/f3.sgy" \
  "$OUT_DIR/samples/f3.sgy"

fetch_file "Equinor viking_small sample" \
  "https://raw.githubusercontent.com/equinor/segyio/main/python/tutorials/viking_small.segy" \
  "$OUT_DIR/samples/viking_small.segy"

fetch_file "Equinor 3X_75_PR sample" \
  "https://raw.githubusercontent.com/equinor/segyio-notebooks/master/data/basic/3X_75_PR.SGY" \
  "$OUT_DIR/samples/3X_75_PR.SGY"

# 2. Real 2D Marine Field Data & Synthetic SEG-Y Benchmarks (Hugging Face mirror)
fetch_file "Mobil AVO Viking Graben Line 12 (2D pre-stack SEG-Y)" \
  "https://huggingface.co/datasets/shaowinw/seismic-benchmark-models/resolve/main/viking_graben_line12/seismic.segy" \
  "$OUT_DIR/viking_graben_line12/seismic.segy"

fetch_segy_gz "2004 BP Velocity Benchmark (SEG-Y)" \
  "https://huggingface.co/datasets/shaowinw/seismic-benchmark-models/resolve/main/bp2004_velocity/vel_z6.25m_x12.5m_exact.segy.gz" \
  "$OUT_DIR/bp2004_velocity/vel_z6.25m_x12.5m_exact.segy"

fetch_file "SEG 2014 Chevron FWI Starting Model (SEG-Y)" \
  "https://huggingface.co/datasets/shaowinw/seismic-benchmark-models/resolve/main/chevron_fwi_2014/SEG14.Vpsmoothstarting.segy" \
  "$OUT_DIR/chevron_fwi_2014/SEG14.Vpsmoothstarting.segy"

fetch_segy_gz "SEG 2014 Chevron FWI Elastic Marine Data (SEG-Y)" \
  "https://huggingface.co/datasets/shaowinw/seismic-benchmark-models/resolve/main/chevron_fwi_2014/SEG14.Pisoelastic.segy.gz" \
  "$OUT_DIR/chevron_fwi_2014/SEG14.Pisoelastic.segy"

fetch_targz "Marmousi2 Elastic Model (SEG-Y)" \
  "https://huggingface.co/datasets/shaowinw/seismic-benchmark-models/resolve/main/marmousi2_elastic/elastic-marmousi-model.tar.gz" \
  "$OUT_DIR/marmousi2"

fetch_targz "2007 BP TTI Anisotropic Model Params (SEG-Y)" \
  "https://huggingface.co/datasets/shaowinw/seismic-benchmark-models/resolve/main/bp2007_tti/ModelParams.tar.gz" \
  "$OUT_DIR/bp2007_tti"

# 3. Real 3D Marine Seismic Volumes (USGS NAMSS)
fetch_zip "USGS NAMSS B-00-95-LA 3D Marine Survey" \
  "https://walrus.wr.usgs.gov/namss/data/1995/namss.B-00-95-LA.mcs3d.airgun.zip" \
  "$OUT_DIR/usgs_namss/B-00-95-LA"

fetch_zip "USGS NAMSS B-01-91-MS 3D Marine Survey" \
  "https://walrus.wr.usgs.gov/namss/data/1991/namss.B-1-91-MS.mcs3d.airgun.zip" \
  "$OUT_DIR/usgs_namss/B-01-91-MS"

echo ""
log "==================== DOWNLOAD SUMMARY ===================="
log "Succeeded (${#PASSED[@]}):"
for item in "${PASSED[@]}"; do
  printf '  [OK]   %s\n' "$item"
done

if (( ${#FAILED[@]} > 0 )); then
  log "Failed (${#FAILED[@]}):"
  for item in "${FAILED[@]}"; do
    printf '  [FAIL] %s\n' "$item"
  done
fi

echo ""
log "Downloaded SEG-Y files:"
find "$OUT_DIR" -type f \( -iname '*.sgy' -o -iname '*.segy' \) -exec ls -lh {} + 2>/dev/null || true
du -sh "$OUT_DIR" || true
