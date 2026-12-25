#!/usr/bin/env bash
set -euo pipefail

bucket=gs://luxonis-test-bucket/modelconverter/build-artifacts
dest=docker/extra_packages
mkdir -p "$dest"

case "$PACKAGE" in
  rvc2 | rvc3) gcloud storage cp "$bucket/openvino-$VERSION.tar.gz" "$dest/" ;;
  rvc4) gcloud storage cp "$bucket/snpe-$VERSION.zip" "$dest/" ;;
  hailo)
    gcloud storage cp "$bucket/hailo-$VERSION.tar.gz" .
    docker load -i "hailo-$VERSION.tar.gz"
    ;;
  rvc2ng)
    source_dir="$bucket/a3000conv-$VERSION"
    gcloud storage cp "$source_dir/a3000conv" "$dest/a3000conv-$VERSION"
    gcloud storage cp "$source_dir/NOTICE" "$source_dir/THIRD_PARTY_LICENSES" docker/rvc2ng/notices/
    ;;
  *) echo "Unknown platform: $PACKAGE" >&2; exit 1 ;;
esac
