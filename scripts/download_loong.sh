#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" || $# -gt 1 ]]; then
    printf 'Usage: %s [destination]\nDefault destination: data/loong\n' "$0"
    exit 0
fi

destination="${1:-data/loong}"
mkdir -p "$destination"
temporary="$(mktemp -d "$destination/.download.XXXXXX")"
trap 'rm -rf -- "$temporary"' EXIT

if [[ ! -s "$destination/loong.jsonl" ]]; then
    curl --fail --location --retry 3 \
        https://raw.githubusercontent.com/MozerWang/Loong/main/data/loong.jsonl \
        --output "$temporary/loong.jsonl"
    mv "$temporary/loong.jsonl" "$destination/loong.jsonl"
fi
if [[ ! -d "$destination/doc" ]]; then
    curl --fail --location --retry 3 \
        https://alibaba-research.oss-cn-beijing.aliyuncs.com/loong/doc.zip \
        --output "$temporary/doc.zip"
    unzip -q "$temporary/doc.zip" -d "$temporary"
    mv "$temporary/doc" "$destination/doc"
fi

printf '%s\n' "$destination/loong.jsonl" "$destination/doc"
