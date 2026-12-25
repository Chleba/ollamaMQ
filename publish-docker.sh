#!/usr/bin/env bash
# Publish the ollamaMQ image to Docker Hub for the version in Cargo.toml.
#
# Mirrors .github/workflows/docker-publish.yml: multi-arch build for
# linux/amd64 + linux/arm64, tagged v<version> and latest.
#
# Auth: relies on an existing `docker login`. Optionally, export
# DOCKERHUB_USERNAME / DOCKERHUB_TOKEN beforehand — the token is piped to
# `docker login --password-stdin` and is never stored anywhere by this script.
set -euo pipefail

cd "$(dirname "$0")"

IMAGE="chlebon/ollamamq"
PLATFORMS="linux/amd64,linux/arm64"

# --- version from Cargo.toml -------------------------------------------------
VERSION="$(sed -nE 's/^version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' Cargo.toml | head -1)"
if [ -z "$VERSION" ]; then
  echo "ERROR: could not read 'version' from Cargo.toml" >&2
  exit 1
fi
TAG="v${VERSION}"

# --- prerequisites ------------------------------------------------------------
command -v docker >/dev/null 2>&1 || {
  echo "ERROR: docker is not installed or not in PATH" >&2
  exit 1
}
docker buildx version >/dev/null 2>&1 || {
  echo "ERROR: docker buildx is required (install the buildx plugin or use Docker Desktop)" >&2
  exit 1
}
docker info >/dev/null 2>&1 || {
  echo "ERROR: cannot reach the Docker daemon (is Docker running?)" >&2
  exit 1
}

# --- optional login (never stores secrets) ------------------------------------
if [ -n "${DOCKERHUB_USERNAME:-}" ] && [ -n "${DOCKERHUB_TOKEN:-}" ]; then
  echo "Logging in to Docker Hub as ${DOCKERHUB_USERNAME} (from DOCKERHUB_USERNAME/DOCKERHUB_TOKEN)..."
  printf '%s' "$DOCKERHUB_TOKEN" | docker login --username "$DOCKERHUB_USERNAME" --password-stdin
elif ! docker login --get-login >/dev/null 2>&1; then
  echo "NOTE: not currently logged in — run 'docker login' (or set DOCKERHUB_USERNAME/DOCKERHUB_TOKEN) before pushing."
fi

BUILD_CMD=(docker buildx build
  --platform "$PLATFORMS"
  --tag "${IMAGE}:${TAG}"
  --tag "${IMAGE}:latest"
  .)
PUSH_CMD=(docker buildx build
  --platform "$PLATFORMS"
  --tag "${IMAGE}:${TAG}"
  --tag "${IMAGE}:latest"
  --push
  .)

echo
echo "Version:    ${VERSION} (from Cargo.toml)"
echo "Image:      ${IMAGE}"
echo "Tags:       ${IMAGE}:${TAG}, ${IMAGE}:latest"
echo "Platforms:  ${PLATFORMS}"
echo
echo "Build command (no push):"
echo "  ${BUILD_CMD[*]}"
echo
echo "Push command:"
echo "  ${PUSH_CMD[*]}"
echo

if ! read -r -p "Push ${IMAGE}:${TAG} and ${IMAGE}:latest to Docker Hub? [y/N] " REPLY; then
  echo "Aborted — nothing was pushed (no interactive terminal; re-run in a terminal or use the push command above)."
  exit 1
fi
case "$REPLY" in
  [yY]|[yY][eE][sS]) ;;
  *) echo "Aborted — nothing was pushed."; exit 0 ;;
esac

"${PUSH_CMD[@]}"
echo
echo "Published ${IMAGE}:${TAG} and ${IMAGE}:latest"
