#!/usr/bin/env sh
set -eu

CONTAINER="${WAYTUBER_CONTAINER:-waytuberd}"
IMAGE="${WAYTUBER_IMAGE:-localhost/waytuber:latest}"
RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
DBUS_ADDR="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${RUNTIME_DIR}/bus}"

if podman container exists "$CONTAINER" 2>/dev/null && [ "$(podman inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || echo false)" = "true" ]; then
    exec podman exec -i \
        -e "XDG_RUNTIME_DIR=${RUNTIME_DIR}" \
        -e "DBUS_SESSION_BUS_ADDRESS=${DBUS_ADDR}" \
        "$CONTAINER" /usr/local/bin/waytuber "$@"
fi

exec podman run --rm -i \
    --userns=keep-id \
    --security-opt label=disable \
    --network=host \
    -e "XDG_RUNTIME_DIR=${RUNTIME_DIR}" \
    -e "DBUS_SESSION_BUS_ADDRESS=${DBUS_ADDR}" \
    -v "${RUNTIME_DIR}/bus:${RUNTIME_DIR}/bus" \
    -v "${HOME}:${HOME}" \
    --workdir "${PWD}" \
    --entrypoint /usr/local/bin/waytuber \
    "$IMAGE" "$@"
