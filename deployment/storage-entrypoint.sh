#!/bin/sh
set -eu

if [ -z "${INSPECTRA_STORAGE_UUID:-}" ]; then
    echo "Inspectra persistent storage UUID is not configured." >&2
    exit 78
fi

for path in /var/lib/inspectra /var/cache/inspectra /var/tmp/inspectra; do
    marker="$path/.inspectra-storage-uuid"
    if [ ! -d "$path" ] || [ ! -r "$marker" ] || [ ! -w "$path" ]; then
        echo "Required persistent storage mount is missing or not writable." >&2
        exit 78
    fi
    if [ "$(cat "$marker")" != "$INSPECTRA_STORAGE_UUID" ]; then
        echo "Persistent storage marker does not match the configured filesystem UUID." >&2
        exit 78
    fi
done

if [ "$#" -eq 0 ]; then
    echo "Inspectra container command is missing." >&2
    exit 78
fi

exec "$@"
