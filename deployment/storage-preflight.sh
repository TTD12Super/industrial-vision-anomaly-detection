#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: sudo $0 init|check /absolute/ebs/mountpoint expected-filesystem-uuid" >&2
    exit 64
}

[[ $# -eq 3 ]] || usage
action=$1
root=$2
expected_uuid=$3
[[ "$action" == init || "$action" == check ]] || usage
[[ "$root" == /* && "$root" != / ]] || usage
[[ -n "$expected_uuid" && "$expected_uuid" != REPLACE_* ]] || usage

if ! mountpoint -q -- "$root"; then
    echo "Refusing startup: storage root is not a mounted filesystem." >&2
    exit 78
fi
actual_uuid=$(findmnt --noheadings --output UUID --target "$root" | tr -d '[:space:]')
filesystem=$(findmnt --noheadings --output FSTYPE --target "$root" | tr -d '[:space:]')
if [[ "$actual_uuid" != "$expected_uuid" ]]; then
    echo "Refusing startup: mounted filesystem UUID does not match configuration." >&2
    exit 78
fi
case "$filesystem" in
    ext4|xfs) ;;
    *) echo "Refusing startup: expected ext4 or xfs, found unsupported filesystem." >&2; exit 78 ;;
esac

if [[ "$action" == init ]]; then
    for name in state cache tmp; do
        path="$root/$name"
        [[ ! -L "$path" ]] || { echo "Refusing redirected storage path." >&2; exit 78; }
        install -d -o 10001 -g 10001 -m 0750 -- "$path"
        marker="$path/.inspectra-storage-uuid"
        if [[ -e "$marker" ]]; then
            [[ "$(cat "$marker")" == "$expected_uuid" ]] || { echo "Existing storage marker mismatch." >&2; exit 78; }
        else
            tmp_marker="$path/.inspectra-storage-uuid.new.$$"
            printf '%s\n' "$expected_uuid" > "$tmp_marker"
            chown root:10001 "$tmp_marker"
            chmod 0440 "$tmp_marker"
            mv -- "$tmp_marker" "$marker"
        fi
    done
    install -d -o root -g root -m 0755 -- "$root/artifacts/exact-knn" "$root/artifacts/raw-patchcore"
fi

for name in state cache tmp; do
    path="$root/$name"
    marker="$path/.inspectra-storage-uuid"
    [[ -d "$path" && ! -L "$path" && -r "$marker" ]] || { echo "Required storage directory or marker is missing." >&2; exit 78; }
    [[ "$(cat "$marker")" == "$expected_uuid" ]] || { echo "Storage marker mismatch." >&2; exit 78; }
    [[ "$(stat -c '%u:%g' -- "$path")" == 10001:10001 ]] || { echo "Writable storage must be owned by UID/GID 10001." >&2; exit 78; }
    mode=$(stat -c '%a' -- "$path")
    numeric_mode=$((8#$mode))
    (( (numeric_mode & 0700) == 0700 && (numeric_mode & 0022) == 0 )) || { echo "Storage permissions must be owner-writable and not group/world-writable." >&2; exit 78; }
done

for path in "$root/artifacts/exact-knn" "$root/artifacts/raw-patchcore"; do
    [[ -d "$path" && ! -L "$path" ]] || { echo "Frozen artifact mount directory is missing." >&2; exit 78; }
done

echo "Inspectra storage preflight passed for mounted $filesystem filesystem UUID $actual_uuid."
