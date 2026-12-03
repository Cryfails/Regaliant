#!/usr/bin/env bash
# Capture the runner's arguments with a CPU-only stand-in for the executable.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
scratch=$(mktemp -d)
cleanup() {
    rm -f "$scratch/input/boot-cache.txt" "$scratch/lock.sh" "$scratch/exe" "$scratch/args" "$scratch/expected" "$scratch/errors"
    rmdir "$scratch/input" "$scratch"
}
trap cleanup EXIT
mkdir "$scratch/input"
printf '%s\n' 'ml_take() { :; }' 'ml_drop() { :; }' > "$scratch/lock.sh"
cat > "$scratch/exe" <<'SH'
#!/usr/bin/env bash
printf '%s\n' "$@" >> "$A7_TEST_ARGS"
SH
chmod +x "$scratch/exe"
export A7_TEST_ARGS="$scratch/args"
input=$scratch/input
store=$scratch/store
family=0xad8bc0:0
cache='C:\fixture\portable game\user\shaders'
runner=(bash "$script_dir/native-objects.sh" "$scratch/lock.sh" "$scratch/exe" "$input" "$store" "$family")
if "${runner[@]}" 2>"$scratch/errors"; then
    echo "missing boot cache unexpectedly allowed" >&2
    exit 1
fi
[ ! -e "$A7_TEST_ARGS" ]
printf '%s\n' "$cache" > "$input/boot-cache.txt"
"${runner[@]}"
for verb in build reload; do
    printf '%s\n' --native-objects "$verb" "$input" "$store" "$family" --cache "$cache"
done > "$scratch/expected"
diff -u "$scratch/expected" "$A7_TEST_ARGS"
echo "PASS: build and reload both use the resolved boot cache"
