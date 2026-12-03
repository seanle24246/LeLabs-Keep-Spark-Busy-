#!/usr/bin/env bash
# Smoke test for bin/gpu-job. Uses a throwaway state dir and a dead proxy port, so it never touches a live ledger,
# a live proxy or the page cache. Jobs are tiny shell commands (no GPU use).
#   tests/smoke.sh            exit 0 = all passed
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
GJ="$HERE/bin/gpu-job"
T="$(mktemp -d "${TMPDIR:-/tmp}/ksb-smoke.XXXXXX")"
trap 'rm -rf "$T"' EXIT

export KSB_STATE_DIR="$T/state"
export GPU_JOB_PROXY="http://127.0.0.1:9"        # discard port: nothing listens, the hold must fail soft
export KSB_ADMIN_TOKEN_FILE="$T/no-such-token"
export GPU_JOB_EVICT_CMD=/bin/true                # never drop the real page cache from a test
export GPU_JOB_PRESSURE=0

pass=0; fail=0
ok()  { echo "PASS  $1"; pass=$((pass + 1)); }
bad() { echo "FAIL  $1"; fail=$((fail + 1)); }
check() { if eval "$2"; then ok "$1"; else bad "$1"; fi; }

kb() { awk -v k="$1:" '$1 == k {print $2}' /proc/meminfo; }
if [ "$(kb MemFree)" -lt $((5 * 1024 * 1024)) ] || [ "$(kb MemAvailable)" -lt $((20 * 1024 * 1024)) ]; then
  echo "SKIP: needs MemFree >= 5 GiB and MemAvailable >= 20 GiB (the watchdog floors would trip)"; exit 77
fi

# 1. plain admit: runs, returns the job's own exit code, ledger is empty afterwards
"$GJ" --need 0.01G --margin 0 --wait 5 --label smoke-plain -- sh -c 'exit 7' 2>"$T/plain.err"
rc=$?
check "plain admit returns the job's rc (7)" '[ $rc -eq 7 ]'
check "plain admit logged START and END" 'grep -q "START \[smoke-plain\]" "$T/plain.err" && grep -q "END \[smoke-plain\] rc=7" "$T/plain.err"'
check "ledger empty after the job" '[ "$(cat "$KSB_STATE_DIR/gpu-job.ledger.json")" = "[]" ]'

# 2. env exports
"$GJ" --need 0.01G --margin 0 --wait 5 --label smoke-env -- sh -c 'env | grep "^GPU_JOB_" | sort > "$0"; cat "$GPU_JOB_HOLD_STATUS" > "$0.hold" 2>/dev/null || echo missing > "$0.hold"' "$T/env.txt" 2>/dev/null
check "GPU_JOB_ACTIVE=1"         'grep -qx "GPU_JOB_ACTIVE=1" "$T/env.txt"'
check "GPU_JOB_LABEL=smoke-env"  'grep -qx "GPU_JOB_LABEL=smoke-env" "$T/env.txt"'
check "GPU_JOB_FILLER=0"         'grep -qx "GPU_JOB_FILLER=0" "$T/env.txt"'
check "GPU_JOB_EXCLUSIVE=0"      'grep -qx "GPU_JOB_EXCLUSIVE=0" "$T/env.txt"'
check "GPU_JOB_MEASURE=0"        'grep -qx "GPU_JOB_MEASURE=0" "$T/env.txt"'
check "GPU_JOB_HOLD_STATUS set"  'grep -q "^GPU_JOB_HOLD_STATUS=$KSB_STATE_DIR/gpu-job.hold/" "$T/env.txt"'
check "hold status file reads none (no hold asked)" '[ "$(cat "$T/env.txt.hold")" = none ]'

"$GJ" --filler --need 0.01G --margin 0 --wait 5 --label smoke-fenv -- sh -c 'env | grep "^GPU_JOB_" > "$0"' "$T/fenv.txt" 2>/dev/null
check "filler gets GPU_JOB_FILLER=1" 'grep -qx "GPU_JOB_FILLER=1" "$T/fenv.txt"'

# 3. --measure: blocks a newcomer, refuses a filler; dead proxy means no lane hold (EXCLUSIVE=0) but MEASURE=1
"$GJ" --measure 60 --need 0.01G --margin 0 --wait 10 --label smoke-measure -- \
  sh -c 'env | grep "^GPU_JOB_" > "$0"; sleep 8' "$T/menv.txt" 2>"$T/measure.err" &
MPID=$!
for _ in $(seq 50); do grep -q '"measure": true' "$KSB_STATE_DIR/gpu-job.ledger.json" 2>/dev/null && break; sleep 0.2; done
check "measure job is in the ledger" 'grep -q "\"measure\": true" "$KSB_STATE_DIR/gpu-job.ledger.json"'

"$GJ" --need 0.01G --margin 0 --wait 3 --label smoke-newcomer -- true 2>"$T/newcomer.err"
rc=$?
check "newcomer refused during measure (rc 75)" '[ $rc -eq 75 ]'
check "newcomer was told about the measurement lease" 'grep -q "measurement lease \[smoke-measure\]" "$T/newcomer.err"'
check "newcomer never started" '! grep -q "START \[smoke-newcomer\]" "$T/newcomer.err"'

"$GJ" --filler --need 0.01G --margin 0 --wait 3 --label smoke-filler -- true 2>"$T/filler.err"
rc=$?
check "filler refused during measure (rc 75)" '[ $rc -eq 75 ]'
check "filler never started" '! grep -q "START \[smoke-filler\]" "$T/filler.err"'

wait $MPID
rc=$?
check "measure job finished rc 0" '[ $rc -eq 0 ]'
check "measure job got GPU_JOB_MEASURE=1"   'grep -qx "GPU_JOB_MEASURE=1" "$T/menv.txt"'
check "measure job: GPU_JOB_EXCLUSIVE=0 (proxy dead, hold did not take)" 'grep -qx "GPU_JOB_EXCLUSIVE=0" "$T/menv.txt"'
check "measure logged the unreachable proxy" 'grep -q "proxy unreachable" "$T/measure.err"'

# 4. after the lease ends, a newcomer is admitted again
"$GJ" --need 0.01G --margin 0 --wait 5 --label smoke-after -- true 2>/dev/null
check "admitted again after the measure job ended" '[ $? -eq 0 ]'

# 5. argument validation
"$GJ" --measure 10 --need 0.01G -- true 2>/dev/null
check "--measure below 60 s is rejected" '[ $? -eq 2 ]'
"$GJ" --filler --exclusive --need 0.01G -- true 2>/dev/null
check "--filler with --exclusive is rejected" '[ $? -eq 2 ]'
"$GJ" --cpus $(( $(nproc) + 1 )) --need 0.01G -- true 2>/dev/null
check "--cpus above the core count is rejected" '[ $? -eq 2 ]'

echo "smoke: $pass passed, $fail failed"
[ $fail -eq 0 ]
