#!/usr/bin/env bash
# Wait until another job ends, then run the tests and the full reproduction (O13.5).
# From implementacija/:
#
#   WAIT_PID=<pid> WAIT_MATCH='<text in its command line>' bash scripts/repro_after.sh
#
# Checks every CHECK_EVERY seconds (default 3600) whether WAIT_PID is still that
# process (the command line must contain WAIT_MATCH, so a reused pid does not count).
# When it is gone and MIN_START_GB of memory is available, runs pytest and, if the
# tests pass, CMD (default: JOBS=1 reproduce.sh tables) in its own process group.
# A guard stops only that process group if MemAvailable falls below GUARD_GB, so a
# job of another user is never starved. Log: LOG (default runs/repro-after.log),
# appended line by line.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

: "${WAIT_PID:?WAIT_PID is required}" "${WAIT_MATCH:?WAIT_MATCH is required}"
CHECK_EVERY="${CHECK_EVERY:-3600}"
MIN_START_GB="${MIN_START_GB:-36}"
GUARD_GB="${GUARD_GB:-4}"
LOG="${LOG:-runs/repro-after.log}"
PY="${VENV:-$HOME/.venvs/legal-clause-rag}/bin/python"
CMD="${CMD:-env JOBS=1 bash scripts/reproduce.sh tables}"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') repro-after: $*" >> "$LOG"; }
mem_gb() { awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo; }
waiting() { [ -r "/proc/$WAIT_PID/cmdline" ] && tr '\0' ' ' < "/proc/$WAIT_PID/cmdline" | grep -qF -- "$WAIT_MATCH"; }

log "start: waiting for pid $WAIT_PID ('$WAIT_MATCH'), check every ${CHECK_EVERY} s, start needs ${MIN_START_GB} GB, guard ${GUARD_GB} GB, command: $CMD"
while waiting || [ "$(mem_gb)" -lt "$MIN_START_GB" ]; do
  if waiting; then log "still running; $(mem_gb) GB available; next check in ${CHECK_EVERY} s"
  else log "job ended, but only $(mem_gb) GB available (need ${MIN_START_GB}); next check in ${CHECK_EVERY} s"; fi
  sleep "$CHECK_EVERY"
done
log "job ended; $(mem_gb) GB available"

if [ "${SKIP_TESTS:-0}" != 1 ]; then
  TLOG="runs/pytest-repro-after-$(date +%Y%m%d-%H%M%S).log"
  log "tests: $PY -m pytest -q (log $TLOG)"
  if ! "$PY" -m pytest -q > "$TLOG" 2>&1; then
    log "tests FAILED ($(tail -1 "$TLOG")); reproduction not started"; exit 1
  fi
  log "tests passed: $(tail -1 "$TLOG")"
fi

# setsid from a background job (no job control) does not fork, so $! is the new process group.
nice -n 10 setsid $CMD &
RPID=$!
log "started: pid/pgid $RPID"
last=0
while kill -0 "$RPID" 2>/dev/null; do
  m=$(mem_gb)
  if [ "$m" -lt "$GUARD_GB" ]; then
    log "LOW MEMORY: $m GB available; stopping process group $RPID (only this run)"
    kill -TERM -- "-$RPID" 2>/dev/null; sleep 30; kill -KILL -- "-$RPID" 2>/dev/null
    break
  fi
  if [ $((SECONDS - last)) -ge 300 ]; then log "running; $m GB available"; last=$SECONDS; fi
  sleep 10
done
wait "$RPID"; rc=$?
log "finished: exit $rc"
exit "$rc"
