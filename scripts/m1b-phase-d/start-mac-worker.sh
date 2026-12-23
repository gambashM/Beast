#!/usr/bin/env bash
# M1B Phase D — Mac RPC worker (owner-executed, macOS).
# Starts the previously validated ggml-rpc-server with the Mac tensor cache,
# plus a lightweight unified-memory/swap logger for Phase D observation.
# Ctrl+C stops both (trap below). Nothing else on the Mac is touched.
set -u

LLAMA_DIR="/Volumes/Work/Beast/llama.cpp"
CACHE_DIR="/Volumes/Work/Beast/cache"
LOG_DIR="/Volumes/Work/Beast/phase-d"
HOST="192.168.50.193"
PORT="50052"
DEVICE="MTL0"

mkdir -p "$CACHE_DIR" "$LOG_DIR"
STAMP="$(date -u +%Y%mdT%H%M%SZ)"
MON_LOG="$LOG_DIR/mac-monitor-$STAMP.log"
RPC_LOG="$LOG_DIR/rpc-server-$STAMP.log"

if [ ! -x "$LLAMA_DIR/build-beast/bin/ggml-rpc-server" ]; then
    echo "STOP: $LLAMA_DIR/build-beast/bin/ggml-rpc-server not found or not executable."
    echo "      Do NOT rebuild unnecessarily; verify the existing build first."
    exit 1
fi

# Lightweight monitor: unified memory pressure + swap growth every 5 s.
# Read-only observation; no interference with the RPC server.
(
    while true; do
        {
            echo "--- $(date -u +%H:%M:%S)"
            vm_stat | head -8
            sysctl vm.swapusage 2>/dev/null || true
            memory_pressure 2>/dev/null | head -3 || true
        } >> "$MON_LOG"
        sleep 5
    done
) &
MON_PID=$!

cleanup() {
    echo "stopping monitor $MON_PID"
    kill "$MON_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "starting rpc-server (log: $RPC_LOG, monitor: $MON_LOG)"
cd "$LLAMA_DIR" || exit 1
export LLAMA_CACHE="$CACHE_DIR"
caffeinate -i ./build-beast/bin/ggml-rpc-server \
    --host "$HOST" --port "$PORT" --device "$DEVICE" --cache 2>&1 | tee "$RPC_LOG"