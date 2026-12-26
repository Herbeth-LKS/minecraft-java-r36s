#!/usr/bin/env python3
"""Makes Horizon-Metrics.sh out of Horizon.sh: the same game with the same settings, measured.

Usage: make-script.py HORIZON.SH OUTPUT

Every change is a replacement that must be found exactly once, so a change to Horizon.sh that
breaks one stops here and not on the console.
"""
import sys

BEFORE_LOOP = r'''
# --- Metrics ----------------------------------------------------------------------------------
# Everything about the run goes to ports/horizon/metrics/runs/NUMBER-DATE: the game's own timeline
# (game.bin) and, from the collector, the processor (cpu.bin), the GPU (gpu.bin) and the system
# (system.txt). r36h/metrics/analyze.py reads them on a PC. About 10 MB a minute.
METRICS="$GAMEDIR/metrics"
chmod +x "$METRICS/horizon-official" "$METRICS/collector" 2>/dev/null
SAVED_KNOBS=""
knob() { # FILE VALUE: changed while the game runs, and put back
  [ -e "$1" ] || return 0
  SAVED_KNOBS="$SAVED_KNOBS $1=$(cat "$1")"
  echo "$2" | $ESUDO tee "$1" >/dev/null 2>&1
}
restore_knobs() {
  local p
  for p in $SAVED_KNOBS; do echo "${p#*=}" | $ESUDO tee "${p%%=*}" >/dev/null 2>&1; done
  SAVED_KNOBS=""
}
metrics_begin() { # before the game: the folder and what the game records itself
  local n
  n=$(ls "$METRICS/runs" 2>/dev/null | wc -l)
  RUN="$METRICS/runs/$(printf '%03d' $((n + 1)))-$(date +%Y%m%d-%H%M%S)"
  unset HORIZON_METRICS
  RUN_ON=0
  if [ "$(df -Pk "$GAMEDIR" | awk 'NR==2{print int($4/1024)}')" -lt 600 ]; then
    echo "metrics: less than 600 MB free on the card: nothing will be measured"
    return 0
  fi
  mkdir -p "$RUN" || return 0
  RUN_ON=1
  export HORIZON_METRICS="$RUN/game.bin"
  # The time of each pass on the GPU, by fences; the GL backend's summary, 1 frame in 8.
  export WGPU_GLES_GPU_TIME=10 WGPU_GLES_STATS=10
  # The kernel must not slow the profiler down when it finds it slow.
  knob /proc/sys/kernel/perf_cpu_time_max_percent 0
  {
    echo "=== $(date) mode $MODE"
    uname -a
    cat /proc/cmdline
    echo "--- cpu"
    grep . /sys/devices/system/cpu/cpu0/cpufreq/{scaling_available_frequencies,scaling_governor,cpuinfo_max_freq} \
      /sys/devices/system/cpu/cpu*/cpuidle/state*/{name,disable} 2>/dev/null
    echo "--- gpu and memory"
    grep . /sys/class/devfreq/*/{available_frequencies,governor,min_freq,max_freq} /sys/class/misc/mali0/device/gpuinfo 2>/dev/null
    echo "--- thermal"
    grep . /sys/class/thermal/thermal_zone*/{type,trip_point_*_temp,trip_point_*_type} 2>/dev/null
    echo "--- vm"
    grep . /proc/sys/vm/{swappiness,dirty_ratio,dirty_background_ratio,vfs_cache_pressure} /sys/block/zram0/comp_algorithm 2>/dev/null
    cat /proc/swaps /proc/meminfo
    echo "--- the card"
    mount | grep -E 'mmcblk|roms'
    grep . /sys/block/mmcblk*/queue/{scheduler,read_ahead_kb} 2>/dev/null
    echo "--- processes"
    ps -eo pid,ni,rss,time,comm --sort=-rss 2>/dev/null | head -n 40
    echo "--- the game's variables"
    env | grep -E '^(HORIZON|WGPU|WINIT|KMS|MESA|LD_)' | sort
  } > "$RUN/info.txt" 2>&1
  cp "$GAMEDIR/game/options.txt" "$RUN/options.txt" 2>/dev/null
  cp "$GAMEDIR/game/horizon-graphics.txt" "$RUN/horizon-graphics.txt" 2>/dev/null
}
metrics_collect() { # the game runs: the collector beside it
  COLLECTOR_PID=""
  [ "$RUN_ON" = 1 ] || return 0
  $ESUDO env GPU_COUNTERS_MARK="$METRICS/gpu-counters-starting" \
    "$METRICS/collector" "$GAME_PID" "$RUN" 250 100 20 > "$RUN/collector-errors.txt" 2>&1 &
    [ -n "$QUIET_CORES" ] && $ESUDO taskset -p 3 $! >/dev/null 2>&1
  COLLECTOR_PID=$!
}
metrics_end() { # the game ended: the collector ends by itself
  [ "$RUN_ON" = 1 ] || return 0
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    { [ -n "$COLLECTOR_PID" ] && kill -0 "$COLLECTOR_PID" 2>/dev/null; } || break
    sleep 1
  done
  restore_knobs
  cp "$HORIZON_HOME/logs/latest.log" "$RUN/game-log.txt" 2>/dev/null
  cp "$GAMEDIR/heat.txt" "$GAMEDIR/startup.json" "$RUN/" 2>/dev/null
  $ESUDO dmesg 2>/dev/null | tail -n +"$((DMESG_START + 1))" > "$RUN/dmesg.txt"
  echo "metrics: $(du -sm "$RUN" | cut -f1) MB in $RUN"
  cp "$GAMEDIR/log.txt" "$RUN/log.txt" 2>/dev/null
  sync
}
# ----------------------------------------------------------------------------------------------
for MODE in direct fence thread zeros finish; do
'''

CHANGES = [
    ('''Experimental port.
''', '''Experimental port.
# METRICS: made from Horizon.sh by r36h/metrics/make-script.py. The same game, worlds and settings,
# recording everything it does. A little heavier than the normal game: use it only to measure.
'''),
    ('chmod +x "$GAMEDIR/horizon-official"\n', ''),
    ('for MODE in direct fence thread zeros finish; do\n', BEFORE_LOOP.lstrip('\n')),
    ('restore() {\n', 'restore() {\n  restore_knobs\n'),
    ('  ./horizon-official "${ARGS[@]}" &\n  GAME_PID=$!\n',
     '  metrics_begin\n  ./metrics/horizon-official "${ARGS[@]}" &\n  GAME_PID=$!\n  metrics_collect\n'),
    ('  echo "=== $MODE: exited with code $RC ==="\n',
     '  echo "=== $MODE: exited with code $RC ==="\n  metrics_end\n'),
]


def main():
    source, output = sys.argv[1:3]
    text = open(source).read()
    for old, new in CHANGES:
        found = text.count(old)
        if found != 1:
            sys.exit(f"{source}: found {found} times, not once: {old!r}")
        text = text.replace(old, new)
    # The trap may run before the functions above exist.
    text = text.replace('  restore_knobs\n', '  command -v restore_knobs >/dev/null && restore_knobs\n', 1)
    open(output, 'w').write(text)


main()
