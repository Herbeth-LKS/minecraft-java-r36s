#!/usr/bin/env python3
"""Reads a run recorded by Horizon-Metrics.sh and says where its time, its CPU, its GPU and its
memory went.

Usage: analyze.py RUN_FOLDER [--symbols UNSTRIPPED_BINARY] [--all]

Only the part played is counted (in a world, no menu open, at the full frame rate) unless --all.
Times are seconds from the start of the game. Needs numpy.
"""
import bisect
import collections
import os
import re
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VBLANK = 1 / 60
FRAME_FIELDS = ("start interval cpu wait update tick encode sections chunks in_world playing "
                "limit yaw pitch x y z").split()


def title(text):
    print(f"\n== {text}")


def table(rows, head):
    rows = [[str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in rows + [head]) for i in range(len(head))]
    for r in [head] + rows:
        print("  " + "  ".join(c.ljust(w) if i == 0 else c.rjust(w)
                               for i, (c, w) in enumerate(zip(r, widths))))


def pct(values, *points):
    return [float(np.percentile(values, p)) for p in points] if len(values) else [0.0] * len(points)


def covered(at, spans):
    """Which moments lie in the (start, end) spans, which are in order and apart."""
    at = np.asarray(at, dtype=float)
    if not spans:
        return np.zeros(len(at), bool)
    starts, ends = np.array(spans).T
    i = np.searchsorted(starts, at, "right") - 1
    return (i >= 0) & (at < ends[np.maximum(i, 0)])


class Game:
    """game.bin: crates/horizon-client/src/metrics.rs."""

    def __init__(self, path):
        data = open(path, "rb").read()
        assert data[:8] == b"HZMETR01", path
        self.origin, self.unix = struct.unpack_from("<Qd", data, 8)
        self.names, self.steps, self.short, self.frames, self.gl = {}, [], [], [], []
        kinds = {2: ("<HHBQI", self.steps), 3: ("<HHQIII", self.short),
                 4: ("<Q16f", self.frames), 5: ("<HQQQ", self.gl)}
        kinds = {k: (struct.Struct(f), to) for k, (f, to) in kinds.items()}
        i = 24
        # A run cut short ends in the middle of a record.
        while i < len(data):
            kind = data[i]
            i += 1
            if kind == 1:
                if i + 4 > len(data):
                    break
                n, size = struct.unpack_from("<HH", data, i)
                self.names[n] = data[i + 4:i + 4 + size].decode(errors="replace")
                i += 4 + size
                continue
            form, to = kinds[kind]
            if i + form.size > len(data):
                break
            to.append(form.unpack_from(data, i))
            i += form.size
        self.frames = {f: c for f, c in zip(FRAME_FIELDS, np.array(self.frames or [[0] * 17]).T)}
        self.frames["start"] = self.frames["start"] / 1e6

    def events(self, name):
        """Start (s), length (ms) and value of every GL event of this name."""
        ids = {i for i, n in self.names.items() if n == name}
        rows = [((s - self.origin) / 1e9, d / 1e6, v) for n, s, d, v in self.gl if n in ids]
        return np.array(sorted(rows)).reshape(-1, 3)


class Cpu:
    """cpu.bin and threads.txt: collector.rs."""

    FORMATS = {1: "<QBHHQHQ7I", 2: "<BHQI", 3: "<QHHQHQ", 4: "<QHQHQHH", 5: "<QQB", 6: "<QB"}

    def __init__(self, folder, origin):
        self.threads, self.files = {}, {0xFFFF: "[kernel]", 0xFFFE: "?", 0xFFFD: "[other program]"}
        for line in open(f"{folder}/threads.txt", errors="replace"):
            f = line.rstrip("\n").split("\t")
            if f[0] == "thread" and len(f) >= 5:
                if f[4] or int(f[1]) not in self.threads:
                    self.threads[int(f[1])] = (f[2] == "game", f[4])
            elif f[0] == "file":
                self.files[int(f[1])] = f[2]
        data = open(f"{folder}/cpu.bin", "rb").read()
        i = data.index(b"\n") + 1
        self.counters = data[8:i - 1].decode().split()
        rows = {k: [] for k in self.FORMATS}
        forms = {k: struct.Struct(f) for k, f in self.FORMATS.items()}
        while i < len(data):
            form = forms[data[i]]
            if i + 1 + form.size > len(data):
                break
            rows[data[i]].append(form.unpack_from(data, i + 1))
            i += 1 + form.size
        at = lambda ns: (ns - origin) / 1e9
        self.samples = [(at(r[0]),) + r[1:] for r in rows[1]]
        self.runs = [(at(r[2]), r[3] / 1e6, r[0], r[1]) for r in rows[2]]
        self.faults = [(at(r[0]),) + r[1:] for r in rows[3]]
        self.copies = [(at(r[0]),) + r[1:] for r in rows[4]]
        self.lost = sum(r[1] for r in rows[5])
        self.rests, begun = [], None
        for ns, on in rows[6]:
            if on:
                begun = at(ns)
            elif begun is not None:
                self.rests.append((begun, at(ns)))
                begun = None
        if begun is not None:
            self.rests.append((begun, 1e12))

    def name(self, thread):
        game, name = self.threads.get(thread, (False, "?"))
        return name if game else f"({name})"


class Symbols:
    """Function names from the unstripped binary of the same build."""

    def __init__(self, path):
        self.at, self.names, self.loads = [], [], []
        if not path:
            return
        for line in subprocess.run(["readelf", "-lW", path], capture_output=True, text=True).stdout.splitlines():
            f = line.split()
            if f and f[0] == "LOAD":
                offset, address, _, size = (int(x, 16) for x in f[1:5])
                self.loads.append((offset, address, size))
        out = subprocess.run(["nm", "-nC", "--defined-only", path], capture_output=True, text=True).stdout
        for line in out.splitlines():
            f = line.split(" ", 2)
            if len(f) == 3 and f[1] in "tTwW":
                self.at.append(int(f[0], 16))
                self.names.append(re.sub(r"::h[0-9a-f]{16}$", "", f[2]))

    def name(self, file, offset):
        base = os.path.basename(file)
        if "horizon" in base and self.at:
            for start, address, size in self.loads:
                if start <= offset < start + size:
                    i = bisect.bisect_right(self.at, offset - start + address) - 1
                    if i >= 0:
                        return self.names[i][:110]
        return f"{base}+{offset:#x}"


def load_system(folder, origin):
    lines = open(f"{folder}/system.txt").read().split("\n")
    head = lines[0].split()
    rows = [l.split() for l in lines[1:]]
    data = np.array([[float(v) for v in r] for r in rows if len(r) == len(head)]).reshape(-1, len(head))
    system = {k: c for k, c in zip(head, data.T)}
    system["time"] = system["time_s"] - origin / 1e9
    return system


def load_gpu(folder, origin):
    """The counters of gpu.bin by name: a row each reading, summed over the shader cores."""
    path = f"{folder}/gpu.bin"
    if not os.path.exists(path):
        return None
    data = open(path, "rb").read()
    if len(data) < 12:
        return None
    size, = struct.unpack_from("<I", data, 8)
    count = (len(data) - 12) // (8 + size)
    if not count:
        return None
    raw = np.frombuffer(data, np.dtype([("time", "<u8"), ("n", "<u4", (size // 256, 64))]), count, 12)
    blocks = raw["n"].astype(float)
    layout = open(f"{HERE}/Mali-G31.xml").read()
    # Front end, tiler, memory system, then the shader cores.
    places = {"GPU Front-end": slice(0, 1), "Tiler": slice(1, 2), "Memory System": slice(2, 3),
              "Shader Core": slice(3, None)}
    gpu = {"time": (raw["time"].astype(np.int64) - origin) / 1e9, "cores": size // 256 - 3}
    for kind, body in re.findall(r'<CounterBlock type="([^"]+)".*?>(.*?)</CounterBlock>', layout, re.S):
        for name, index in re.findall(r'name="(\w+)" index="(\d+)"', body):
            gpu[name] = blocks[:, places[kind], int(index)].sum(axis=1)
    return gpu


def main():
    args = sys.argv[1:]
    symbols = None
    if "--symbols" in args:
        i = args.index("--symbols")
        symbols = args[i + 1]
        del args[i:i + 2]
    everything = "--all" in args
    folder = [a for a in args if not a.startswith("--")][0]
    symbols = Symbols(symbols)
    game = Game(f"{folder}/game.bin")
    frames = game.frames
    cpu = Cpu(folder, game.origin) if os.path.exists(f"{folder}/cpu.bin") else None
    system = load_system(folder, game.origin) if os.path.exists(f"{folder}/system.txt") else None
    gpu = load_gpu(folder, game.origin)

    # The stretches played: in a world, no menu, not at the idle limit, 3 s after they begin.
    on = (frames["in_world"] > 0) & (frames["playing"] > 0) & (frames["limit"] >= 60)
    if everything:
        on[:] = True
    played, begun = [], None
    for t, o in zip(frames["start"], on):
        if o and begun is None:
            begun = t
        if not o and begun is not None:
            played.append((begun, t))
            begun = None
    if begun is not None:
        played.append((begun, float(frames["start"][-1])))
    settle = 0 if everything else 3
    played = [(a + settle, b) for a, b in played if b - a > settle + 2]
    total = sum(b - a for a, b in played)
    print(f"run {os.path.basename(folder.rstrip('/'))}: {frames['start'][-1]:.0f} s, {total:.0f} s played, "
          f"{len(frames['start'])} frames; steps {len(game.steps)}, GL events {len(game.gl)}")
    if not played:
        sys.exit("nothing was played: --all reads the whole run")
    is_on = covered(frames["start"], played)

    title("What was seen: the screen's own vblanks")
    flips = game.events("flip")
    late = []
    if len(flips) > 1:
        seq = np.diff(flips[:, 2])
        ok = covered(flips[1:, 0], played) & covered(flips[:-1, 0], played) & (seq > 0) & (seq < 600)
        shown, passed = int(ok.sum()), int(seq[ok].sum())
        print(f"  {shown} new images in {passed} refreshes: {60 * shown / max(passed, 1):.2f} a second; "
              f"{100 * shown / max(passed, 1):.2f}% of the refreshes brought a new one")
        for n in range(2, 6):
            many = int(((seq == n) & ok).sum() if n < 5 else ((seq >= n) & ok).sum())
            print(f"  an image stayed {n}{'+' if n == 5 else ''} refreshes: {many} ({60 * many / total:.1f} a minute)")
        late = [(flips[i, 0], flips[i + 1, 0], int(seq[i])) for i in np.nonzero(ok & (seq > 1))[0]]
        seconds = collections.Counter(int(t) for t in flips[1:][ok][:, 0])
        rates = sorted(seconds.values())[1:-1] or [0]
        print("  images in a second: worst %d, 1%% worst %.0f, 5%% worst %.0f, median %.0f" %
              (rates[0], *pct(rates, 1, 5, 50)))
        if cpu and cpu.rests:
            rest = covered(flips[1:, 0], cpu.rests)
            for name, mask in (("with the profiler", ok & ~rest), ("with it resting", ok & rest)):
                print(f"  {name}: {60 * mask.sum() / max(seq[mask].sum(), 1):.2f} a second ({seq[mask].sum() / 60:.0f} s)")
    else:
        print("  no page flips were recorded")

    title("Frames, as the game's main thread sees them (ms)")
    rows = []
    for key in ("interval", "cpu", "wait", "update", "tick", "encode"):
        v = frames[key][is_on]
        rows.append([key, f"{v.mean():.2f}"] + [f"{p:.2f}" for p in pct(v, 50, 95, 99, 99.9)])
    for key in ("sections", "chunks"):
        v = frames[key][is_on]
        rows.append([key, f"{v.mean():.0f}"] + [f"{p:.0f}" for p in pct(v, 50, 95, 99, 99.9)])
    table(rows, ["", "mean", "median", "p95", "p99", "p99.9"])

    title("The GL backend and the GPU's passes (a frame, ms)")
    count = max(int(is_on.sum()), 1)
    by = collections.defaultdict(list)
    for n, s, d, v in game.gl:
        by[game.names[n]].append(((s - game.origin) / 1e9, d / 1e6, v))
    rows, totals = [], []
    for name, events in by.items():
        e = np.array(events)
        e = e[covered(e[:, 0], played)]
        if name.startswith("n "):
            if len(e):
                totals.append((name[2:], e[:, 2]))
        elif name != "flip" and len(e):
            rows.append((e[:, 1].sum() / count, name, len(e) / count, *pct(e[:, 1], 50, 99), e[:, 1].max()))
    rows.sort(reverse=True)
    table([[r[1], f"{r[0]:.2f}", f"{r[2]:.1f}", f"{r[3]:.2f}", f"{r[4]:.2f}", f"{r[5]:.1f}"] for r in rows[:30]],
          ["", "ms a frame", "times a frame", "median", "p99", "longest"])
    for name, v in totals:
        print(f"  {name}: mean {v.mean():.0f}, p99 {pct(v, 99)[0]:.0f}, most {v.max():.0f} a frame")

    title("The game's steps by thread (only those over 0.3% of the time played)")
    sums = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    step_at = np.array([s[3] / 1e6 for s in game.steps])
    for s, inside in zip(game.steps, covered(step_at, played)):
        if inside:
            e = sums[s[0], s[1]]
            e[0] += 1
            e[1] += s[4] / 1e3
            e[2] = max(e[2], s[4] / 1e3)
    short_at = np.array([s[2] / 1e6 for s in game.short])
    for s, inside in zip(game.short, covered(short_at, played)):
        if inside:
            e = sums[s[0], s[1]]
            e[0] += s[3]
            e[1] += s[4] / 1e3
            e[2] = max(e[2], s[5] / 1e3)
    rows = sorted(((v[1], k, v) for k, v in sums.items()), reverse=True)
    table([[f"{game.names[k[0]]}: {game.names[k[1]]}", f"{v[1] / total / 10:.1f}%", f"{v[1] / count:.2f}",
            f"{v[0] / total:.0f}", f"{v[2]:.1f}"] for ms, k, v in rows if ms / total / 10 > 0.3][:70],
          ["", "of the time", "ms a frame", "a second", "longest ms"])

    if cpu:
        measured = [(max(a, r0), min(b, r1)) for a, b in played
                    for r0, r1 in zip([-1e12] + [r[1] for r in cpu.rests], [r[0] for r in cpu.rests] + [1e12])
                    if min(b, r1) > max(a, r0)]
        # From when the collector began to when it ended.
        if cpu.samples:
            first, last = cpu.samples[0][0], cpu.samples[-1][0]
            measured = [(max(a, first), min(b, last)) for a, b in measured if min(b, last) > max(a, first)]
        time = max(sum(b - a for a, b in measured), 1e-9)
        title(f"Processor: {time:.0f} s of play profiled, {len(cpu.samples)} samples, {cpu.lost} records lost")
        runs = np.array(cpu.runs).reshape(-1, 4)
        runs = runs[covered(runs[:, 0], measured)]
        cores = int(max([r[2] for r in cpu.runs] + [0])) + 1
        print("  busy: " + ", ".join(f"core {c} {100 * runs[runs[:, 2] == c][:, 1].sum() / time:.0f}%" for c in range(cores)))
        inside = covered([s[0] for s in cpu.samples], measured)
        samples = [s for s, i in zip(cpu.samples, inside) if i]
        per = collections.defaultdict(lambda: np.zeros(7))
        for s in samples:
            per[s[2]] += s[7:14]
        rows = []
        for t in np.unique(runs[:, 3]):
            mine = runs[runs[:, 3] == t]
            c = per[int(t)]
            share = [mine[mine[:, 2] == k][:, 1].sum() / time * 100 for k in range(cores)]
            k_ins = max(c[1] / 1000, 1e-9)
            rows.append((mine[:, 1].sum() / time * 100, [
                cpu.name(int(t)), f"{mine[:, 1].sum() / time * 100:.1f}%", "/".join(f"{x:.0f}" for x in share),
                f"{len(mine) / time:.0f}", f"{c[1] / max(c[0], 1):.2f}", f"{c[2] / k_ins:.1f}", f"{c[3] / k_ins:.1f}",
                f"{c[5] / k_ins:.1f}", f"{c[6] / k_ins:.1f}", f"{c[4] / time / 1e6:.1f}"]))
        rows.sort(key=lambda r: -r[0])
        table([r[1] for r in rows[:32]], ["thread", "of a core", "by core", "runs/s", "IPC", "L1D/ki", "L2/ki", "L1I/ki", "br/ki", "Mbus/s"])
        print("  (IPC: instructions a cycle, 2 at the very best here; /ki: misses each 1000 instructions)")

        def places(which, what, only=None):
            tally = collections.Counter()
            weight = 0
            for s in samples:
                if only is None or s[2] in only:
                    w = s[7] or 1
                    weight += w
                    tally[which(s)] += w
            title(what)
            table([[k if isinstance(k, str) else " < ".join(k), f"{100 * n / max(weight, 1):.1f}%"]
                   for k, n in tally.most_common(28)], ["", "of the cycles"])

        file = lambda s: os.path.basename(cpu.files.get(s[3], "?"))
        where = lambda s: symbols.name(cpu.files.get(s[3], "?"), s[4])
        caller = lambda s: symbols.name(cpu.files.get(s[5], "?"), s[6])
        # Not the idle cores, thread 0 of any program.
        busy = {t for t in cpu.threads if cpu.threads[t][1] != "idle"}
        places(file, "Where the cycles go, by library", busy)
        places(where, "Where the cycles go, by function", busy)
        for r in rows[:4]:
            ids = {t for t in cpu.threads if cpu.name(t) == r[1][0]}
            places(lambda s: (where(s), caller(s)), f"Thread {r[1][0]}: function < its caller", ids)
        if cpu.copies:
            title("Large copies caught halfway (samples; bytes, from, to, caller)")
            tally = collections.Counter()
            for c, i in zip(cpu.copies, covered([c[0] for c in cpu.copies], played)):
                if i:
                    base = lambda n: os.path.basename(cpu.files.get(n, "?"))
                    tally[f"{cpu.name(c[1])}: {c[2] / 1024:.0f} KB {base(c[6])} -> {base(c[5])}, {symbols.name(cpu.files.get(c[3], '?'), c[4])}"] += 1
            table([[k, n] for k, n in tally.most_common(15)], ["", "samples"])
        title("Pages read back from the card (major faults)")
        faults = [f for f, i in zip(cpu.faults, covered([f[0] for f in cpu.faults], played)) if i]
        print(f"  {len(faults)} in play ({len(cpu.faults)} in the run)")
        tally = collections.Counter((cpu.name(f[1]), os.path.basename(cpu.files.get(f[4], "?"))) for f in faults)
        table([[f"{a}: {b}", n] for (a, b), n in tally.most_common(12)], ["", "pages"])

    if gpu:
        m = covered(gpu["time"], played)
        g = {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in gpu.items()}
        gaps = np.diff(gpu["time"], prepend=gpu["time"][0])[m]
        gaps = np.where(gaps < 0.5, gaps, 0.05)
        time = max(gaps.sum(), 1e-9)
        shown = 60.0
        if len(flips) > 1:
            shown = max(len(flips[covered(flips[:, 0], played)]) / total, 1e-9)
        title(f"GPU: {time:.0f} s of play counted, {gpu['cores']} shader cores, {shown:.1f} images a second")
        # Cycles of the GPU's clock that went by, from the clock the system reports.
        clock = 520e6
        if system is not None:
            clock = float(np.median(system["gpu_mhz"][covered(system["time"], played)])) * 1e6 or clock
        active = g["GPU_ACTIVE"].sum()
        of = lambda name, whole=None: 100 * g[name].sum() / max(whole or active, 1)
        cycles = clock * time
        print(f"  clock {clock / 1e6:.0f} MHz; busy {100 * active / cycles:.0f}% of the time, {active / time / shown / clock * 1e3:.2f} ms an image")
        print(f"  while busy: pixels (JS0) {of('JS0_ACTIVE'):.0f}%, vertices and tiling (JS1) {of('JS1_ACTIVE'):.0f}%, tiler {of('TILER_ACTIVE'):.0f}%, waiting for interrupts {of('IRQ_ACTIVE'):.0f}%")
        core = active * gpu["cores"]
        print(f"  shader cores: pixels {of('FRAG_ACTIVE', core):.0f}%, vertices {of('COMPUTE_ACTIVE', core):.0f}%, the engine running {of('EXEC_CORE_ACTIVE', core):.0f}%, starving {of('EXEC_INSTR_STARVING', core):.0f}%")
        each = lambda name: g[name].sum() / time / shown
        # 16 bytes a beat: the G31's bus.
        mb = lambda name: g[name].sum() * 16 / time / 1e6
        print(f"  memory: reads {mb('L2_EXT_READ_BEATS'):.0f} MB/s, writes {mb('L2_EXT_WRITE_BEATS'):.0f} MB/s ({(each('L2_EXT_READ_BEATS') + each('L2_EXT_WRITE_BEATS')) * 16 / 1e6:.2f} MB an image)")
        print(f"  memory held it back: reads refused {of('L2_EXT_AR_STALL'):.1f}% of the busy cycles, writes {of('L2_EXT_W_STALL'):.1f}%")
        answers = [g[k].sum() for k in ("L2_EXT_RRESP_0_127", "L2_EXT_RRESP_128_191", "L2_EXT_RRESP_192_255", "L2_EXT_RRESP_256_319", "L2_EXT_RRESP_320_383")]
        if sum(answers):
            print("  a read's answer took (cycles): " + ", ".join(f"{n} {100 * a / sum(answers):.0f}%" for n, a in zip(("<128", "128-191", "192-255", "256-319", "320-383"), answers)))
        rows = [[k, f"{each(k):,.0f}"] for k in ("TRIANGLES", "PRIM_VISIBLE", "PRIM_CULLED", "PRIM_CLIPPED", "PRIM_SAT_CULLED", "IDVS_POS_SHAD_REQ", "IDVS_VAR_SHAD_REQ", "VCACHE_HIT", "VCACHE_MISS", "FRAG_PTILES", "FRAG_WARPS", "FRAG_PARTIAL_WARPS", "FRAG_QUADS_RAST", "FRAG_QUADS_EZS_KILL", "FRAG_LZS_KILL", "QUAD_FPK_KILLER", "FRAG_TRANS_ELIM", "EXEC_INSTR_COUNT", "TEX_FILT_NUM_OPERATIONS", "TEX_DFCH_NUM_PASSES", "TEX_DFCH_NUM_PASSES_MISS", "VARY_SLOT_16", "VARY_SLOT_32", "LS_MEM_READ_FULL", "LS_MEM_READ_SHORT", "LS_MEM_WRITE_FULL", "LS_MEM_WRITE_SHORT", "BEATS_RD_FTC_EXT", "BEATS_RD_LSC_EXT", "BEATS_RD_TEX_EXT", "BEATS_RD_OTHER", "BEATS_WR_LSC_WB", "BEATS_WR_TIB", "MMU_REQUESTS", "MMU_TABLE_READS_L3")]
        table(rows, ["the Mali's counters", "an image"])

    if system:
        m = covered(system["time"], played)
        title("The system in play")
        rows = []
        for k in ("cpu_mhz", "cpu_max_mhz", "gpu_mhz", "gpu_load", "ddr_mhz", "ddr_load", "battery_ma",
                  "MemFree_kb", "MemAvailable_kb", "Cached_kb", "AnonPages_kb", "SwapFree_kb", "zram_data_kb",
                  "zram_used_kb", "gpu_pages", "game_rss_kb", "game_swap_kb", "game_threads"):
            v = system[k][m]
            if len(v):
                rows.append([k] + [f"{x:.0f}" for x in (v.min(), v.mean(), v.max())])
        for k in sorted(k for k in system if k.startswith("temp")):
            v = system[k][m]
            rows.append([k] + [f"{x:.1f}" for x in (v.min(), v.mean(), v.max())])
        table(rows, ["", "least", "mean", "most"])
        rows = []
        change = lambda k: float(np.diff(system[k])[m[1:] & m[:-1]].sum())
        for k in ("interrupts", "switches", "pgfault", "pgmajfault", "pswpin", "pswpout", "pgscan", "allocstall",
                  "mmc_read_sectors", "mmc_written_sectors", "mmc_busy_ms", "game_minflt", "game_majflt"):
            rows.append([k, f"{change(k) / total:.1f}"])
        table(rows, ["a second", ""])

    # Beside each late image, what was out of the ordinary while it was made.
    title(f"Late images: {len(late)}. What stood out in the 60 ms before each")
    if late:
        base = {k: pct(frames[k][is_on], 90)[0] for k in ("cpu", "update", "tick", "encode")}
        heavy = {}
        for name in ("submit", "image wait", "fence wait", "map", "buffers"):
            e = np.array(by.get(name, [])).reshape(-1, 3)
            e = e[covered(e[:, 0], played)]
            heavy[name] = (e, pct(e[:, 1], 90)[0] if len(e) else 0)
        ticks = sorted((s[3] / 1e6, s[4] / 1e3) for s in game.steps if game.names[s[1]] == "tick" and s[4] > 25000)
        tally, examples = collections.Counter(), []
        slow = sorted((s[3] / 1e6, s[4] / 1e3, f"{game.names[s[0]]}: {game.names[s[1]]}") for s in game.steps if s[4] > 12000)
        slow_at = [s[0] for s in slow]
        steps = collections.Counter()
        fault_at = sorted(f[0] for f in cpu.faults) if cpu else []
        for a, b, n in late:
            begin, why = b - 0.060 - (n - 2) * VBLANK, []
            f = (frames["start"] >= begin) & (frames["start"] < b)
            for k in base:
                if f.any() and frames[k][f].max() > max(1.5 * base[k], 3):
                    why.append(f"main thread: {k}")
            for name, (e, usual) in heavy.items():
                near = e[(e[:, 0] + e[:, 1] / 1e3 >= begin) & (e[:, 0] < b)]
                if len(near) and near[:, 1].max() > max(1.5 * usual, 3):
                    why.append(f"GL: {name}")
            if any(t < b and t + d / 1e3 > begin for t, d in ticks):
                why.append("a server tick over 25 ms")
            if bisect.bisect(fault_at, b) - bisect.bisect(fault_at, begin) > 0:
                why.append("pages read from the card")
            for s in slow[bisect.bisect(slow_at, begin):bisect.bisect(slow_at, b)]:
                steps[s[2]] += 1
            tally.update(why or ["nothing recorded stands out"])
            examples.append((n, a, why))
        table([[k, n, f"{100 * n / len(late):.0f}%"] for k, n in tally.most_common()], ["", "images", "of them"])
        print("  steps over 12 ms that began then:")
        table([[k, n] for k, n in steps.most_common(20)], ["", "times"])
        print("  the longest:")
        for n, a, why in sorted(examples, reverse=True)[:15]:
            print(f"    {n} refreshes at {a:.1f} s: {'; '.join(why) or '-'}")


main()
