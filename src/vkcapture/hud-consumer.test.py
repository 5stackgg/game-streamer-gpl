#!/usr/bin/env python3
import fcntl
import functools
import json
import mmap
import os
import random
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

CONSUMER = sys.argv[1] if len(sys.argv) > 1 else "/tmp/vkcapture-consumer"
# HUD_TEST_GPU=1 blends on the GPU (NVIDIA only): CI has none, so run it by hand in a streamer pod.
GPU = os.environ.get("HUD_TEST_GPU") == "1"
FPS = 30
TILE = 32
BIG = (160, 72, 0xAA)
SMALL = (96, 64, 0xBB)
XRGB8888 = 0x34325258
XBGR8888 = 0x34324258
MAGIC_R = 0x5A


def fail(msg):
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


@functools.lru_cache(maxsize=None)
def frame_bytes(fid, geom):
    w, h, marker = geom
    px = bytearray(random.Random(fid * 7919 + w).randbytes(w * h * 4))
    px[3::4] = bytes([marker]) * (w * h)
    px[0:4] = bytes([fid & 0xFF, (fid >> 8) & 0xFF, MAGIC_R, marker])
    return bytes(px)


def coverage_bytes(w, h):
    tiles = ((w + TILE - 1) // TILE) * ((h + TILE - 1) // TILE)
    return (tiles + 63) // 64 * 8


class Hud:
    def __init__(self, seed, geom):
        w, h, _ = geom
        rng = random.Random(seed)
        tx_n, ty_n = (w + TILE - 1) // TILE, (h + TILE - 1) // TILE
        self.tiles = sorted({(tx, ty) for tx in range(tx_n) for ty in range(ty_n) if (tx, ty) != (0, 0) and rng.random() < 0.45} | {(tx_n - 1, ty_n - 1)})
        self.px = bytearray(w * h * 4)
        self.cov = bytearray(coverage_bytes(w, h))
        for tx, ty in self.tiles:
            bit = ty * tx_n + tx
            self.cov[bit >> 3] |= 1 << (bit & 7)
            for y in range(ty * TILE, min(h, (ty + 1) * TILE)):
                for x in range(tx * TILE, min(w, (tx + 1) * TILE)):
                    if rng.random() < 0.2:
                        continue
                    a = rng.randrange(256)
                    i = (y * w + x) * 4
                    self.px[i:i + 4] = bytes([rng.randrange(a + 1), rng.randrange(a + 1), rng.randrange(a + 1), a])
        self.geom = geom

    def over(self, base):
        w, h, _ = self.geom
        out = bytearray(base)
        src = self.px
        for tx, ty in self.tiles:
            for y in range(ty * TILE, min(h, (ty + 1) * TILE)):
                for x in range(tx * TILE, min(w, (tx + 1) * TILE)):
                    i = (y * w + x) * 4
                    if src[i:i + 4] == b"\0\0\0\0":
                        continue
                    ia = 255 - src[i + 3]
                    for c in range(4):
                        t = out[i + c] * ia + 128
                        v = src[i + c] + ((t + (t >> 8)) >> 8)
                        out[i + c] = 255 if v > 255 else v
        return bytes(out)


class Layer:
    def __init__(self, paced=False, fps=FPS):
        self.paced, self.fps, self.skip = paced, fps, paced
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        deadline = time.time() + 20
        while True:
            try:
                self.sock.connect("\0/com/obsproject/vkcapture")
                break
            except OSError:
                if time.time() > deadline:
                    fail("the consumer never listened for the capture layer")
                time.sleep(0.1)
        self.sock.sendall(struct.pack("<B48s79s", 10, b"cs2", b"\0" * 79))
        data, fds, _, _ = socket.recv_fds(self.sock, 32, 2)
        if len(data) != 32 or data[20] != 1 or not fds:
            fail(f"control message without a present signal: {data!r} fds={fds}")
        self.efd = fds[0]
        self.ack = fds[1] if len(fds) > 1 else None
        self.pokes = 0
        self.mem = None

    def texture(self, geom, fid, fourcc=XRGB8888):
        w, h, _ = geom
        fd = os.memfd_create("cs2-image")
        os.ftruncate(fd, w * h * 4)
        self.mem = mmap.mmap(fd, w * h * 4)
        self.mem[:] = frame_bytes(fid, geom)
        self.geom = geom
        strides = (w * 4, 0, 0, 0)
        offsets = (0, 0, 0, 0)
        modifier, winid, flip, color_space, pace_fps, frame_ack, pace_skip, opaque_fd, mem_size = 0, 0, 0, 0, self.fps * self.paced, 1, int(self.skip), 0, 0
        td = struct.pack("<BBiii4i4iQIBIBBBBQ53s", 11, 1, w, h, fourcc, *strides, *offsets, modifier, winid, flip,
                         color_space, pace_fps, frame_ack, pace_skip, opaque_fd, mem_size, b"\0" * 53)
        assert len(td) == 128
        socket.send_fds(self.sock, [td], [fd])
        # A consumer that cannot import this image asks again, for the host-mapped one.
        if GPU and select.select([self.sock], [], [], 0.3)[0]:
            _, again, _, _ = socket.recv_fds(self.sock, 32, 2)
            for old in again:
                os.close(old)
            socket.send_fds(self.sock, [td], [fd])
        os.close(fd)
        time.sleep(0.3)

    def present(self, fid):
        self.mem[:] = frame_bytes(fid, self.geom)
        os.write(self.efd, struct.pack("<Q", 1))
        self.pokes += 1
        self.wait_read()
        time.sleep(1 / FPS)

    # Without the handoff nothing else stops this drawing over a frame a busy machine's
    # consumer has not copied yet. It takes the poke first, then copies.
    def wait_read(self):
        deadline = time.monotonic() + 3
        while select.select([self.efd], [], [], 0)[0]:
            if time.monotonic() > deadline:
                fail("the consumer never took a present")
            time.sleep(0.001)
        time.sleep(0.005)

    def restart_grid(self):
        self.anchor = time.monotonic()
        self.slot = 0

    def paced_present(self, fid):
        at = self.anchor + (self.slot + 1) / self.fps
        time.sleep(max(0, at - time.monotonic()))
        slot = max(self.slot + 1, int((time.monotonic() - self.anchor) * self.fps))
        self.mem[:] = frame_bytes(fid, self.geom)
        os.write(self.efd, struct.pack("<Q", slot - self.slot))
        self.pokes += slot - self.slot
        self.slot = slot

    def acked(self):
        last = 0
        os.set_blocking(self.ack, False)
        while True:
            try:
                b = os.read(self.ack, 8)
            except BlockingIOError:
                return last
            if len(b) != 8:
                return last
            last = struct.unpack("<Q", b)[0]


class Producer:
    def __init__(self, sock_path, geom, index=2):
        self.sock_path = sock_path
        self.index = index
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.sock.connect(sock_path)
        self.beating = True
        self.alive = True
        self.seq = 0
        self.attach(geom)
        self.thread = threading.Thread(target=self.beat, daemon=True)
        self.thread.start()

    def attach(self, geom):
        w, h, _ = geom
        cov = coverage_bytes(w, h)
        size = 4096 + 4 * (w * h * 4 + cov)
        fd = os.memfd_create("hud-layer", os.MFD_ALLOW_SEALING)
        os.ftruncate(fd, size)
        mem = mmap.mmap(fd, size)
        self.pix_off = [4096 + i * w * h * 4 for i in range(4)]
        self.cov_off = [4096 + 4 * w * h * 4 + i * cov for i in range(4)]
        struct.pack_into("<8sIIIIIIII", mem, 0, b"5SHUDSF1", 1, self.index, w, h, w * 4, TILE, 4, cov)
        struct.pack_into("<QQ", mem, 40, time.clock_gettime_ns(time.CLOCK_MONOTONIC), 0)
        struct.pack_into("<4I", mem, 56, *([0xFFFFFFFF] * 4))
        struct.pack_into("<4Q", mem, 72, *self.pix_off)
        struct.pack_into("<4Q", mem, 104, *self.cov_off)
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL)
        self.mem = mem
        self.geom = geom
        msg = json.dumps({"t": "layer", "index": self.index, "width": w, "height": h}).encode()
        socket.send_fds(self.sock, [msg], [fd])
        os.close(fd)

    def size(self, timeout=5):
        self.sock.settimeout(timeout)
        try:
            return json.loads(self.sock.recv(512))
        finally:
            self.sock.settimeout(None)

    def beat(self):
        while self.alive:
            if self.beating:
                struct.pack_into("<Q", self.mem, 40, time.clock_gettime_ns(time.CLOCK_MONOTONIC))
            time.sleep(0.05)

    def publish(self, hud):
        newest, = struct.unpack_from("<Q", self.mem, 48)
        lanes = struct.unpack_from("<4I", self.mem, 56)
        slot = next(s for s in range(4) if (newest == 0 or newest & 3 != s) and s not in lanes)
        self.mem[self.pix_off[slot]:self.pix_off[slot] + len(hud.px)] = hud.px
        self.mem[self.cov_off[slot]:self.cov_off[slot] + len(hud.cov)] = hud.cov
        self.seq += 1
        struct.pack_into("<Q", self.mem, 48, (self.seq << 2) | slot)

    def crash(self):
        self.alive = False
        self.sock.close()


def start(tmp, env_extra, sink="filesink location={out} sync=false"):
    out = os.path.join(tmp, "out.raw")
    log = open(os.path.join(tmp, "consumer.log"), "w")
    env = {k: v for k, v in os.environ.items() if not k.startswith("VKCAP_")}
    env.update({"VKCAP_FPS": str(FPS)})
    env.update(env_extra)
    download = ""
    if GPU:
        env["VKCAP_ZEROCOPY"] = "1"
        download = "cudadownload ! video/x-raw ! "
    proc = subprocess.Popen([CONSUMER, "appsrc name=vksrc ! " + download + sink.format(out=out)], env=env, stderr=log)
    return proc, out, log


def stop(proc, log):
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        fail("the consumer did not finish on SIGINT")
    log.close()


def frames(path):
    data = open(path, "rb").read()
    pos = 0
    while pos + 4 <= len(data):
        marker = data[pos + 3]
        geom = BIG if marker == BIG[2] else SMALL if marker == SMALL[2] else None
        if geom is None or data[pos + 2] != MAGIC_R:
            fail(f"frame at byte {pos} has no id pixel")
        size = geom[0] * geom[1] * 4
        if pos + size > len(data):
            break
        fr = data[pos:pos + size]
        yield fr[0] | (fr[1] << 8), geom, fr
        pos += size


def classify(path, huds):
    seen = []
    cache = {}
    for fid, geom, fr in frames(path):
        base = frame_bytes(fid, geom)
        state = None
        if fr == base:
            state = "clean"
        else:
            for name, hud in huds.items():
                if hud.geom != geom:
                    continue
                key = (fid, name)
                if key not in cache:
                    cache[key] = hud.over(base)
                if fr == cache[key]:
                    state = name
                    break
        if state is None:
            fail(f"frame {fid} at {geom[0]}x{geom[1]} matches no expected blend (blended twice or torn)")
        seen.append((fid, geom, state))
    return seen


def states_of(seen, fid):
    return "".join({"clean": "c", "v1": "1", "v2": "2", "v3": "3", "v4": "4"}[s] for f, _, s in seen if f == fid)


def expect(seen, ids, pattern, what):
    for fid in ids:
        got = states_of(seen, fid)
        if not re.fullmatch(pattern, got):
            fail(f"{what}: frame {fid} went {got!r}, expected /{pattern}/")


def inert_without_the_env():
    with tempfile.TemporaryDirectory() as tmp:
        proc, out, log = start(tmp, {})
        layer = Layer()
        layer.texture(BIG, 0)
        for fid in range(1, 16):
            layer.present(fid)
        time.sleep(0.3)
        stop(proc, log)
        seen = classify(out, {})
        missing = [f for f in range(1, 16) if not states_of(seen, f)]
        if missing:
            fail(f"frames {missing} never came out")
        if os.path.exists(os.path.join(tmp, "surface.sock")):
            fail("a socket appeared without VKCAP_HUD_SURFACES")
        print(f"  no env: {len(seen)} frames, every one byte-identical to cs2's")


def blends_layers():
    with tempfile.TemporaryDirectory() as tmp:
        sock_path = os.path.join(tmp, "surface.sock")
        ctl = os.path.join(tmp, "hud-visible")
        snap = os.path.join(tmp, "snap.raw")
        open(ctl, "w").write("1\n")
        proc, out, log = start(tmp, {
            "VKCAP_HUD_SURFACES": sock_path,
            "VKCAP_HUD_CTL": ctl,
            "VKCAP_IDLE_FILL": "1",
            "VKCAP_FRAME_ACK": "1",
            "VKCAP_SNAPSHOT": snap,
        })
        huds = {"v1": Hud(1, BIG), "v2": Hud(2, BIG), "v3": Hud(3, BIG), "v4": Hud(4, SMALL)}
        layer = Layer()
        layer.texture(BIG, 0)
        for fid in range(1, 11):
            layer.present(fid)

        hud = Producer(sock_path, BIG)
        if hud.size() != {"t": "size", "width": BIG[0], "height": BIG[1]}:
            fail("the producer was not told the capture size")
        hud.publish(huds["v1"])
        for fid in range(11, 31):
            layer.present(fid)
        time.sleep(0.3)
        hud.publish(huds["v2"])
        time.sleep(0.3)

        open(ctl, "w").write("0\n")
        time.sleep(0.4)
        for fid in range(31, 41):
            layer.present(fid)
        time.sleep(0.3)
        open(ctl, "w").write("1\n")
        time.sleep(0.4)
        for fid in range(41, 51):
            layer.present(fid)

        open(snap + ".req", "w").close()
        for fid in range(51, 56):
            layer.present(fid)
        hud.beating = False
        time.sleep(2.4)
        for fid in range(56, 61):
            layer.present(fid)
        hud.beating = True
        time.sleep(0.3)
        for fid in range(61, 66):
            layer.present(fid)

        hud.crash()
        time.sleep(0.15)
        for fid in range(66, 71):
            layer.present(fid)

        hud = Producer(sock_path, BIG)
        hud.size()
        hud.publish(huds["v3"])
        for fid in range(71, 76):
            layer.present(fid)
        layer.texture(SMALL, 75)
        if hud.size() != {"t": "size", "width": SMALL[0], "height": SMALL[1]}:
            fail("the producer was not told the new capture size")
        for fid in range(76, 81):
            layer.present(fid)
        hud.attach(SMALL)
        hud.size()
        hud.publish(huds["v4"])
        for fid in range(81, 86):
            layer.present(fid)
        time.sleep(0.3)
        acked = layer.acked()
        stop(proc, log)
        hud.crash()

        logtext = open(os.path.join(tmp, "consumer.log")).read()
        seen = classify(out, huds)
        expect(seen, range(1, 11), r"c+", "before any producer")
        expect(seen, range(11, 30), r"1+", "with the HUD")
        expect(seen, [30], r"1{2,}2{2,}c*", "repeats while cs2 is silent")
        expect(seen, range(31, 40), r"c+", "hidden")
        expect(seen, [40], r"c{2,}2+", "repeats while hidden, then shown")
        expect(seen, range(41, 55), r"2+", "shown again")
        expect(seen, [55], r"2+c+", "heartbeat stopped")
        expect(seen, range(56, 60), r"c+", "stale heartbeat")
        expect(seen, [60], r"c+2+", "heartbeat back")
        expect(seen, range(61, 65), r"2+", "heartbeat back")
        expect(seen, [65], r"2+c*", "producer crash")
        expect(seen, range(66, 71), r"c+", "after the crash")
        expect(seen, range(71, 75), r"3+", "a new producer")
        expect(seen, range(76, 80), r"c+", "frame size changed, layer still at the old size")
        expect(seen, range(81, 86), r"4+", "layer at the new size")
        fillers = len(states_of(seen, 30)) - 1
        if fillers < 10:
            fail(f"only {fillers} repeats in 0.6 s of silence")
        if len(states_of(seen, 75)) > 5:
            fail(f"the old-size frame was repeated {len(states_of(seen, 75))} times after the size changed")
        first_small = next(i for i, (_, g, _) in enumerate(seen) if g == SMALL)
        if any(g == BIG for _, g, _ in seen[first_small:]):
            fail("an old-size frame came out after the size changed")
        if acked != layer.pokes:
            fail(f"the layer was acked {acked} of {layer.pokes} presents")
        if not os.path.exists(snap):
            fail("no snapshot was written")
        dims = open(snap + ".dims").read().split()
        shot = open(snap, "rb").read()
        if dims != [str(BIG[0]), str(BIG[1])] or len(shot) != BIG[0] * BIG[1] * 4:
            fail(f"snapshot has the wrong size: {dims} {len(shot)}")
        if not any(shot == huds["v2"].over(frame_bytes(f, BIG)) for f in range(50, 56)):
            fail("the snapshot is not the blended frame")
        for needle in ("hud layers: listening on", "hud layer 2 attached", "hud layers hidden", "hud layers shown", "hud layer 2 dropped: producer closed its socket", "the held frame is dropped"):
            if needle not in logtext:
                fail(f"consumer log lacks {needle!r}")
        print(f"  with layers: {len(seen)} frames, {fillers} repeats while cs2 was silent, all {layer.pokes} presents acked")


def black_frame(geom):
    w, h, marker = geom
    return bytes([0, 0, 0, marker]) * (w * h)


def holds_black_frames_with_the_hud():
    with tempfile.TemporaryDirectory() as tmp:
        sock_path = os.path.join(tmp, "surface.sock")
        proc, out, log = start(tmp, {"VKCAP_HUD_SURFACES": sock_path})
        hud_a, hud_b = Hud(11, BIG), Hud(12, BIG)
        layer = Layer()
        layer.texture(BIG, 0)
        hud = Producer(sock_path, BIG)
        hud.size()
        hud.publish(hud_a)
        layer.present(1)
        layer.present(2)

        def black():
            layer.mem[:] = black_frame(BIG)
            os.write(layer.efd, struct.pack("<Q", 1))
            time.sleep(1 / FPS)

        for _ in range(5):
            black()
        hud.publish(hud_b)
        for _ in range(5):
            black()
        layer.present(3)
        time.sleep(0.2)
        stop(proc, log)
        hud.crash()
        seen = classify(out, {"v1": hud_a, "v2": hud_b})
        expect(seen, [2], r"1{3,}2{3,}", "a black reload frame holds the last frame under the HUD of the moment")
        expect(seen, [3], r"2+", "the next real frame")


def swaps_formats_without_blending_the_old_one():
    with tempfile.TemporaryDirectory() as tmp:
        sock_path, snap = os.path.join(tmp, "surface.sock"), os.path.join(tmp, "snap.raw")
        proc, out, log = start(tmp, {"VKCAP_HUD_SURFACES": sock_path, "VKCAP_IDLE_FILL": "1", "VKCAP_SNAPSHOT": snap})
        hud_a = Hud(21, BIG)
        layer = Layer()
        layer.texture(BIG, 0, fourcc=XBGR8888)
        hud = Producer(sock_path, BIG)
        hud.size()
        hud.publish(hud_a)
        layer.present(1)
        layer.present(2)
        open(snap + ".req", "w").close()
        time.sleep(0.6)
        layer.present(3)
        time.sleep(0.3)
        raw = open(snap, "rb").read() if os.path.exists(snap) else b""
        want = {bytes(b for i in range(0, len(f), 4) for b in (f[i + 2], f[i + 1], f[i], f[i + 3])) for f in (frame_bytes(2, BIG), frame_bytes(3, BIG))}
        layer.texture(BIG, 4)
        time.sleep(0.3)
        layer.present(5)
        layer.present(6)
        time.sleep(0.2)
        stop(proc, log)
        hud.crash()
        seen = classify(out, {"v1": hud_a})
        expect(seen, [1, 2, 3], r"c+", "an RGBx frame is never blended")
        expect(seen, [5, 6], r"1+", "a BGRx frame is")
        if raw not in want:
            fail("the snapshot of an RGBx swapchain is not BGRx")


def acks_before_the_blend():
    with tempfile.TemporaryDirectory() as tmp:
        sock_path = os.path.join(tmp, "surface.sock")
        proc, out, log = start(tmp, {"VKCAP_HUD_SURFACES": sock_path, "VKCAP_FRAME_ACK": "1"})
        layer = Layer()
        layer.texture(BIG, 0)
        hud = Producer(sock_path, BIG)
        hud.size()
        hud.publish(Hud(31, BIG))
        layer.present(1)
        time.sleep(1.5)
        os.set_blocking(layer.ack, False)
        while True:
            try:
                os.read(layer.ack, 8)
            except BlockingIOError:
                break
        worst = 0
        for fid in range(2, 6):
            layer.mem[:] = frame_bytes(fid, BIG)
            t0 = time.monotonic()
            os.write(layer.efd, struct.pack("<Q", 1))
            if not select.select([layer.ack], [], [], 3)[0]:
                fail("no ack")
            worst = max(worst, time.monotonic() - t0)
            os.read(layer.ack, 8)
            time.sleep(1)
        stop(proc, log)
        hud.crash()
    print(f"  with a blend that takes 300 ms, the ack takes {worst * 1000:.0f} ms")
    if worst > 0.15:
        fail(f"the ack waited {worst * 1000:.0f} ms for the blend")


class Stamps:
    def __init__(self, path):
        self.path, self.pos, self.first, self.last = path, 0, None, None
        self.count, self.longest, self.behind, self.lead = 0, 0.0, None, 0.0

    def look(self, warming=False):
        if not os.path.exists(self.path):
            return
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        at = 0
        while at + 62 <= len(data):
            kind, length, pts = struct.unpack_from(">HIQ", data, at + 4)
            if at + 62 + length > len(data):
                break
            if kind == 1:
                if self.last is not None:
                    if pts <= self.last:
                        fail(f"a stamp went back or repeated ({self.last} then {pts})")
                    self.longest = max(self.longest, (pts - self.last) / 1e9)
                self.first = pts if self.first is None else self.first
                self.last, self.count = pts, self.count + 1
            at += 62 + length
        self.pos += at
        if self.last is None:
            return
        behind = time.monotonic() - (self.last - self.first) / 1e9
        if warming or self.behind is None:
            self.behind = behind if self.behind is None else min(self.behind, behind)
        self.lead = max(self.lead, self.behind - behind)


def live(name, lead_frames, script, reanchors=None, filled=None, stall=0.5):
    fps = 60
    with tempfile.TemporaryDirectory() as tmp:
        proc, out, log = start(tmp, {
            "VKCAP_FPS": str(fps),
            "VKCAP_HUD_SURFACES": os.path.join(tmp, "surface.sock"),
            "VKCAP_IDLE_FILL": "1",
            "VKCAP_FRAME_PTS": "1",
            "VKCAP_PACE_FPS": str(fps),
            "VKCAP_PACE_SKIP": "1",
        }, sink="gdppay ! filesink location={out} sync=false buffer-mode=2")
        layer = Layer(paced=True, fps=fps)
        layer.texture(SMALL, 0)
        layer.restart_grid()
        stamps = Stamps(out)
        began = time.monotonic()
        for fid in range(1, 91):
            layer.paced_present(fid)
            time.sleep(0.004)
            stamps.look(warming=True)

        def put_back():
            text = open(os.path.join(tmp, "consumer.log")).read()
            return text.count("re-anchored") + text.count("slewing back")

        def rest(seconds):
            before, back = None, time.monotonic() + seconds
            while time.monotonic() < back:
                if before is None and back - time.monotonic() < seconds - 0.1:
                    before = put_back()
                time.sleep(min(0.01, max(0, back - time.monotonic())))
                stamps.look()
            if seconds >= 1 and put_back() != before:
                fail(f"{name}: the stamps were put back on the clock during a silence")

        def present(n=1):
            for _ in range(n):
                live.fid += 1
                layer.paced_present(live.fid)
                stamps.look()

        live.fid = 91
        script(layer, proc, rest, present)
        covered = stamps.count / ((time.monotonic() - began) * fps)
        stop(proc, log)
        logtext = open(os.path.join(tmp, "consumer.log")).read()
        if "grid pacing ENGAGED" not in logtext:
            fail("the live timing path was not engaged")
        moved = put_back()
        print(f"  {name}: {stamps.count} stamps, one for {covered * 100:.0f}% of the slots, lead {stamps.lead * fps:.1f} frames, longest step {stamps.longest * 1000:.0f} ms, put back on the clock {moved} times")
        if stamps.lead * fps > lead_frames + 0.6:
            fail(f"{name}: the stamps ran {stamps.lead * fps:.1f} frames ahead of the clock")
        if stamps.longest > stall:
            fail(f"{name}: the stream stalled for {stamps.longest * 1000:.0f} ms")
        if reanchors is not None and moved > reanchors:
            fail(f"{name}: the stamps had to be put back on the clock {moved} times")
        if filled is not None and covered < filled:
            fail(f"{name}: only {covered * 100:.0f}% of the slots have a frame of their own")


def traffic(seconds, gap):
    def script(layer, proc, rest, present):
        rng = random.Random(5)
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            rest(gap(rng))
            present()
    return script


def map_loads(layer, proc, rest, present):
    rng = random.Random(5)
    for _ in range(6):
        present(40)
        rest(rng.uniform(1.5, 2.5))
        layer.restart_grid()


def swapchain_rebuilds(layer, proc, rest, present):
    for _ in range(25):
        present(20)
        rest(0.4)
        layer.restart_grid()


def a_consumer_that_stalls_on_a_poke(layer, proc, rest, present):
    for _ in range(12):
        present(40)
        proc.send_signal(signal.SIGSTOP)
        present()
        rest(0.12)
        proc.send_signal(signal.SIGCONT)
        rest(0.02)


# One swapchain rebuilt within two slots leaves the stamps 1.5 slots behind: too little to
# put back, and more than enough for a silence's repeats to be taken for lag.
def silences_after_stamps_fell_behind(layer, proc, rest, present):
    for _ in range(6):
        present(45)
        rest(0.025)
        layer.restart_grid()
        present(40)
        rest(2)


# The size changes and cs2 is silent before its next frame: there is nothing to repeat, so
# no slot may be taken for filled, or the next frame's stamp falls behind by the silence.
def a_silence_with_no_frame_to_repeat(layer, proc, rest, present):
    for geom in (BIG, SMALL, BIG):
        present(60)
        layer.texture(geom, live.fid)
        rest(1.5)
        present(60)


def pokes_that_land_before_the_fill(layer, proc, rest, present):
    until = time.monotonic() + 12
    while time.monotonic() < until:
        rest(0.085)
        present()


def a_poke_in_hand_is_not_filled_over():
    live("a consumer slow to reach its fill", 2, pokes_that_land_before_the_fill)


def only_the_gpu_path_gives_up():
    if not GPU:
        return
    cases = {
        "an encoder that fails": ("identity error-after=5 ! filesink location={out} sync=false", True),
        "a sink that fails": ("filesink location=/dev/full sync=false", False),
    }
    for name, (sink, gives_up) in cases.items():
        with tempfile.TemporaryDirectory() as tmp:
            off = os.path.join(tmp, "gpu-off")
            proc, out, log = start(tmp, {"VKCAP_ZEROCOPY_OFF_FILE": off}, sink)
            layer = Layer()
            layer.texture(BIG, 0)
            for fid in range(1, 60):
                if proc.poll() is not None:
                    break
                layer.mem[:] = frame_bytes(fid, BIG)
                os.write(layer.efd, struct.pack("<Q", 1))
                time.sleep(1 / FPS)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                fail(f"{name}: the consumer went on")
            log.close()
            if os.path.exists(off) != gives_up:
                fail(f"{name}: the next capture would {'not ' if gives_up else ''}go through the CPU")
    print("  a failure in the GPU path sends the next capture through the CPU, a dead sink does not")


def live_traffic():
    live("steady 36-44 ms (25 fps)", 1, traffic(20, lambda r: r.uniform(0.036, 0.044)))
    live("60 fps with 2 hitches a second", 1, traffic(15, lambda r: r.uniform(0.034, 0.050) if r.random() < 2 / 60 else 0))
    live("30-200 ms apart", 1, traffic(12, lambda r: r.uniform(0.03, 0.2)))
    live("1.5-2.5 s silences", 2, traffic(15, lambda r: r.uniform(1.5, 2.5) if r.random() < 1 / 40 else 0), filled=0.85)
    live("map loads (swapchain rebuilt)", 2, map_loads, filled=0.85)
    live("swapchain rebuilt every 0.7 s", 2, swapchain_rebuilds, reanchors=4, filled=0.85)
    live("a consumer stalled 120 ms on a poke", 2, a_consumer_that_stalls_on_a_poke)
    live("silences after the stamps fell behind", 2, silences_after_stamps_fell_behind, filled=0.85)
    live("a silence with no frame to repeat", 2, a_silence_with_no_frame_to_repeat, reanchors=1, stall=2.5)


class Cs2:
    """A capture layer in a process of its own, which ends with it."""

    def __init__(self, script, **layer):
        self.pid = os.fork()
        if self.pid == 0:
            try:
                script(Layer(**layer))
            finally:
                os._exit(0)

    def exited(self):
        os.waitid(os.P_PID, self.pid, os.WEXITED | os.WNOWAIT)


def nine_frames_then(silence):
    def script(layer):
        layer.texture(BIG, 0)
        for fid in range(1, 10):
            layer.present(fid)
        time.sleep(silence)
    return script


def grows(out, seconds):
    before = os.path.getsize(out)
    time.sleep(seconds)
    return os.path.getsize(out) != before


def a_dead_cs2_is_not_hidden():
    with tempfile.TemporaryDirectory() as tmp:
        proc, out, log = start(tmp, {"VKCAP_HUD_SURFACES": os.path.join(tmp, "surface.sock"), "VKCAP_IDLE_FILL": "1"})
        cs2 = Cs2(nine_frames_then(1))
        cs2.exited()
        time.sleep(0.5)
        still = grows(out, 1)
        os.waitpid(cs2.pid, 0)
        stop(proc, log)
        seen = classify(out, {})
        said = open(os.path.join(tmp, "consumer.log")).read()
        if len(states_of(seen, 9)) < 15:
            fail("a silent but living cs2 was not repeated")
        if still:
            fail("cs2 exited and its last frame still goes out")
        if "no more repeats of its last frame" not in said:
            fail("nothing says the repeats ended")
        return said


def a_dead_cs2_is_not_hidden_without_a_pidfd():
    said = a_dead_cs2_is_not_hidden()
    if "cannot watch cs2's process" not in said or "cs2's connection ended" not in said:
        fail("this consumer could open a pidfd, so the test proved nothing")


def a_new_cs2_never_resumes_the_old_ones_frame():
    with tempfile.TemporaryDirectory() as tmp:
        proc, out, log = start(tmp, {"VKCAP_HUD_SURFACES": os.path.join(tmp, "surface.sock"), "VKCAP_IDLE_FILL": "1"})
        old = Cs2(nine_frames_then(0.5))
        old.exited()
        os.waitpid(old.pid, 0)
        time.sleep(0.5)

        def script(layer):
            layer.texture(BIG, 50)
            time.sleep(2)
            for fid in range(51, 61):
                layer.present(fid)
            time.sleep(1)

        new = Cs2(script)
        time.sleep(0.8)
        resumed = grows(out, 1)
        new.exited()
        os.waitpid(new.pid, 0)
        stop(proc, log)
        seen = [fid for fid, _, _ in classify(out, {})]
        if resumed:
            fail("a new cs2 connected and the old one's last frame went out again")
        if not all(fid in seen for fid in range(51, 61)):
            fail("the new cs2's frames did not come out")
        if 9 in seen[seen.index(51):]:
            fail("the old cs2's frame came out among the new one's")
        if seen.count(60) < 10:
            fail("the new cs2's own silence was not repeated")


def presents(layer, fids):
    layer.restart_grid()
    for fid in fids:
        layer.paced_present(fid)


def poke(layer):
    os.write(layer.efd, struct.pack("<Q", 1))


# A script marks where its first frames, the clock's reference, are over, and where the frames
# begin that may not be behind. Without a reference the clock is when the first cs2 ended.
def stamped_on_the_clock(name, *scripts, reference=True, lead=1, behind=2, frames=80, another=False, put_back=False):
    with tempfile.TemporaryDirectory() as tmp:
        proc, out, log = start(tmp, {"VKCAP_FPS": "60", "VKCAP_HUD_SURFACES": os.path.join(tmp, "surface.sock"), "VKCAP_IDLE_FILL": "1",
                                     "VKCAP_FRAME_PTS": "1", "VKCAP_PACE_FPS": "60", "VKCAP_PACE_SKIP": "1"},
                               sink="gdppay ! filesink location={out} sync=false buffer-mode=2")
        stamps = Stamps(out)
        told, tell = os.pipe()
        os.set_blocking(told, False)
        marks, ends, seen, counted, early = [], [], [], 0, 0

        def put_backs():
            said = open(os.path.join(tmp, "consumer.log")).read()
            return [line for line in said.splitlines() if "re-anchored" in line or "slewing back" in line]

        for n, script in enumerate(scripts):
            if n > 0:
                time.sleep(1.5)
            cs2 = Cs2(lambda layer: script(layer, lambda: os.write(tell, b".")), paced=True, fps=60)
            while os.waitpid(cs2.pid, os.WNOHANG) == (0, 0):
                time.sleep(0.004)
                count = stamps.count
                stamps.look()
                if stamps.count > count:
                    seen.append((time.monotonic(), time.monotonic() - stamps.last / 1e9))
                try:
                    told_now = [time.monotonic()] * len(os.read(told, 16))
                    if not marks:
                        early = len(put_backs())
                    marks += told_now
                    counted = stamps.count
                except BlockingIOError:
                    pass
            ends.append(time.monotonic())
        stop(proc, log)
        stamps.look()
        os.close(told)
        os.close(tell)
        said = open(os.path.join(tmp, "consumer.log")).read()
        after = [raw for at, raw in seen if marks and at >= marks[-1]]
        if len(after) < 25 or stamps.count - counted < frames:
            fail(f"{name}: only {stamps.count - counted} frames came out, seen in {len(after)} looks")
        if another and "another cs2 connected" not in said:
            fail(f"{name}: it was not taken for another cs2")
        # A busy runner can start the stamps ahead of the clock, and that lead is eased out
        # before the first mark.
        clock = min([raw for at, raw in seen if at < marks[0]][-20:]) if reference else ends[0] - 0.05
        ahead = max(clock - raw for at, raw in seen if at >= marks[0]) * 60
        late = (sorted(after[:25])[12] - clock) * 60
        print(f"  {name}: the stamps were at most {ahead:.1f} frames ahead of the clock, and {late:.1f} behind")
        if ahead > lead + 0.6:
            fail(f"{name}: the stamps ran {ahead:.1f} frames ahead of the clock")
        if late > behind + 0.6:
            fail(f"{name}: the stamps were {late:.1f} frames behind the clock")
        first, moved = put_backs()[:early], put_backs()[early:]
        if any("re-anchored" in line for line in first):
            fail(f"{name}: the stamps fell behind the clock at the start: {first}")
        if moved and not put_back:
            fail(f"{name}: the stamps had to be put back on the clock: {moved}")
        return moved


# The poke ends the consumer's own timer, whose ticks would stamp frames ahead of the clock.
def first_cs2(layer, mark):
    poke(layer)
    time.sleep(0.05)
    layer.texture(SMALL, 1)
    presents(layer, range(1, 151))
    mark()


def second_cs2(layer, mark):
    layer.texture(SMALL, 91)
    mark()
    presents(layer, range(91, 181))


# A swapchain of a new process starts its grid again: its first poke counts one slot however
# long there was no cs2, and with the old one gone in mid-frame no fill had claimed any.
def a_new_cs2_is_stamped_on_the_clock():
    stamped_on_the_clock("a new cs2", first_cs2, second_cs2, another=True)


def a_new_cs2_that_pokes_before_its_texture_is_stamped_on_the_clock():
    def second(layer, mark):
        poke(layer)
        time.sleep(0.2)
        second_cs2(layer, mark)

    stamped_on_the_clock("a new cs2 that pokes before its texture", first_cs2, second, another=True)


# Its one counted present starts the pipeline and stamps nothing.
def a_cs2_that_ends_before_its_first_stamp_leaves_no_lead():
    def first(layer, mark):
        poke(layer)
        time.sleep(0.2)
        layer.texture(SMALL, 1)
        poke(layer)
        time.sleep(0.05)

    stamped_on_the_clock("a cs2 that ended before its first stamp, and a new one", first, second_cs2, reference=False, lead=6, behind=6)


def a_lead_is_taken_back_once():
    def script(layer, mark):
        first_cs2(layer, mark)
        for fid in range(151, 166):
            layer.paced_present(fid)
        layer.slot -= 5
        for fid in range(166, 391):
            layer.paced_present(fid)
        mark()
        for fid in range(391, 511):
            layer.paced_present(fid)

    moved = stamped_on_the_clock("a cs2 that counts five slots too many", script, lead=5, behind=1, put_back=True)
    if not any("slewing back" in line for line in moved):
        fail("five slots too many put no lead on the stamps")
    if any("re-anchored" in line for line in moved):
        fail(f"taking a lead back left the stamps behind the clock: {moved}")


def without_the_idle_fill_the_first_stamp_counts_every_slot():
    with tempfile.TemporaryDirectory() as tmp:
        proc, out, log = start(tmp, {"VKCAP_FPS": "60", "VKCAP_FRAME_PTS": "1", "VKCAP_PACE_FPS": "60", "VKCAP_PACE_SKIP": "1"},
                               sink="gdppay ! filesink location={out} sync=false buffer-mode=2")
        layer = Layer(paced=True, fps=60)
        poke(layer)
        time.sleep(0.2)
        layer.texture(SMALL, 1)
        began = time.monotonic()
        poke(layer)
        time.sleep(0.1)
        os.write(layer.efd, struct.pack("<Q", 30))
        at = time.monotonic() - began
        time.sleep(0.2)
        stamps = Stamps(out)
        stamps.look()
        stop(proc, log)
        ahead = (stamps.first / 1e9 - at) * 60
        print(f"  thirty slots counted at the first stamp put it {ahead:.1f} frames ahead")
        if not 20 < ahead < 40:
            fail("without the idle fill the first stamp no longer counts as on main")


def reconnecting(pokes_on, silent, poke_first=False):
    def script(layer, mark):
        first_cs2(layer, mark)
        layer.sock.close()
        for fid in range(91, 91 + pokes_on):
            layer.paced_present(fid)
        time.sleep(silent)
        again = Layer(paced=True, fps=60)
        if poke_first:
            poke(again)
            time.sleep(0.2)
        second_cs2(again, mark)
    return script


def a_cs2_that_connects_again_is_stamped_on_the_clock():
    stamped_on_the_clock("a cs2 that connects again", reconnecting(0, 1))
    stamped_on_the_clock("a cs2 that pokes on, and connects again", reconnecting(30, 1))
    stamped_on_the_clock("a cs2 that connects again and pokes before its texture", reconnecting(0, 1, poke_first=True))
    stamped_on_the_clock("a cs2 that pokes on, connects again and pokes before its texture", reconnecting(30, 1, poke_first=True))


# The consumer drops a layer it can't read, and the layer goes on presenting.
def pokes_without_a_connection_are_stamped_on_the_clock():
    def script(layer, mark):
        first_cs2(layer, mark)
        layer.sock.close()
        mark()
        for fid in range(91, 151):
            layer.paced_present(fid)

    stamped_on_the_clock("a cs2 that pokes on without its connection", script, frames=50)
    # That poke counts a slot again, half of what the stamps may be off before they are put back.
    stamped_on_the_clock("a cs2 that pokes on, connects again at once and pokes before its texture", reconnecting(30, 0, poke_first=True), put_back=True)


def a_cs2_that_connects_again_keeps_its_frame():
    with tempfile.TemporaryDirectory() as tmp:
        proc, out, log = start(tmp, {"VKCAP_HUD_SURFACES": os.path.join(tmp, "surface.sock"), "VKCAP_IDLE_FILL": "1"})

        def script(layer):
            nine_frames_then(0)(layer)
            layer.sock.close()
            time.sleep(2)
            again = Layer()
            again.texture(BIG, 50)
            time.sleep(2)

        cs2 = Cs2(script)
        cs2.exited()
        os.waitpid(cs2.pid, 0)
        stop(proc, log)
        repeats = len(states_of(classify(out, {}), 9))
        if repeats < 4 * FPS * 0.85:
            fail(f"a living cs2 connected again and its last frame went out {repeats} times in four seconds")


def a_clip_gets_no_repeats():
    for env in ({"VKCAP_FRAME_PTS": "1", "VKCAP_PACE_FPS": "30"}, {"VKCAP_TIMING_FILE": "/dev/null"}):
        with tempfile.TemporaryDirectory() as tmp:
            proc, out, log = start(tmp, {"VKCAP_IDLE_FILL": "1", **env})
            layer = Layer()
            layer.texture(BIG, 0)
            for fid in range(1, 10):
                layer.present(fid)
            time.sleep(1)
            stop(proc, log)
            if len(states_of(classify(out, {}), 9)) > 1:
                fail(f"a clip ({env}) got idle repeats")
            if "for live capture only" not in open(os.path.join(tmp, "consumer.log")).read():
                fail("idle fill on a clip is not reported")


PACED = {"VKCAP_FRAME_PTS": "1", "VKCAP_PACE_FPS": str(FPS), "VKCAP_PACE_SKIP": "1"}
LIVE = {**PACED, "VKCAP_ZEROCOPY": "0", "VKCAP_DEBUG": "1", "VKCAP_HUD_CTL": "TMP/hud-visible"}
CLIP = {**PACED, "VKCAP_FRAME_ACK": "1", "VKCAP_DEBUG": "1", "VKCAP_READY_FILE": "TMP/clip.ready", "VKCAP_START_FILE": "TMP/clip.go", "VKCAP_TIMING_FILE": "TMP/clip.timing"}
FOOTPRINTS = {
    "no env": {},
    "a live stream": {**LIVE, "VKCAP_FRAME_ACK": "0"},
    "a live stream with the frame handoff": {**LIVE, "VKCAP_FRAME_ACK": "1"},
    "a clip": CLIP,
    "a clip on a fixed timestep": {**CLIP, "VKCAP_PACE_SKIP": "0"},
}


def words(text, tmp):
    text = re.sub(re.escape(tmp) + r"|0x[0-9a-f]+|[+-]?\d+(\.\d+)?", "N", text)
    return sorted({line for line in text.splitlines() if not re.search("re-anchor|slewing back", line)})


def footprint(consumer, settings):
    global CONSUMER
    was, CONSUMER = CONSUMER, consumer
    with tempfile.TemporaryDirectory() as tmp:
        env = {k: v.replace("TMP", tmp) for k, v in settings.items()}
        acked, waits = [], []
        proc, out, log = start(tmp, env)
        layer = Layer(paced="VKCAP_PACE_FPS" in env)
        layer.skip = env.get("VKCAP_PACE_SKIP") == "1"
        layer.texture(BIG, 0)
        layer.restart_grid()

        def present(fid):
            if layer.paced:
                layer.paced_present(fid)
            else:
                layer.present(fid)
            if env.get("VKCAP_FRAME_ACK") == "1":
                sent = time.monotonic()
                if not select.select([layer.ack], [], [], 3)[0]:
                    fail(f"present {fid} was never acked")
                waits.append(time.monotonic() - sent)
                total, = struct.unpack("<Q", os.read(layer.ack, 8))
                acked.append(fid if total == layer.pokes else f"{total} of {layer.pokes} slots at present {fid}")
            else:
                layer.wait_read()

        def text_of(name):
            path = env.get(name)
            return words(open(path).read(), tmp) if path and os.path.exists(path) else None

        for fid in range(1, 5):
            present(fid)
        ready = None
        if "VKCAP_START_FILE" in env:
            for _ in range(200):
                if os.path.exists(env["VKCAP_READY_FILE"]):
                    break
                time.sleep(0.05)
            ready = open(env["VKCAP_READY_FILE"]).read() if os.path.exists(env["VKCAP_READY_FILE"]) else None
            open(env["VKCAP_START_FILE"], "w").close()
        for fid in range(5, 36):
            present(fid)
        time.sleep(0.5)
        if layer.ack is not None and select.select([layer.ack], [], [], 0)[0]:
            acked.append("one more than there were presents")

        def wakeups():
            tasks = [open(f"/proc/{proc.pid}/task/{t}/status").read() for t in os.listdir(f"/proc/{proc.pid}/task")]
            return sum(int(re.search(r"^voluntary_ctxt_switches:\s+(\d+)", t, re.M)[1]) for t in tasks)

        a = wakeups()
        time.sleep(2)
        b = wakeups()
        threads = sorted(open(f"/proc/{proc.pid}/task/{t}/comm").read().strip() for t in os.listdir(f"/proc/{proc.pid}/task"))
        fds = sorted(re.sub(r"\d+", "N", os.readlink(f"/proc/{proc.pid}/fd/{f}").replace(tmp, "TMP")) for f in os.listdir(f"/proc/{proc.pid}/fd"))
        stop(proc, log)
        said = words(open(os.path.join(tmp, "consumer.log")).read(), tmp)
        timing = text_of("VKCAP_TIMING_FILE")
        frames_out = {fid: fr for fid, _, fr in frames(out) if fid >= 8}
    CONSUMER = was
    if len(frames_out) < 20:
        fail(f"only {len(frames_out)} of the presents came out")
    same = {"threads": threads, "fds": fds, "log": said, "acks": acked, "ready file": ready, "timing file": timing, "frames": frames_out}
    return same, b - a, sorted(waits)[len(waits) // 2] if waits else 0.0


def inert_next_to_main():
    for name, settings in FOOTPRINTS.items():
        if name.startswith("a clip") and any(k not in settings for k in ("VKCAP_READY_FILE", "VKCAP_START_FILE", "VKCAP_TIMING_FILE")):
            fail(f"{name} is not the clip's environment")
        ours, our_wakes, our_ack = footprint(CONSUMER, settings)
        theirs, their_wakes, their_ack = footprint(MAIN, settings)
        for what in ours:
            if ours[what] != theirs[what]:
                fail(f"{name}: {what} differs from main's consumer:\n{ours[what] if what != 'frames' else sorted(ours[what])}\n---\n{theirs[what] if what != 'frames' else sorted(theirs[what])}")
        if "VKCAP_START_FILE" in settings and (ours["ready file"] is None or ours["timing file"] is None):
            fail(f"{name}: no ready or timing file was written, so nothing was compared")
        if settings.get("VKCAP_FRAME_ACK") == "1" and ours["acks"] != list(range(1, 36)):
            fail(f"{name}: the acks went {ours['acks']}")
        print(f"  {name}, next to main's consumer: the same; {our_wakes} and {their_wakes} wakeups in 2 s of silence, acks in {our_ack * 1000:.1f} and {their_ack * 1000:.1f} ms")
        if our_wakes > their_wakes * 1.5 + 20:
            fail(f"{name}: it wakes {our_wakes} times in 2 s of silence, main's {their_wakes}")
        if our_ack > their_ack + 0.02:
            fail(f"{name}: a present is acked in {our_ack * 1000:.0f} ms, by main's in {their_ack * 1000:.0f} ms")


if __name__ == "__main__":
    MAIN = sys.argv[2] if len(sys.argv) > 2 else "-"
    tests = [inert_without_the_env, inert_next_to_main, blends_layers, holds_black_frames_with_the_hud, swaps_formats_without_blending_the_old_one, a_dead_cs2_is_not_hidden, a_new_cs2_never_resumes_the_old_ones_frame, a_new_cs2_is_stamped_on_the_clock, a_new_cs2_that_pokes_before_its_texture_is_stamped_on_the_clock, a_cs2_that_ends_before_its_first_stamp_leaves_no_lead, a_lead_is_taken_back_once, without_the_idle_fill_the_first_stamp_counts_every_slot, a_cs2_that_connects_again_is_stamped_on_the_clock, pokes_without_a_connection_are_stamped_on_the_clock, a_cs2_that_connects_again_keeps_its_frame, a_clip_gets_no_repeats, only_the_gpu_path_gives_up, live_traffic]
    names = sys.argv[3:]
    if names:
        tests = [globals()[n] for n in names]
    for test in tests:
        if test is inert_next_to_main and MAIN == "-":
            continue
        test()
    print(f"PASS: {', '.join(t.__name__.replace('_', ' ') for t in tests)}")
