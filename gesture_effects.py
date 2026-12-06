"""Gesture Effects: jempol bawah = hujan+petir, love = spam love, metal = disko.
Tombol: Q keluar | 1 hujan | 2 love | 3 disko | 0 otomatis
"""
import math
import random
import sys
import threading
import time

import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands

WIDTH, HEIGHT = 640, 480    # resolusi proses
WINDOW_WIDTH = 480          # lebar jendela di layar, kecilkan/besarkan di sini
WINDOW = "Gesture Effects"
DISCO_POWER = 0.6           # kekuatan lampu disko: 0.3 kalem, 1.0 heboh


# ---------- deteksi gestur ----------
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def palm(h):
    return dist(h[0], h[9])


def fingers(h):
    """True kalau telunjuk, tengah, manis, kelingking terbuka."""
    return [dist(h[t], h[0]) > dist(h[t - 2], h[0]) * 1.15 for t in (8, 12, 16, 20)]


def is_thumb_down(h):
    dx, dy = h[4][0] - h[2][0], h[4][1] - h[2][1]
    return not any(fingers(h)) and dy > palm(h) * 0.45 and dy > abs(dx)


def is_metal(h):
    i, m, r, p = fingers(h)
    return i and p and not m and not r


def is_love(a, b):
    s = (palm(a) + palm(b)) / 2
    # pergelangan harus terpisah: mencegah satu tangan yang terdeteksi dobel dianggap love
    if dist(a[0], b[0]) < s * 0.8:
        return False
    return (dist(a[8], b[8]) < s * 0.6 and dist(a[4], b[4]) < s * 0.6
            and a[4][1] + b[4][1] > a[8][1] + b[8][1] + s * 0.5)


def classify(hands):
    # metal dicek paling dulu: kalau ada tangan metal, tidak mungkin jadi love
    if any(is_metal(h) for h in hands):
        return "disco", None
    if len(hands) == 2 and is_love(*hands):
        pts = [h[i] for h in hands for i in (4, 8)]
        return "love", tuple(np.mean(pts, axis=0))
    if any(is_thumb_down(h) for h in hands):
        return "rain", None
    return "none", None


# ---------- efek ----------
# Cahaya digambar di kanvas kecil lalu diperbesar, supaya ringan.
def add_glow(frame, layer, sigma=3):
    """Tambahkan cahaya (inti tajam + pendar) dari kanvas kecil ke frame."""
    glow = cv2.GaussianBlur(layer, (0, 0), sigma)
    light = cv2.add(layer, cv2.add(glow, glow))
    return cv2.add(frame, cv2.resize(light, (frame.shape[1], frame.shape[0])))


class Rain:
    def __init__(self, w, h):
        self.w, self.h = w, h
        # (jumlah, panjang, kecepatan, tebal, warna): jauh -> dekat
        specs = [(260, 10, 650, 1, (170, 140, 120)), (140, 22, 1000, 1, (230, 205, 185)),
                 (45, 42, 1500, 2, (255, 240, 225))]
        self.layers = []
        for n, length, speed, thick, color in specs:
            pos = np.random.rand(n, 2) * (w * 1.3, h)
            self.layers.append((pos, length, speed, thick, color))
        self.splashes = []
        self.age, self.bolts, self.wait = 9.0, [], 0.0
        # awan badai
        noise = cv2.resize(np.random.rand(5, 10).astype(np.float32), (w * 2, h // 2),
                           interpolation=cv2.INTER_CUBIC).clip(0, 1)
        fade = np.linspace(1, 0, h // 2, dtype=np.float32)[:, None]
        self.cloud = (noise * fade)[..., None]

    def bolt(self, x, y, end, spread):
        pts = [(x, y)]
        while y < end:
            x += random.uniform(-spread, spread)
            y += random.uniform(8, 24)
            pts.append((x, y))
        return np.array(pts, np.int32)

    def strike(self):
        w, h = self.w // 2, self.h // 2
        main = self.bolt(random.uniform(w * 0.15, w * 0.85), 0, h * random.uniform(0.7, 1.0), 17)
        self.bolts = [(main, 3)]
        for _ in range(random.randint(2, 4)):
            x, y = main[random.randrange(1, len(main) - 1)]
            self.bolts.append((self.bolt(float(x), float(y), y + h * random.uniform(0.15, 0.35), 20), 1))
        self.age, self.wait = 0.0, random.uniform(0.7, 1.8)

    def start(self):
        self.wait = 0.0  # petir langsung menyambar saat efek aktif

    def draw(self, frame, t, dt):
        frame = cv2.convertScaleAbs(frame, alpha=0.55)
        frame = cv2.add(frame, (38, 18, 6, 0))
        top = self.h // 2
        offset = int(t * 40) % self.w
        cloud = self.cloud[:, offset:offset + self.w]
        frame[:top] = (frame[:top] * (1 - cloud * 0.8) + cloud * 0.8 * np.float32((75, 58, 50))).astype(np.uint8)

        for pos, length, speed, thick, color in self.layers:
            pos[:, 1] += speed * dt
            pos[:, 0] -= speed * dt * 0.22
            out = pos[:, 1] > self.h
            pos[out, 1] = -length
            pos[out, 0] = np.random.rand(out.sum()) * self.w * 1.3
            seg = np.stack([pos, pos + (-length * 0.22, length)], axis=1).astype(np.int32)
            cv2.polylines(frame, list(seg), False, color, thick, cv2.LINE_AA)

        for _ in range(5):
            self.splashes.append([random.randrange(self.w), random.randint(int(self.h * 0.72), self.h), 0.0])
        for sp in self.splashes:
            sp[2] += dt
            r = int(2 + sp[2] * 55)
            cv2.ellipse(frame, (sp[0], sp[1]), (r, max(1, r // 3)), 0, 180, 360, (235, 215, 200), 1, cv2.LINE_AA)
        self.splashes = [sp for sp in self.splashes if sp[2] < 0.22]

        self.wait -= dt
        if self.wait <= 0:
            self.strike()
        self.age += dt
        if self.age < 0.4:
            # kilat berkedip dua kali
            power = (1 - self.age / 0.4) * (0.25 if 0.08 < self.age < 0.15 else 1.0)
            frame = cv2.addWeighted(frame, 1 + 0.3 * power, frame, 0, 45 * power)
            layer = np.zeros((self.h // 2, self.w // 2, 3), np.uint8)
            for pts, thick in self.bolts:
                cv2.polylines(layer, [pts], False, (255, 150, 120), thick + 2, cv2.LINE_AA)
            frame = add_glow(frame, (layer * min(1.0, power * 1.5)).astype(np.uint8), 5)
            for pts, thick in self.bolts:
                core = (pts * 2).reshape(-1, 1, 2)
                if power > 0.2:
                    cv2.polylines(frame, [core], False, (255, 250, 245), thick, cv2.LINE_AA)
            # layar bergetar
            if self.age < 0.18:
                shift = np.float32([[1, 0, random.uniform(-8, 8)], [0, 1, random.uniform(-6, 6)]])
                frame = cv2.warpAffine(frame, shift, (self.w, self.h), borderMode=cv2.BORDER_REFLECT)
        return frame


def heart_sprite(size, color, light):
    """Hati glossy: gradasi, garis putih, kilau, dan pendar pink. Dibuat sekali saja."""
    big = size * 4
    pad = big // 3
    side = big + pad * 2
    t = np.linspace(0, 2 * math.pi, 120)
    px = 16 * np.sin(t) ** 3
    py = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    pts = np.stack([side / 2 + px * big / 34, side / 2 + (py - 2.5) * big / 34], axis=1).astype(np.int32)
    mask = np.zeros((side, side), np.uint8)
    cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
    ramp = np.clip((np.arange(side) - pad) / big, 0, 1)[:, None, None]
    body = np.float32(light) * (1 - ramp) + np.float32(color) * ramp
    body = np.repeat(body, side, axis=1).astype(np.uint8)
    cv2.polylines(body, [pts], True, (250, 235, 255), max(2, big // 22), cv2.LINE_AA)
    shine = np.zeros_like(mask)
    cv2.ellipse(shine, (int(side * 0.37), int(side * 0.37)), (big // 9, big // 17), -35, 0, 360, 255, -1, cv2.LINE_AA)
    cv2.circle(shine, (int(side * 0.31), int(side * 0.47)), big // 30, 255, -1, cv2.LINE_AA)
    shine = cv2.GaussianBlur(shine, (0, 0), big / 80)[..., None] / 255.0
    body = (body * (1 - shine) + 255 * shine).astype(np.uint8)
    alpha = mask / 255.0
    glow = cv2.GaussianBlur(mask, (0, 0), big / 11) / 255.0 * 0.75
    total = alpha + glow * (1 - alpha)
    rgb = (body * alpha[..., None] + np.float32((190, 110, 255)) * (glow * (1 - alpha))[..., None])
    rgb /= np.maximum(total, 1e-4)[..., None]
    rgba = np.dstack([rgb, total * 255]).astype(np.uint8)
    return cv2.resize(rgba, (side // 4, side // 4), interpolation=cv2.INTER_AREA)


def paste(frame, sprite, x, y, opacity):
    sh, sw = sprite.shape[:2]
    x0, y0 = int(x - sw / 2), int(y - sh / 2)
    x1, y1 = max(x0, 0), max(y0, 0)
    x2, y2 = min(x0 + sw, frame.shape[1]), min(y0 + sh, frame.shape[0])
    if x1 >= x2 or y1 >= y2:
        return
    part = sprite[y1 - y0:y2 - y0, x1 - x0:x2 - x0]
    a = part[..., 3:].astype(np.float32) * (opacity / 255.0)
    roi = frame[y1:y2, x1:x2]
    roi[:] = (roi * (1 - a) + part[..., :3] * a).astype(np.uint8)


def sparkle(frame, x, y, r):
    pts = np.array([(x, y - r), (x + r // 4, y - r // 4), (x + r, y), (x + r // 4, y + r // 4),
                    (x, y + r), (x - r // 4, y + r // 4), (x - r, y), (x - r // 4, y - r // 4)], np.int32)
    cv2.fillPoly(frame, [pts], (250, 235, 255), cv2.LINE_AA)


class Hearts:
    def __init__(self):
        palette = [((147, 20, 255), (203, 150, 255)), ((180, 105, 255), (225, 200, 255)),
                   ((120, 40, 235), (180, 120, 255))]  # BGR: aneka pink
        self.sprites = [[heart_sprite(s, c, l) for s in (14, 20, 28, 36, 46, 58)] for c, l in palette]
        self.items, self.sparks, self.timer = [], [], 0.0

    def spawn(self, x, y, dt):
        self.timer += dt
        while self.timer > 0.03 and len(self.items) < 70:
            self.timer -= 0.03
            angle, speed = random.uniform(0, 6.28), random.uniform(80, 330)
            self.items.append([x, y, math.cos(angle) * speed, math.sin(angle) * speed - 90,
                               random.randrange(3), random.randrange(6), 1.0, random.uniform(0, 6.28)])
            self.sparks.append([x + random.uniform(-170, 170), y + random.uniform(-150, 150), 0.0])
        self.timer = min(self.timer, 0.03)

    def clear(self):
        self.items, self.sparks = [], []

    def draw(self, frame, dt):
        if self.items:
            frame = cv2.addWeighted(frame, 0.88, np.full_like(frame, (180, 105, 255)), 0.12, 0)
        for p in self.items:
            p[0] += (p[2] + 45 * math.sin(p[7] + p[6] * 8)) * dt
            p[1] += p[3] * dt
            p[2] *= 1 - dt
            p[3] -= 70 * dt  # melayang naik
            p[6] -= dt / 1.5
            if p[6] > 0:
                grow = min(1.0, (1 - p[6]) * 6)  # efek "pop" saat muncul
                index = int(round(p[5] * grow))
                paste(frame, self.sprites[p[4]][index], p[0], p[1], min(1.0, p[6] * 2))
        for sp in self.sparks:
            sp[2] += dt
            sparkle(frame, int(sp[0]), int(sp[1]), max(1, int(11 * math.sin(min(sp[2] / 0.45, 1) * math.pi))))
        self.items = [p for p in self.items if p[6] > 0]
        self.sparks = [sp for sp in self.sparks if sp[2] < 0.45]
        return frame


class Disco:
    COLORS = [(255, 230, 0), (60, 255, 60), (255, 70, 30), (220, 30, 255), (30, 190, 255), (90, 30, 255)]  # BGR

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.ball = (w // 2, int(h * 0.12))
        self.radius = h // 17
        self.sparks = [(random.randrange(w), random.randrange(h), random.uniform(0, 6.28)) for _ in range(18)]

    def color(self, i):
        return self.COLORS[i % len(self.COLORS)]

    def draw(self, frame, t, face=None):
        original = frame
        w, h = self.w // 4, self.h // 4
        beat = int(t * 4)  # +-120 BPM, ganti warna tiap ketukan
        pulse = 1 - (t * 2) % 1

        # ruangan gelap dengan warna yang menghentak
        frame = cv2.convertScaleAbs(frame, alpha=0.7 + 0.1 * pulse)
        tint = tuple(int(c * 0.08) for c in self.color(beat // 2)) + (0,)
        frame = cv2.add(frame, tint)

        # sorot lampu dari bola disko dan dari bawah
        light = np.zeros((h, w, 3), np.uint8)
        origin = (w // 2, int(h * 0.12))
        for i in range(9):
            cone = np.zeros_like(light)
            x = w * i / 8 + w * 0.25 * math.sin(t * (1.8 + 0.23 * i) + i * 2.1)
            pts = np.array([origin, (x - w * 0.055, h), (x + w * 0.055, h)], np.int32)
            cv2.fillConvexPoly(cone, pts, tuple(int(c * 0.28 * DISCO_POWER) for c in self.color(i + beat)), cv2.LINE_AA)
            light = cv2.add(light, cone)
        frame = cv2.add(frame, cv2.resize(cv2.GaussianBlur(light, (0, 0), 1.5), (self.w, self.h)))

        # laser tajam dari kedua sudut bawah
        lasers = np.zeros((h, w, 3), np.uint8)
        for side, x0 in enumerate((0, w)):
            sweep = 0.75 + 0.55 * math.sin(t * 2.3 + side * 1.9)
            for k in range(3):
                angle = k * 0.34 * sweep + 0.12
                dx = math.cos(angle) * w * 1.5 * (1 if side == 0 else -1)
                end = (int(x0 + dx), int(h - math.sin(angle) * w * 1.5))
                cv2.line(lasers, (x0, h), end, self.color(beat + side * 3 + k // 2), 1, cv2.LINE_AA)
        frame = add_glow(frame, cv2.convertScaleAbs(lasers, alpha=0.75 * DISCO_POWER), 1.2)

        # lantai dansa
        floor, horizon = frame.copy(), int(self.h * 0.88)
        for row in range(3):
            ya = horizon + int((self.h - horizon) * (row / 3) ** 1.3)
            yb = horizon + int((self.h - horizon) * ((row + 1) / 3) ** 1.3)
            sa, sb = 1 + row * 0.25, 1 + (row + 1) * 0.25
            for col in range(-5, 5):
                cw = self.w / 9
                quad = np.array([(self.w / 2 + col * cw * sa, ya), (self.w / 2 + (col + 1) * cw * sa, ya),
                                 (self.w / 2 + (col + 1) * cw * sb, yb), (self.w / 2 + col * cw * sb, yb)], np.int32)
                if (row + col + beat) % 2 == 0:
                    cv2.fillConvexPoly(floor, quad, self.color(col + row * 2 + beat))
                cv2.polylines(floor, [quad], True, (40, 20, 40), 2)
        frame = cv2.addWeighted(floor, 0.35, frame, 0.65, 0)

        # bintik pantulan bola disko dan kilauan
        for i, (x, y, phase) in enumerate(self.sparks):
            px = int((x + t * 150 * (0.4 + (i % 5) * 0.2)) % self.w)
            if i % 3 == 0:
                size = math.sin(t * 7 + phase)
                if size > 0.2:
                    sparkle(frame, px, y, int(12 * size))
            else:
                cv2.circle(frame, (px, y), 3 + i % 3, self.color(i + beat), -1, cv2.LINE_AA)
        if face:
            frame = self.keep_face(frame, original, face)
        return self.draw_ball(frame, t, pulse)

    def keep_face(self, frame, original, face):
        """Kembalikan wajah asli di atas lampu, dengan tepi yang halus."""
        x, y, fw, fh = face
        mask = np.zeros((self.h // 4, self.w // 4), np.float32)
        cv2.ellipse(mask, (int(x / 4), int(y / 4)), (int(fw * 0.19), int(fh * 0.23)), 0, 0, 360, 1.0, -1)
        mask = cv2.resize(cv2.GaussianBlur(mask, (0, 0), 5), (self.w, self.h))[..., None] * 0.92
        return (frame * (1 - mask) + original * mask).astype(np.uint8)

    def draw_ball(self, frame, t, pulse):
        (cx, cy), r = self.ball, self.radius
        rays = frame.copy()
        for i in range(12):
            a = t * 0.9 + i * math.pi / 6
            length = r * (2.1 + 0.9 * pulse)
            cv2.line(rays, self.ball, (int(cx + math.cos(a) * length), int(cy + math.sin(a) * length)),
                     (255, 245, 235), 2, cv2.LINE_AA)
        frame = cv2.addWeighted(rays, 0.5, frame, 0.5, 0)
        cv2.line(frame, (cx, 0), (cx, cy - r), (220, 220, 220), 2, cv2.LINE_AA)
        cv2.circle(frame, self.ball, r, (150, 135, 135), -1, cv2.LINE_AA)
        step = max(6, r // 3)
        for row, dy in enumerate(range(-r, r, step)):
            shift = (t * 40) % step
            for col, dx in enumerate(range(-r - step, r, step)):
                x, y = int(dx + shift), dy
                if (x + step / 2) ** 2 + (y + step / 2) ** 2 < (r - 1) ** 2:
                    v = 0.65 + 0.35 * math.sin(row * 2.3 + col * 1.7 + t * 9)
                    base = self.color(row + col) if (row * 3 + col) % 4 == 0 else (255, 255, 255)
                    cv2.rectangle(frame, (cx + x, cy + y), (cx + x + step - 2, cy + y + step - 2),
                                  tuple(int(c * v) for c in base), -1)
        return frame


def draw_skeleton(frame, hand):
    pts = [(int(x), int(y)) for x, y in hand]
    for a, b in mp_hands.HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (70, 255, 90), 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 5, (40, 40, 240), -1, cv2.LINE_AA)


class FaceTracker:
    def __init__(self):
        self.detector = mp.solutions.face_detection.FaceDetection(model_selection=0,
                                                                  min_detection_confidence=0.4)
        self.box, self.missed = None, 0

    def find(self, rgb):
        """Posisi wajah (tengah x, tengah y, lebar, tinggi) yang sudah diperhalus."""
        found = self.detector.process(rgb).detections
        if found:
            b = found[0].location_data.relative_bounding_box
            new = ((b.xmin + b.width / 2) * WIDTH, (b.ymin + b.height / 2) * HEIGHT,
                   b.width * WIDTH, b.height * HEIGHT)
            self.box = new if self.box is None else tuple(o * 0.4 + n * 0.6 for o, n in zip(self.box, new))
            self.missed = 0
        else:
            self.missed += 1
            if self.missed > 20:  # tahan sebentar kalau wajah tertutup tangan
                self.box = None
        return self.box


class Camera:
    """Baca kamera di thread terpisah supaya selalu dapat gambar terbaru (tidak delay)."""

    def __init__(self):
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(0, backend)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ok, self.frame = self.cap.read()
        self.number, self.running = 1, True
        self.new = threading.Condition()
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while self.running and self.ok:
            ok, frame = self.cap.read()
            with self.new:
                self.ok, self.frame = ok, frame
                self.number += 1
                self.new.notify_all()

    def read(self, last):
        with self.new:
            self.new.wait_for(lambda: self.number != last or not self.ok, timeout=1)
            return self.ok, self.frame, self.number

    def release(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()


# ---------- program utama ----------
def main():
    cam = Camera()
    if not cam.ok:
        raise SystemExit("Kamera tidak bisa dibuka.")

    rain, hearts, disco = Rain(WIDTH, HEIGHT), Hearts(), Disco(WIDTH, HEIGHT)
    mode, candidate, count, last_seen = "none", "none", 0, 0.0
    manual, origin, shown, number = None, (WIDTH / 2, HEIGHT / 2), "none", 0
    face = FaceTracker()
    prev = time.time()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, WINDOW_WIDTH, WINDOW_WIDTH * HEIGHT // WIDTH)

    with mp_hands.Hands(max_num_hands=2, model_complexity=0, min_detection_confidence=0.6,
                        min_tracking_confidence=0.5) as detector:
        while True:
            ok, raw, number = cam.read(number)
            if not ok:
                break
            frame = cv2.flip(cv2.resize(raw, (WIDTH, HEIGHT)), 1)
            small = cv2.cvtColor(cv2.resize(frame, (WIDTH // 2, HEIGHT // 2)), cv2.COLOR_BGR2RGB)
            now = time.time()
            dt, prev = min(now - prev, 0.08), now

            result = detector.process(small)
            hands = [[(p.x * WIDTH, p.y * HEIGHT) for p in h.landmark]
                     for h in (result.multi_hand_landmarks or [])]
            found, center = classify(hands)
            if center:
                origin = center
            count = count + 1 if found == candidate else 1
            candidate = found
            if found == mode and found != "none":
                last_seen = now
            # ganti dari efek yang sedang aktif butuh gestur ditahan sedikit lebih lama
            needed = 2 if mode == "none" else 5
            if found != "none" and count >= needed:
                mode, last_seen = found, now
            elif found == "none" and now - last_seen > 0.45:
                mode = "none"
            active = manual or mode

            if active != shown:
                hearts.clear()  # sisa hati tidak ikut ke efek lain
                if active == "rain":
                    rain.start()
                shown = active
            if active == "disco":
                frame = disco.draw(frame, now, face.find(small))
            elif active == "rain":
                frame = rain.draw(frame, now, dt)
            elif active == "love":
                hearts.spawn(*origin, dt)
                frame = hearts.draw(frame, dt)

            for h in hands:
                draw_skeleton(frame, h)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("1"), ord("2"), ord("3")):
                manual = {ord("1"): "rain", ord("2"): "love", ord("3"): "disco"}[key]
                origin = (WIDTH / 2, HEIGHT / 2)
            elif key == ord("0"):
                manual, mode = None, "none"

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()