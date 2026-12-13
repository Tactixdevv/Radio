"""Cliente de radio (walkie-talkie).

- Push-to-talk: mantené ESPACIO o el botón PTT.
- Flechas ↑/↓ o ◀ ▶ cambian de canal.
- La voz que recibís pasa por un filtro de radio (banda 300-3000 Hz + saturación + hiss).
- Tus sonidos van en ./sounds/ (wav). Si falta alguno se usa uno generado.
- Se conecta solo al servidor de SERVER_URL y se reconecta si se cae.

Uso:  python client.py   (o el Radio.exe compilado)
"""
import json
import os
import queue
import sys
import threading
import time
import tkinter as tk
import wave
from collections import deque

import numpy as np
import sounddevice as sd
from scipy.signal import butter, lfilter
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as ws_connect

from protocol import AUDIO, BUSY, INFO, JOIN, PING, TX_END, TX_START, pack, unpack

# ---------------------------------------------------------------- config
# >>> Pon aquí la dirección de tu servidor antes de compilar el .exe <<<
#     Render:  "wss://TU-APP.onrender.com"     VPS: "ws://IP_DEL_VPS:5005"
SERVER_URL = "ws://127.0.0.1:5005"

RATE = 16000
FRAME = 320                 # 20 ms
CHANNELS = 16
BASE_FREQ = 446.00625       # estilo PMR446
FREQ_STEP = 0.0125
ROGER_BEEP_TX = True        # el sonido de soltar PTT se manda a los demás (pasa por su filtro)
PREBUFFER = 3               # frames de colchón antes de reproducir (anti cortes)
MAX_BUFFER = 25             # tope de latencia (~500 ms)
KEEPALIVE_S = 60           # ping de app para que el hosting gratis no duerma la conexión

FROZEN = getattr(sys, "frozen", False)
APP_DIR = os.path.dirname(sys.executable) if FROZEN else os.path.dirname(os.path.abspath(__file__))
BUNDLE_DIR = getattr(sys, "_MEIPASS", APP_DIR)            # sonidos metidos dentro del .exe
CONFIG_PATH = os.path.join(APP_DIR, "radio_config.json")  # nombre/canal guardados (y server opcional)
SOUND_DIRS = [os.path.join(APP_DIR, "sounds"), os.path.join(BUNDLE_DIR, "sounds")]  # la carpeta junto al exe gana
SOUND_NAMES = ["ptt_press", "ptt_release", "rx_start", "rx_end", "busy", "channel"]


def load_config():
    cfg = {"server": SERVER_URL, "name": os.environ.get("USERNAME") or "Operador", "channel": 1}
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            cfg.update(json.load(f))
    except (OSError, ValueError):
        pass
    return cfg


def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except OSError:
        pass


# ---------------------------------------------------------------- sonidos
def _fade(y, ms=5):
    y = np.asarray(y, np.float32)
    n = max(1, min(len(y) // 2, int(RATE * ms / 1000)))
    env = np.ones(len(y), np.float32)
    env[:n] = np.linspace(0, 1, n)
    env[-n:] = np.linspace(1, 0, n)
    return y * env


def _tone(freq, dur, vol=0.35):
    t = np.arange(int(RATE * dur)) / RATE
    return _fade(np.sin(2 * np.pi * freq * t) * vol)


def _noise(dur, vol):
    return _fade(np.random.randn(int(RATE * dur)) * vol, 3)


def _silence(dur):
    return np.zeros(int(RATE * dur), np.float32)


def default_sounds():
    tail = _noise(0.25, 0.2) * np.exp(-np.linspace(0, 5, int(RATE * 0.25))).astype(np.float32)
    return {
        "ptt_press": _tone(1200, 0.06),
        "ptt_release": np.concatenate([_tone(1500, 0.07), _tone(1000, 0.09)]),
        "rx_start": _noise(0.08, 0.15),
        "rx_end": tail,
        "busy": np.concatenate([np.concatenate([_tone(420, 0.12), _silence(0.08)]) for _ in range(3)]),
        "channel": _fade(_tone(2400, 0.015, 0.25), 2),
    }


def load_wav(path):
    """WAV PCM 8/16/24/32-bit, mono o estéreo, cualquier sample rate -> float32 mono 16 kHz."""
    with wave.open(path, "rb") as w:
        nch, sw, sr = w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(w.getnframes())
    if sw == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif sw == 2:
        x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    elif sw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = (np.where(v >= 1 << 23, v - (1 << 24), v) / float(1 << 23)).astype(np.float32)
    elif sw == 4:
        x = np.frombuffer(raw, np.int32).astype(np.float32) / 2**31
    else:
        raise ValueError(f"sample width {sw} no soportado")
    if nch > 1:
        x = x.reshape(-1, nch).mean(axis=1)
    if sr != RATE and len(x) > 1:
        n = int(len(x) * RATE / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    return x.astype(np.float32)


def load_sounds():
    sounds = default_sounds()
    for name in SOUND_NAMES:
        for d in SOUND_DIRS:
            path = os.path.join(d, name + ".wav")
            if os.path.exists(path):
                try:
                    sounds[name] = load_wav(path)
                    break
                except Exception as e:
                    print(f"[sonido] error en {path} ({e})")
    return sounds


# ---------------------------------------------------------------- efecto radio
class RadioFX:
    def __init__(self, low=300, high=3000, drive=2.5, hiss=0.006):
        self.b, self.a = butter(4, [low, high], btype="bandpass", fs=RATE)
        self.drive, self.hiss = drive, hiss
        self.reset()

    def reset(self):
        self.zi = np.zeros(max(len(self.a), len(self.b)) - 1)

    def process(self, x):
        if self.hiss:
            x = x + np.random.randn(len(x)).astype(np.float32) * self.hiss
        y, self.zi = lfilter(self.b, self.a, x, zi=self.zi)
        return (np.tanh(y * self.drive) / np.tanh(self.drive)).astype(np.float32)


# ---------------------------------------------------------------- motor
class Radio:
    def __init__(self):
        self.sounds = load_sounds()
        self.fx = RadioFX()
        self.hiss_buf = RadioFX(hiss=0).process((np.random.randn(RATE * 2) * 0.04).astype(np.float32))
        self.hiss_pos = 0

        self.ws = None
        self.url = ""
        self.running = False
        self.connected = False
        self.send_q = queue.Queue(maxsize=200)
        self.ui_q = queue.Queue()

        self.name = ""
        self.channel = 1
        self.tx = False
        self.rx_active = False
        self.rx_end_pending = False
        self.prebuffering = False
        self.rx_from = ""
        self.voice = deque(maxlen=MAX_BUFFER)

        self.effects = []
        self.fx_lock = threading.Lock()
        self.volume = 0.8
        self.mic_gain = 1.0

        self.in_stream = sd.InputStream(samplerate=RATE, channels=1, dtype="int16",
                                        blocksize=FRAME, callback=self._on_mic)
        self.out_stream = sd.OutputStream(samplerate=RATE, channels=1, dtype="float32",
                                          blocksize=FRAME, callback=self._on_speaker)
        self.in_stream.start()
        self.out_stream.start()

    # ---- audio local
    def play(self, name):
        s = self.sounds.get(name)
        if s is not None and len(s):
            with self.fx_lock:
                self.effects.append([s, 0])

    def _hiss(self, n):
        idx = (np.arange(n) + self.hiss_pos) % len(self.hiss_buf)
        self.hiss_pos = (self.hiss_pos + n) % len(self.hiss_buf)
        return self.hiss_buf[idx]

    def _on_mic(self, indata, frames, t, status):
        if self.tx and self.connected:
            x = indata[:, 0].astype(np.float32) * self.mic_gain
            np.clip(x, -32768, 32767, out=x)
            self._send(pack(AUDIO, x.astype(np.int16).tobytes()))

    def _on_speaker(self, outdata, frames, t, status):
        out = np.zeros(frames, np.float32)
        if self.rx_active:
            if self.prebuffering and len(self.voice) < PREBUFFER and not self.rx_end_pending:
                out += self._hiss(frames)
            else:
                self.prebuffering = False
                try:
                    v = self.voice.popleft()
                    n = min(len(v), frames)
                    out[:n] += v[:n]
                except IndexError:
                    if self.rx_end_pending:
                        self.rx_end_pending = False
                        self.rx_active = False
                        self.play("rx_end")
                        self.ui_q.put(("rx_end", None))
                    else:
                        out += self._hiss(frames)  # hueco de red -> estática
        with self.fx_lock:
            alive = []
            for e in self.effects:
                s, p = e
                chunk = s[p:p + frames]
                out[:len(chunk)] += chunk
                e[1] += frames
                if e[1] < len(s):
                    alive.append(e)
            self.effects = alive
        out *= self.volume
        np.clip(out, -1, 1, out=out)
        outdata[:, 0] = out

    # ---- red (WebSocket con reconexión automática)
    def start(self, url, name, channel=1):
        self.url, self.name, self.channel = url, name, channel
        self.running = True
        threading.Thread(target=self._net_loop, daemon=True).start()

    def _net_loop(self):
        delay = 1
        while self.running:
            self.ui_q.put(("status", "CONECTANDO..."))
            try:
                # open_timeout largo: un hosting gratis dormido tarda ~1 min en despertar
                ws = ws_connect(self.url, open_timeout=90, max_size=2**16, compression=None,
                                ping_interval=20, ping_timeout=30)
            except Exception:
                self.ui_q.put(("status", f"SIN SERVIDOR ({delay}s)"))
                time.sleep(delay)
                delay = min(delay * 2, 15)
                continue
            delay = 1
            self.ws = ws
            self.send_q = queue.Queue(maxsize=200)
            self.connected = True
            threading.Thread(target=self._sender, args=(ws, self.send_q), daemon=True).start()
            self._join()
            self.ui_q.put(("connected", None))
            self._reader(ws)  # bloquea hasta que se cae
            self.connected = False
            self.tx = False
            self.rx_active = False
            try:
                self.send_q.put_nowait(None)
            except queue.Full:
                pass
            if self.running:
                self.ui_q.put(("status", "RECONECTANDO..."))
                time.sleep(1)

    def _send(self, data):
        if self.connected:
            try:
                self.send_q.put_nowait(data)
            except queue.Full:
                pass

    def _sender(self, ws, q):
        while True:
            try:
                data = q.get(timeout=KEEPALIVE_S)
            except queue.Empty:
                data = pack(PING)
            if data is None:
                break
            try:
                ws.send(data)
            except Exception:
                break

    def _join(self):
        self._send(pack(JOIN, json.dumps({"name": self.name, "channel": str(self.channel)}).encode()))

    def _reader(self, ws):
        try:
            for raw in ws:
                if isinstance(raw, str):
                    continue
                t, data = unpack(raw)
                if t == AUDIO:
                    if self.rx_active and not self.rx_end_pending:
                        x = np.frombuffer(data, np.int16).astype(np.float32) / 32768
                        self.voice.append(self.fx.process(x))
                elif t == TX_START:
                    self.rx_from = data.decode(errors="replace")
                    self.fx.reset()
                    self.voice.clear()
                    self.prebuffering = True
                    self.rx_end_pending = False
                    self.rx_active = True
                    self.play("rx_start")
                    self.ui_q.put(("rx_start", self.rx_from))
                elif t == TX_END:
                    if self.rx_active:
                        self.rx_end_pending = True
                elif t == BUSY:
                    self.tx = False
                    self.play("busy")
                    self.ui_q.put(("busy", data.decode(errors="replace")))
                elif t == INFO:
                    self.ui_q.put(("info", json.loads(data)))
        except (ConnectionClosed, OSError, ValueError):
            pass

    def set_name(self, name):
        self.name = name
        if self.connected:
            self._join()

    # ---- controles
    def ptt_down(self):
        if self.tx or not self.connected:
            return
        if self.rx_active:  # alguien habla: half-duplex
            self.play("busy")
            self.ui_q.put(("busy", self.rx_from))
            return
        self.tx = True
        self.play("ptt_press")
        self._send(pack(TX_START))

    def ptt_up(self):
        if not self.tx:
            return
        self.tx = False
        if ROGER_BEEP_TX:
            beep = self.sounds["ptt_release"]
            pad = (-len(beep)) % FRAME
            beep = np.concatenate([beep, np.zeros(pad, np.float32)])
            pcm = (np.clip(beep, -1, 1) * 32767).astype(np.int16)
            for i in range(0, len(pcm), FRAME):
                self._send(pack(AUDIO, pcm[i:i + FRAME].tobytes()))
        self._send(pack(TX_END))
        self.play("ptt_release")

    def set_channel(self, ch):
        if self.tx:
            return
        self.channel = (ch - 1) % CHANNELS + 1
        self.rx_active = False
        self.rx_end_pending = False
        self.voice.clear()
        self.play("channel")
        if self.connected:
            self._join()

    def close(self):
        self.running = False
        self.connected = False
        try:
            self.ws.close()
        except Exception:
            pass
        for s in (self.in_stream, self.out_stream):
            try:
                s.stop()
                s.close()
            except Exception:
                pass


# ---------------------------------------------------------------- interfaz
BG = "#1a1d1a"
PANEL = "#262a26"
LCD_BG = "#0d1a0f"
LCD_FG = "#5cff7a"
TXT = "#c8d0c8"
RED = "#ff3b3b"
GREEN = "#3bff6a"


class RadioUI:
    def __init__(self, radio: Radio, cfg: dict):
        self.r = radio
        self.cfg = cfg
        self._release_job = None
        self._status_restore = None

        root = self.root = tk.Tk()
        root.title("Radio")
        root.configure(bg=BG)
        root.resizable(False, False)

        # nombre (se guarda solo; Enter o click fuera para aplicar)
        top_bar = tk.Frame(root, bg=BG)
        top_bar.pack(padx=12, pady=(12, 6), fill="x")
        self.e_name = self._entry(top_bar, "Nombre", cfg["name"], 20)
        self.e_name.bind("<Return>", self.apply_name)
        self.e_name.bind("<FocusOut>", self.apply_name)

        # pantalla LCD
        lcd = tk.Frame(root, bg=LCD_BG, highlightbackground="#3a3f3a", highlightthickness=2)
        lcd.pack(padx=12, pady=6, fill="x")
        top = tk.Frame(lcd, bg=LCD_BG)
        top.pack(fill="x", padx=10, pady=(8, 0))
        self.led = tk.Canvas(top, width=16, height=16, bg=LCD_BG, highlightthickness=0)
        self.led_dot = self.led.create_oval(2, 2, 14, 14, fill="#203020", outline="")
        self.led.pack(side="left")
        self.l_users = tk.Label(top, text="", font=("Consolas", 10), fg=LCD_FG, bg=LCD_BG)
        self.l_users.pack(side="right")
        self.l_freq = tk.Label(lcd, font=("Consolas", 24, "bold"), fg=LCD_FG, bg=LCD_BG)
        self.l_freq.pack(padx=10)
        self.l_status = tk.Label(lcd, text="DESCONECTADO", font=("Consolas", 12), fg=LCD_FG, bg=LCD_BG)
        self.l_status.pack(padx=10, pady=(0, 8))

        # canal
        chf = tk.Frame(root, bg=BG)
        chf.pack(pady=4)
        for txt, d in (("◀", -1), ("▶", 1)):
            tk.Button(chf, text=txt, width=4, command=lambda d=d: self.change_channel(d), bg=PANEL, fg=TXT,
                      activebackground="#333", relief="flat", font=("Segoe UI", 12)).pack(side="left", padx=4)

        # PTT
        self.ptt = tk.Label(root, text="PTT\n(mantener ESPACIO)", font=("Segoe UI", 14, "bold"),
                            bg="#3a2020", fg=TXT, width=22, height=4, cursor="hand2")
        self.ptt.pack(padx=12, pady=8)
        self.ptt.bind("<ButtonPress-1>", lambda e: self.r.ptt_down())
        self.ptt.bind("<ButtonRelease-1>", lambda e: self.r.ptt_up())

        # volumen / mic
        vf = tk.Frame(root, bg=BG)
        vf.pack(padx=12, pady=(0, 12), fill="x")
        self._scale(vf, "Volumen", 80, lambda v: setattr(self.r, "volume", int(v) / 100))
        self._scale(vf, "Mic", 100, lambda v: setattr(self.r, "mic_gain", int(v) / 100), maxv=300)

        root.bind("<KeyPress-space>", self._key_down)
        root.bind("<KeyRelease-space>", self._key_up)
        root.bind("<Up>", lambda e: self.change_channel(1))
        root.bind("<Down>", lambda e: self.change_channel(-1))
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.update_lcd()
        root.after(30, self.poll)

    # ---- helpers de widgets
    def _entry(self, parent, label, default, width):
        f = tk.Frame(parent, bg=BG)
        f.pack(side="left", padx=(0, 6))
        tk.Label(f, text=label, bg=BG, fg=TXT, font=("Segoe UI", 8)).pack(anchor="w")
        e = tk.Entry(f, width=width, bg=PANEL, fg=TXT, insertbackground=TXT, relief="flat")
        e.insert(0, default)
        e.pack()
        return e

    def _scale(self, parent, label, init, cmd, maxv=100):
        f = tk.Frame(parent, bg=BG)
        f.pack(side="left", expand=True, fill="x", padx=4)
        tk.Label(f, text=label, bg=BG, fg=TXT, font=("Segoe UI", 8)).pack(anchor="w")
        s = tk.Scale(f, from_=0, to=maxv, orient="horizontal", command=cmd, bg=BG, fg=TXT,
                     troughcolor=PANEL, highlightthickness=0, showvalue=False, length=150)
        s.set(init)
        s.pack(fill="x")

    # ---- teclado (con antirrebote del autorepeat)
    def _typing(self):
        return isinstance(self.root.focus_get(), tk.Entry)

    def _key_down(self, e):
        if self._typing():
            return
        if self._release_job:
            self.root.after_cancel(self._release_job)
            self._release_job = None
            return
        self.r.ptt_down()

    def _key_up(self, e):
        if self._typing():
            return
        self._release_job = self.root.after(40, self._do_release)

    def _do_release(self):
        self._release_job = None
        self.r.ptt_up()

    # ---- acciones
    def toggle_connect(self):
        if self.r.connected:
            self.r.disconnect()
            self.set_status("DESCONECTADO")
            self.b_conn.config(text="Conectar")
            self.l_users.config(text="")
            return
        try:
            self.r.connect(self.e_host.get().strip(), int(self.e_port.get()), self.e_name.get().strip() or "Operador")
        except Exception as ex:
            self.set_status(f"ERROR: {ex}"[:32])
            return
        self.b_conn.config(text="Desconectar")
        self.set_status("LISTO")
        self.root.focus_set()  # sacar foco de los Entry para que ESPACIO sea PTT

    def change_channel(self, d):
        if self.r.tx:
            return
        self.r.set_channel(self.r.channel + d)
        self.update_lcd()
        if self.r.connected:
            self.set_status("LISTO")

    def update_lcd(self):
        freq = BASE_FREQ + (self.r.channel - 1) * FREQ_STEP
        self.l_freq.config(text=f"CH{self.r.channel:02d}  {freq:.5f}")

    def set_status(self, text, temp_ms=0):
        self.l_status.config(text=text)
        if self._status_restore:
            self.root.after_cancel(self._status_restore)
            self._status_restore = None
        if temp_ms:
            self._status_restore = self.root.after(temp_ms, lambda: self.set_status(
                f"RX ◄ {self.r.rx_from}" if self.r.rx_active else ("LISTO" if self.r.connected else "DESCONECTADO")))

    def poll(self):
        try:
            while True:
                ev, data = self.r.ui_q.get_nowait()
                if ev == "rx_start":
                    self.set_status(f"RX ◄ {data}")
                elif ev == "rx_end":
                    self.set_status("LISTO")
                elif ev == "busy":
                    self.set_status(f"OCUPADO: {data}", 1500)
                elif ev == "info":
                    self.l_users.config(text=f"{data.get('users', 0)} en canal")
                elif ev == "disconnected":
                    self.set_status("SIN CONEXIÓN")
                    self.b_conn.config(text="Conectar")
                    self.l_users.config(text="")
        except queue.Empty:
            pass

        if self.r.tx:
            self.led.itemconfig(self.led_dot, fill=RED)
            self.ptt.config(bg="#a02020")
            if not self.l_status.cget("text").startswith("TX"):
                self.set_status("TX ►")
        else:
            self.led.itemconfig(self.led_dot, fill=GREEN if self.r.rx_active else "#203020")
            self.ptt.config(bg="#3a2020")
            if self.l_status.cget("text").startswith("TX"):
                self.set_status("LISTO" if self.r.connected else "DESCONECTADO")
        self.root.after(30, self.poll)

    def on_close(self):
        self.r.close()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    RadioUI(Radio()).run()
