"""Record 10 m (28.065-28.089 MHz) as gap-free complex baseband, 24 kS/s, float16 I/Q, hourly files.
usage: rec10m.py START_UTC_EPOCH STOP_UTC_EPOCH"""
import json, sys, time
from pathlib import Path
import numpy as np
from listening_post.config import Config
from listening_post.stations import make_source
from listening_post.capture import StreamDecimator

CENTER_RF = 28_077_000
OUT = Path.home() / ".local/share/listening-post/iq"
start, stop = float(sys.argv[1]), float(sys.argv[2])
wait = start - 20 - time.time()
print(f"recording {time.strftime('%H:%M:%SZ', time.gmtime(start))}-{time.strftime('%H:%M:%SZ', time.gmtime(stop))}; sleeping {wait/60:.0f} min", flush=True)
if wait > 0:
    time.sleep(wait)
cfg = Config()
src = make_source("rtl_tcp", {"gain_db": 40.2}, cfg); src.open()
try:
    fs = src.caps.sample_rate
    # +150 kHz keeps the DC spike well away and the recorded window spur-free on both dongles:
    # on the V4, +250 kHz put upconverter spurs at 28.0694/28.0731 MHz; on the V3 (checked 2026-12-02)
    # +50..+250 kHz showed no spurs >8 dB, and only -150 kHz a weak one at 28.0825 MHz.
    src.tune(CENTER_RF + 150_000)
    dec = StreamDecimator(fs, CENTER_RF - src.center_hz, 24_000)
    rate = dec.out_rate
    chunk = dec.D * int(fs * 0.5 // dec.D)
    total = int((stop - time.time()) * fs)
    fh, hour, n_out, t_first, clip_max = None, None, 0, None, 0.0
    for x in src.stream_iq(total, chunk):
        t_end = time.time()
        y = dec.feed(x)
        if t_first is None:
            t_first = t_end - len(x) / fs - 0.10  # rtl_tcp buffering latency, approx
        clip_max = max(clip_max, src.last_clip_ratio)
        t_y = t_first + n_out / rate
        h = time.strftime("%Y%m%dT%H", time.gmtime(t_y))
        if h != hour:
            if fh: fh.close()
            hour = h
            base = OUT / f"10m_{h}"
            meta = {"t0": t_y, "rate": rate, "center_hz": CENTER_RF, "dtype": "float16 interleaved I/Q",
                    "ppm_applied": src.ppm, "gain_db": src.gain_db, "tuner": src.tuner,
                    "note": "t0 is wall time of the first sample, +-0.2 s"}
            base.with_suffix(".json").write_text(json.dumps(meta, indent=1))
            fh = open(base.with_suffix(".c16"), "ab")
            print("file", base.with_suffix(".c16"), "t0", meta["t0"], flush=True)
        iq = np.empty(2 * len(y), np.float16); iq[0::2] = y.real; iq[1::2] = y.imag
        fh.write(iq.tobytes()); fh.flush()
        n_out += len(y)
        if n_out % (rate * 600) < len(y):
            print(f"{time.strftime('%H:%M:%SZ')} {n_out/rate/60:.0f} min recorded, clip max {clip_max:.4f}, dropped {src.status().get('dropped')}", flush=True)
    if fh: fh.close()
    print("done", n_out / rate / 3600, "h", flush=True)
finally:
    src.close()
