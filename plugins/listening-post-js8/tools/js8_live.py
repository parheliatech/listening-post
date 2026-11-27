"""Decode and log JS8 from the 10 m recording as it is written.
usage: js8_live.py START_EPOCH STOP_EPOCH [IQ_DIR]
Logs: ~/.local/share/listening-post/js8/{frames.jsonl, messages.jsonl, messages.csv, stations.json}
and one 'decode' event per message in the listening-post event store."""
import csv, glob, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

START, STOP = float(sys.argv[1]), float(sys.argv[2])
IQ = Path(sys.argv[3]) if len(sys.argv) > 3 else Path.home() / ".local/share/listening-post/iq"
OUT = Path.home() / ".local/share/listening-post/js8"
OUT.mkdir(parents=True, exist_ok=True)
CENTER = 28_077_000
MAIN_DIAL = 28_078_000
SEARCH_DIALS = [28_066_000, 28_070_000, 28_082_000, 28_086_000]  # 28.074 is the FT8 window
PERIODS = {"normal": 15, "fast": 10, "turbo": 6, "slow": 30}
LEAD = 0.3
REPLAY = os.environ.get("JS8_REPLAY") == "1"  # decode an existing recording without waiting


def files():
    out = []
    for j in sorted(glob.glob(str(IQ / "10m_*.json"))):
        m = json.loads(Path(j).read_text())
        c = Path(j).with_suffix(".c16")
        n = c.stat().st_size // 4 if c.exists() else 0
        out.append((m["t0"], m["rate"], c, n))
    return out


def read_window(ta, tb):
    """Complex baseband for [ta, tb) from the hourly files, or None if not written yet."""
    parts, have_end = [], 0.0
    for t0, rate, path, n in files():
        t1 = t0 + n / rate
        have_end = max(have_end, t1)
        a, b = max(ta, t0), min(tb, t1)
        if b <= a:
            continue
        i0, i1 = int((a - t0) * rate), int((b - t0) * rate)
        raw = np.fromfile(path, np.float16, count=2 * (i1 - i0), offset=4 * i0).astype(np.float32)
        parts.append((a, raw[0::2] + 1j * raw[1::2]))
    if have_end < tb:
        return None
    if not parts:
        return np.zeros(0, np.complex64)
    return np.concatenate([p for _, p in sorted(parts, key=lambda x: x[0])]).astype(np.complex64)


def work(task):
    slot, sub, dial = task
    from listening_post import dsp
    from listening_post_js8 import decode_frames
    P = PERIODS[sub]
    bb = read_window(slot - LEAD, slot + P + 0.5)
    if bb is None or len(bb) < 24_000 * P * 0.8:
        return task, None
    audio = dsp.to_audio(bb, 24_000, dial - CENTER, "usb", bw_hz=3900, out_rate=12_000)
    return task, decode_frames(audio, sub, dial_hz=dial, lead_s=LEAD, fmin=80, fmax=3950)


def main():
    from listening_post.config import Config
    from listening_post.events import EventStore
    from listening_post import geo
    from listening_post_js8.assemble import Assembler
    cfg = Config()
    cfg.ensure_dirs()
    qth = geo.parse_position(cfg.qth) if cfg.qth else None
    events = EventStore(cfg.db_path)
    tasks = []
    for sub, P in PERIODS.items():
        t = START
        while t + P <= STOP:
            dials = [MAIN_DIAL] + (SEARCH_DIALS if sub == "normal" else [])
            tasks += [(t, sub, d) for d in dials]
            t += P
    tasks.sort(key=lambda x: (x[0] + PERIODS[x[1]], x[2] != MAIN_DIAL))
    asm = {}
    stations = {}
    fcsv = open(OUT / "messages.csv", "a", newline="")
    cw = csv.writer(fcsv)
    if fcsv.tell() == 0:
        cw.writerow(["utc", "submode", "rf_hz", "snr_db", "callsign", "to", "grid", "distance_km", "complete", "text"])
    ffr, fmsg = open(OUT / "frames.jsonl", "a"), open(OUT / "messages.jsonl", "a")
    n_frames = n_msgs = 0
    last_report = time.time()
    print(f"js8 live: {len(tasks)} decode tasks {time.strftime('%H:%MZ', time.gmtime(START))}-"
          f"{time.strftime('%H:%MZ', time.gmtime(STOP))}", flush=True)

    def log_message(m, dial):
        nonlocal n_msgs
        if not m["text"]:
            return
        dist = None
        if qth and m.get("grid"):
            try:
                dist = round(geo.distance_km(qth, geo.locator_to_latlon(m["grid"])))
            except Exception:
                pass
        m = {**m, "utc": time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime(m["t_start"])), "distance_km": dist,
             "dial_hz": dial}
        fmsg.write(json.dumps(m) + "\n"); fmsg.flush()
        cw.writerow([m["utc"], m["submode"], m["rf_hz"], m["snr_db"], m["callsign"] or "", m["to"] or "",
                     m["grid"] or "", dist if dist is not None else "", m["complete"], m["text"]]); fcsv.flush()
        n_msgs += 1
        if m["callsign"]:
            s = stations.setdefault(m["callsign"], {"first": m["utc"], "count": 0, "best_snr": -99, "grid": None})
            s.update(last=m["utc"], count=s["count"] + 1, best_snr=max(s["best_snr"], m["snr_db"] or -99))
            if m.get("grid"):
                s.update(grid=m["grid"], distance_km=dist)
            (OUT / "stations.json").write_text(json.dumps(stations, indent=1))
        events.add("decode", task="JS8 10 m watch", t_start=m["t_start"], t_end=m["t_start"] + PERIODS[m["submode"]] * m["frames"],
                   f_center=m["rf_hz"], bandwidth=50, confirmed=False,
                   summary=f"JS8 {m['submode']}: {m['text'][:120]}",
                   payload={"decoder": "js8" if m["submode"] == "normal" else f"js8-{m['submode']}",
                            "messages": [{"message": m["text"], "rf_hz": m["rf_hz"], "snr_db": m["snr_db"],
                                          "callsign": m["callsign"], "grid": m["grid"], "to": m["to"]}],
                            "complete": m["complete"], "frames": m["frame_texts"], "distance_km": dist,
                            "stability": "experimental"})
        print(f"  {m['utc'][11:]} {m['submode'][0].upper()} {m['rf_hz'] or 0:>9} {m['snr_db']:+3d} "
              f"{m['text'][:90]}{'' if m['complete'] else ' [partial]'}", flush=True)

    with ProcessPoolExecutor(5) as pool:
        pending = list(tasks)
        while pending:
            now = time.time()
            ready = [t for t in pending if REPLAY or now >= t[0] + PERIODS[t[1]] + 1.0]
            if not ready:
                time.sleep(0.5)
                continue
            ready = ready[:10]
            for t in ready:
                pending.remove(t)
            for task, frames in pool.map(work, ready):
                slot, sub, dial = task
                if frames is None:
                    if REPLAY or time.time() - (slot + PERIODS[sub]) > 120:
                        print(f"  no recording for {time.strftime('%H:%M:%SZ', time.gmtime(slot))} {sub}", flush=True)
                    else:
                        pending.append(task)  # not written yet
                    continue
                for f in frames:
                    ffr.write(json.dumps({"slot": slot, "utc": time.strftime('%H:%M:%SZ', time.gmtime(slot)), **f}) + "\n")
                    n_frames += 1
                ffr.flush()
                a = asm.setdefault((sub, dial), Assembler())
                for m in a.feed(slot, PERIODS[sub], sub, frames):
                    log_message(m, dial)
            if time.time() - last_report > 600:
                last_report = time.time()
                lag = time.time() - min((t[0] + PERIODS[t[1]] for t in pending), default=time.time())
                print(f"{time.strftime('%H:%M:%SZ')} frames {n_frames}, messages {n_msgs}, stations {len(stations)}, "
                      f"queue {len(pending)}, lag {max(0, lag):.0f} s", flush=True)
            if not pending:
                break
            time.sleep(0.2)
    for (sub, dial), a in asm.items():
        for m in a.flush():
            log_message(m, dial)
    print(f"done: frames {n_frames}, messages {n_msgs}, stations {len(stations)}", flush=True)


if __name__ == "__main__":
    main()
