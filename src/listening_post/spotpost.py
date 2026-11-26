"""DX spot posting (SPEC §8, Phase 4f). The only feature that publishes anything, so it is gated:

  * off unless DX_CALLSIGN is set (the spot carries that call as the spotter);
  * a draft must cite a confirmed decode of the spotted call within 3 kHz in the last 30 minutes;
  * drafting sends nothing; posting needs confirm=true on a specific draft;
  * at most one spot per 5 minutes and 10 per day;
  * after posting, the spot is looked for on DX Summit and the result says whether it appeared.
"""
from __future__ import annotations

import re
import socket
import time

from listening_post.errors import BadParam, EtiquetteLimit, UpstreamUnavailable

DEFAULT_CLUSTER = ("dxc.ve7cc.net", 23)
MIN_INTERVAL_S = 300
MAX_PER_DAY = 10
EVIDENCE_WINDOW_S = 1800


class SpotPoster:
    def __init__(self, events, spots, dx_callsign: str | None, cluster: tuple[str, int] = DEFAULT_CLUSTER,
                 connect=None, sleep=time.sleep):
        self.events, self.spots = events, spots
        self.call = (dx_callsign or "").upper() or None
        self.cluster = cluster
        self._connect = connect or (lambda: socket.create_connection(self.cluster, timeout=15))
        self._sleep = sleep
        self.posted: list[float] = []

    def _require_call(self):
        if not self.call:
            raise EtiquetteLimit("DX spot posting is off", hint="set DX_CALLSIGN to your own callsign to enable it")

    # ------------------------------------------------------------------ draft
    def draft(self, dx_call: str, freq_hz: float, comment: str = "", evidence: str | None = None) -> dict:
        self._require_call()
        dx = dx_call.upper().strip()
        if not re.fullmatch(r"[A-Z0-9/]{3,12}", dx):
            raise BadParam(f"not a callsign: {dx_call!r}")
        comment = re.sub(r"[^\x20-\x7E]", "", comment)[:30]
        ev = self._find_evidence(dx, freq_hz, evidence)
        if ev is None:
            raise BadParam(f"no confirmed decode of {dx} within 3 kHz of {freq_hz / 1e3:.1f} kHz in the last 30 min",
                           hint="spots must be backed by something this station decoded; decode it first")
        d = ev["payload"].get("decoder")
        line = f"DX {freq_hz / 1e3:.1f} {dx} {comment or (d.upper() if d else '')}".strip()
        draft = self.events.add("spot_draft", f_center=freq_hz, summary=line,
                                payload={"dx_call": dx, "freq_hz": int(freq_hz), "comment": comment, "line": line,
                                         "spotter": self.call, "evidence": ev["handle"], "posted": False})
        return {"draft": draft, "line": line, "spotter": self.call, "evidence": ev["handle"],
                "note": "nothing has been sent; call dx_spot_post(draft, confirm=true) to publish it"}

    def _find_evidence(self, dx: str, freq_hz: float, handle: str | None) -> dict | None:
        rows = [self.events.get(handle)] if handle else self.events.query(
            kind="decode", confirmed=True, t_min=time.time() - EVIDENCE_WINDOW_S, text=dx, limit=100)
        for ev in rows:
            if not ev.get("confirmed") or ev["kind"] != "decode" or time.time() - ev["t_start"] > EVIDENCE_WINDOW_S:
                continue
            for m in ev["payload"].get("messages") or [{"message": ev["payload"].get("text", "")}]:
                txt = " ".join(str(m.get(k) or "") for k in ("message", "frame", "text"))
                f = m.get("rf_hz") or ev["f_center"] or 0
                if re.search(rf"(?<![A-Z0-9]){re.escape(dx)}(?![A-Z0-9])", txt) and abs(f - freq_hz) <= 3_000:
                    return ev
        return None

    # ------------------------------------------------------------------ post
    def post(self, draft_handle: str, confirm: bool, verify_s: float = 90.0) -> dict:
        self._require_call()
        if confirm is not True:
            raise BadParam("posting publishes a spot to the DX cluster network: pass confirm=true to do it")
        d = self.events.get(draft_handle)
        if d["kind"] != "spot_draft":
            raise BadParam(f"{draft_handle} is not a spot draft")
        p = d["payload"]
        if p.get("posted"):
            raise BadParam(f"{draft_handle} was already posted")
        now = time.time()
        self.posted = [t for t in self.posted if now - t < 86_400]
        if self.posted and now - self.posted[-1] < MIN_INTERVAL_S:
            raise EtiquetteLimit(f"one spot per {MIN_INTERVAL_S // 60} minutes; next in {MIN_INTERVAL_S - (now - self.posted[-1]):.0f} s")
        if len(self.posted) >= MAX_PER_DAY:
            raise EtiquetteLimit(f"daily limit of {MAX_PER_DAY} spots reached")
        transcript = self._send(p["line"])
        self.posted.append(time.time())
        self.events.update(draft_handle, payload_merge={"posted": True, "posted_at": time.time(), "cluster": list(self.cluster)})
        verified = self._read_back(p["dx_call"], p["freq_hz"], verify_s)
        res = {"draft": draft_handle, "line": p["line"], "cluster": f"{self.cluster[0]}:{self.cluster[1]}",
               "cluster_reply": transcript[-300:], "verified": verified is not None,
               **({"seen_on_dxsummit": verified} if verified else
                  {"note": "not yet visible on DX Summit; it may still propagate — check dx_spots later"})}
        res["event"] = self.events.add("spot_posted", f_center=p["freq_hz"], summary=p["line"],
                                       confirmed=verified is not None, payload=res)
        return res

    def _send(self, line: str) -> str:
        try:
            s = self._connect()
        except OSError as e:
            raise UpstreamUnavailable(f"cannot reach DX cluster {self.cluster[0]}: {e}") from None
        s.settimeout(10)
        got = b""

        def read_until(pats, t=10.0):
            nonlocal got
            end = time.time() + t
            while time.time() < end:
                try:
                    chunk = s.recv(4096)
                except socket.timeout:
                    break
                if not chunk:
                    break
                got += chunk
                if any(p in got.lower() for p in pats):
                    return True
            return False
        try:
            read_until([b"login", b"call"])
            s.sendall(self.call.encode() + b"\r\n")
            read_until([b">", b"dxspider", b"welcome"], 15)
            s.sendall(line.encode() + b"\r\n")
            read_until([line.split()[2].lower().encode(), b"spot", b">"], 10)
            s.sendall(b"bye\r\n")
        finally:
            s.close()
        return got.decode(errors="replace")

    def _read_back(self, dx: str, freq_hz: float, verify_s: float):
        end = time.time() + verify_s
        while True:
            try:
                rows = self.spots.dx_spots(call=dx, limit=20)["spots"]
            except Exception:
                rows = []
            for r in rows:
                if r["spotter"].upper().startswith(self.call) and abs(r["freq_hz"] - freq_hz) <= 1_000:
                    return r
            if time.time() >= end:
                return None
            self._sleep(15)
