"""DX spot posting gates: off without DX_CALLSIGN, evidence required, confirm required, rate limits,
read-back. The cluster is a fake socket; nothing is published."""
import time

import pytest

from listening_post.errors import BadParam, EtiquetteLimit
from listening_post.events import EventStore
from listening_post.spotpost import SpotPoster


class FakeCluster:
    def __init__(self):
        self.sent = []
        self._q = [b"Please enter your call: "]

    def settimeout(self, t):
        pass

    def recv(self, n):
        import socket
        if self._q:
            return self._q.pop(0)
        raise socket.timeout()

    def sendall(self, b):
        self.sent.append(b.decode().strip())
        if len(self.sent) == 1:
            self._q.append(b"Hello, welcome to DXSpider\r\nN0CALL de TEST >\r\n")
        elif b.startswith(b"DX"):
            self._q.append(b"DX de N0CALL: " + b[3:] + b" >\r\n")

    def close(self):
        pass


class FakeSpots:
    def __init__(self, visible):
        self.visible = visible

    def dx_spots(self, call=None, limit=20, **kw):
        return {"spots": [{"dx_call": call, "spotter": "N0CALL", "freq_hz": 7_075_120}] if self.visible else []}


def _store_with_decode():
    ev = EventStore()
    ev.add("decode", confirmed=True, f_center=7_074_000,
           payload={"decoder": "ft8", "valid": True, "messages": [{"message": "CQ CT3IQ IM12", "rf_hz": 7_075_120}]})
    return ev


def test_off_without_callsign():
    with pytest.raises(EtiquetteLimit):
        SpotPoster(_store_with_decode(), FakeSpots(True), None).draft("CT3IQ", 7_075_100)


def test_draft_needs_evidence():
    p = SpotPoster(_store_with_decode(), FakeSpots(True), "N0CALL")
    with pytest.raises(BadParam):
        p.draft("K1ABC", 7_075_100)  # never decoded
    with pytest.raises(BadParam):
        p.draft("CT3IQ", 14_075_100)  # decoded, but on another band


def test_post_flow_confirm_rate_limit_readback():
    cluster = FakeCluster()
    p = SpotPoster(_store_with_decode(), FakeSpots(True), "N0CALL", connect=lambda: cluster, sleep=lambda s: None)
    d = p.draft("CT3IQ", 7_075_100, "FT8 -14 dB")
    assert d["line"] == "DX 7075.1 CT3IQ FT8 -14 dB" and not cluster.sent  # drafting sends nothing
    with pytest.raises(BadParam):
        p.post(d["draft"], confirm=False)
    r = p.post(d["draft"], confirm=True)
    assert cluster.sent[0] == "N0CALL" and cluster.sent[1] == "DX 7075.1 CT3IQ FT8 -14 dB" and r["verified"]
    with pytest.raises(BadParam):
        p.post(d["draft"], confirm=True)  # already posted
    d2 = p.draft("CT3IQ", 7_075_100)
    with pytest.raises(EtiquetteLimit):
        p.post(d2["draft"], confirm=True)  # 5-minute spacing


def test_readback_reports_unverified():
    p = SpotPoster(_store_with_decode(), FakeSpots(False), "N0CALL", connect=lambda: FakeCluster(), sleep=lambda s: None)
    r = p.post(p.draft("CT3IQ", 7_075_100)["draft"], confirm=True, verify_s=0)
    assert not r["verified"] and "not yet visible" in r["note"]
