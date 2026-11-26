"""WebSDR source with a fake stream: band list parsing, tuning by band, mode params, audio path + decode."""
import threading
import time

import numpy as np

from listening_post.sim import generators as g
from listening_post.sources.websdr import parse_bandinfo
from test_server import app, call, ok  # noqa: F401

BANDINFO = """var nbands=2;
var bandinfo= [
  { centerfreq: 7100.000, samplerate: 384.000, tuningstep: 0.03, maxlinbw: 7.1, vfo: 7100.0, maxzoom: 8, name: '40m',
    scaleimgs: [["tmp/a.png"]] },
  { centerfreq: 14175.000, samplerate: 384.000, tuningstep: 0.03, maxlinbw: 7.1, vfo: 14175.0, maxzoom: 8, name: '20m',
    scaleimgs: [["tmp/b.png"]] }
];"""


class FakeStream:
    instances = []

    def __init__(self, url, on_audio):
        self.on_audio, self.params, self._run = on_audio, [], False
        self.audio = (g.rtty("RYRYRY CQ CQ DE W1AW W1AW K DE W1AW K") * 1.5)
        FakeStream.instances.append(self)

    def start(self, f, band, lo, hi, mode):
        self.params.append(dict(f=f, band=band, lo=lo, hi=hi, mode=mode))
        self._run = True
        threading.Thread(target=self._feed, daemon=True).start()

    def _feed(self):
        from scipy import signal as sps
        a8 = sps.resample_poly(self.audio, 2, 3).astype(np.float32)  # the server sends 8 kHz
        i = 0
        while self._run:
            blk = a8[np.arange(i, i + 800) % len(a8)]
            self.on_audio((blk * 32767).astype(np.int16), 8000)
            i += 800
            time.sleep(0.025)  # 4× real time

    def send_params(self, **kw):
        self.params.append({k: v for k, v in kw.items() if v is not None})

    def stop(self):
        self._run = False


def test_parse_bandinfo():
    b = parse_bandinfo(BANDINFO)
    assert [x["name"] for x in b] == ["40m", "20m"] and b[0]["lo_hz"] == 6_908_000 and b[1]["hi_hz"] == 14_367_000


def test_websdr_station_tunes_and_decodes(app, monkeypatch):
    from listening_post.sources import websdr as w
    orig = w.WebSDRSource.__init__

    def init(self, url, client_name="listening-post", fetch=None, stream_factory=None):
        orig(self, url, client_name, fetch=lambda u: BANDINFO, stream_factory=FakeStream)
    monkeypatch.setattr(w.WebSDRSource, "__init__", init)
    st, far, dec = call(app, ("station_open", {"kind": "websdr", "params": {"url": "http://websdr.example:8901"}}),
                        ("tune", {"station": "st-1", "freq": "3.5M"}),
                        ("decode", {"station": "st-1", "freq": "14.083M", "decoder": "rtty"}))
    caps = ok(st)["capabilities"]
    assert caps["provides_audio"] and not caps["provides_iq"] and caps["min_hz"] == 6_908_000
    assert far.is_error and "40m" in far.structured_content["hint"]
    d = ok(dec)["result"]
    assert d["confirmed"] == "rtty" and "W1AW" in d["attempts"][0]["text"]
    last = [p for p in FakeStream.instances[-1].params if "band" in p][-1]
    assert last["band"] == 1 and abs(last["freq_khz"] - (14_083 - 2.21)) < 0.01 and last["mode"] == 0 and last["lo_khz"] > 0
