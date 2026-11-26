"""SpyServer source against a protocol-speaking fake: handshake, decimation choice, I/Q window limits,
no device control without permission, and APRS decoded through the tool layer."""
import pytest

from fake_spyserver import FakeSpyServer
from listening_post.sources import spyserver as ss
from listening_post.sources.sim import SimSignal
from test_server import app, call, ok  # noqa: F401


@pytest.fixture()
def srv():
    s = FakeSpyServer([SimSignal(144_390_000, "nfm", -20, "aprs:W1AW-9>APRS:!4140.00N/07240.00W>via spyserver",
                                 deviation_hz=3000)], center=144_500_000)
    yield s
    s.close()


def test_handshake_and_limits(app, srv):
    st, status, far = call(app, ("station_open", {"kind": "spyserver", "params": {"host": "127.0.0.1", "port": srv.port}}),
                           ("station_status", {"station": "st-1"}),
                           ("tune", {"station": "st-1", "freq": "146.9M"}))
    caps = ok(st)["capabilities"]
    assert srv.hello == (ss.PROTOCOL_VERSION, "listening-post")
    assert caps["sample_rate"] == 300_000 and caps["min_hz"] == 143_900_000 and caps["max_hz"] == 145_100_000
    import time
    for _ in range(50):  # the fake processes commands asynchronously
        if any(k == ss.SET_STREAMING_ENABLED for k, _ in srv.settings):
            break
        time.sleep(0.05)
    sent = dict((k, v) for k, v in srv.settings)
    assert sent[ss.SET_IQ_DECIMATION] == (3,) and sent[ss.SET_STREAMING_MODE] == (ss.STREAM_TYPE_IQ,)
    assert ss.SET_GAIN not in sent  # never touches a shared device without control
    assert not ok(status)["source"]["can_control"]
    assert far.is_error and "outside this SpyServer" in far.structured_content["message"]


def test_aprs_through_spyserver(app, srv):
    _, d = call(app, ("station_open", {"kind": "spyserver", "params": {"host": "127.0.0.1", "port": srv.port}}),
                ("decode", {"station": "st-1", "freq": "144.39M", "decoder": "afsk1200", "duration_s": 4}))
    res = ok(d)["result"]
    assert res["confirmed"] == "afsk1200" and "W1AW-9>APRS" in res["attempts"][0]["text"]
