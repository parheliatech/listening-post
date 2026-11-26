"""Character error rate vs SNR for every native text decoder (SPEC §5, §10).

SNR is in a 2.5 kHz bandwidth (WSJT-X convention), noise from listening_post.sim.generators.awgn.
Run as a script for the full table; tests import `measure` for their regression floors.
"""
from __future__ import annotations

import numpy as np

from listening_post.sim import generators as g

MSG = "CQ CQ DE W1AW W1AW PSE K"


def cer(ref: str, hyp: str) -> float:
    """Edit distance of the reference against its best-matching stretch of the hypothesis
    (semi-global: decoded noise before or after the message is not counted), per reference char."""
    ref, hyp = " ".join(ref.split()), " ".join(hyp.split())
    d = np.zeros(len(hyp) + 1, dtype=int)  # free leading hypothesis characters
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return min(1.0, int(d.min()) / max(len(ref), 1))  # free trailing ones


def _stream(make, blk=1200, cw=False, out_index=None):
    def run(x):
        dec, out = make(), []
        for i in range(0, len(x), blk):
            if cw:
                dec.update_tone_from_spectrum(x[: i + blk])
            r = dec.process(x[i:i + blk])
            out.append(r[out_index] if out_index is not None else r)
        return "".join(out)
    return run


def _cases():
    from listening_post._vendor.omnisdr.dsp import amtor_decoder as am, olivia_decoder as ol, pactor_decoder as pa
    from listening_post._vendor.omnisdr.dsp.digital_decoder import CwStreamDecoder, Psk31StreamDecoder, RttyStreamDecoder

    def olivia(tones, bw):
        def mk():
            d = ol.OliviaStreamDecoder()
            d.set_variant(tones, bw)
            return d
        return (lambda m: ol.encode_olivia_audio(m, tones, bw), _stream(mk, out_index=1))

    def amtor():
        def mk():
            d = am.AmtorStreamDecoder()
            d.set_variant("FEC")
            return d
        return (lambda m: am.encode_amtor_audio(m, "FEC"), _stream(mk))

    def pactor():
        def mk():
            d = pa.PactorStreamDecoder()
            d.set_variant("P1_100")
            return d
        return (lambda m: pa.encode_pactor_audio(m, "P1_100"), _stream(mk, out_index=1))

    from listening_post.decoders import cw as cw_new

    return {
        "cw_vendored": (lambda m: g.cw(m, 20, 700), _stream(CwStreamDecoder, cw=True)),
        "cw": (lambda m: g.cw(m, 20, 700), lambda x: cw_new.decode(x)["text"]),
        "cw_12wpm": (lambda m: g.cw(m, 12, 600), lambda x: cw_new.decode(x)["text"]),
        "cw_30wpm": (lambda m: g.cw(m, 30, 850), lambda x: cw_new.decode(x)["text"]),
        "rtty": (lambda m: g.rtty(m), _stream(RttyStreamDecoder)),
        "psk31": (lambda m: g.psk31(m.lower()), _stream(Psk31StreamDecoder)),
        "olivia_8_250": olivia(8, 250),
        "olivia_16_500": olivia(16, 500),
        "olivia_32_1000": olivia(32, 1000),
        "amtor_fec": amtor(),
        "pactor1": pactor(),
    }


CASES = None


def measure(name: str, snr_db: float | None, seeds=(0, 1, 2), msg: str = MSG) -> float:
    global CASES
    CASES = CASES or _cases()
    gen, run = CASES[name]
    ref = msg.lower() if name == "psk31" else msg
    clean = gen(msg).astype(np.float32)
    clean = clean / (np.max(np.abs(clean)) + 1e-9) * 0.5
    # streaming decoders have latency (Olivia interleaves over several symbols): give them trailing
    # audio to flush, as continuing traffic would on air
    clean = np.concatenate([clean, np.zeros(3 * 12_000, dtype=np.float32)])
    if snr_db is None:
        return cer(ref.upper(), run(clean).upper())
    return float(np.mean([cer(ref.upper(), run(g.awgn(clean, snr_db, seed=s)).upper()) for s in seeds]))


if __name__ == "__main__":
    import sys
    import time
    names = sys.argv[1:] or list(_cases())
    snrs = [None, 6, 0, -3, -6, -9, -12, -15]
    print(f"{'decoder':16s} " + " ".join(f"{'clean' if s is None else s:>6}" for s in snrs))
    for n in names:
        t = time.time()
        row = [measure(n, s, seeds=(0, 1)) for s in snrs]
        print(f"{n:16s} " + " ".join(f"{r:6.2f}" for r in row) + f"   ({time.time() - t:.0f}s)")
