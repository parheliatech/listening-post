"""Character error rate vs SNR for the vendored CW/RTTY/PSK31 stream decoders on synthetic signals."""
import numpy as np
from listening_post.sim import generators as g
from listening_post._vendor.omnisdr.dsp.digital_decoder import CwStreamDecoder, RttyStreamDecoder, Psk31StreamDecoder

def cer(ref, hyp):
    ref, hyp = ref.strip(), hyp.strip()
    d = np.arange(len(hyp) + 1)
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1] / max(len(ref), 1)

def run(dec, x, blk=1200, cw=False):
    out = ""
    for i in range(0, len(x), blk):
        if cw: dec.update_tone_from_spectrum(x[:i + blk])
        out += dec.process(x[i:i + blk])
    return out

CASES = {
    "cw20":  ("CQ CQ DE W1AW W1AW K", lambda m: g.cw(m, 20, 700), lambda: CwStreamDecoder(), True),
    "rtty":  ("RYRYRY CQ DE W1AW 599 73", lambda m: g.rtty(m), lambda: RttyStreamDecoder(), False),
    "psk31": ("cq cq de w1aw pse k", lambda m: g.psk31(m), lambda: Psk31StreamDecoder(), False),
}
if __name__ == "__main__":
    snrs = [0, -3, -6, -9, -12, -15, -18]
    print("SNR(2.5kHz) " + " ".join(f"{s:>6}" for s in snrs))
    for name, (msg, gen, mk, iscw) in CASES.items():
        row = [np.mean([cer(msg, run(mk(), g.awgn(gen(msg), s, seed=k), cw=iscw)) for k in range(3)]) for s in snrs]
        print(f"{name:11s} " + " ".join(f"{r:6.2f}" for r in row))
