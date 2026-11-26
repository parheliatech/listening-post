"""Score the vendored FT8 decoder against the WSJT-X reference decodes in tests/fixtures/ft8."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from ft8_util import fixtures, load_reference, load_wav_12k, normalize
from listening_post._vendor.omnisdr.dsp.ftx_decoder import FtxDecoder

tot_ref = tot_hit = tot_extra = 0
for wav in fixtures():
    ref = load_reference(wav.with_suffix(".txt"))
    t0 = time.perf_counter()
    got = {normalize(r.message) for r in FtxDecoder().decode_ft8(load_wav_12k(wav))}
    dt = time.perf_counter() - t0
    hit, extra = ref & got, got - ref
    tot_ref += len(ref); tot_hit += len(hit); tot_extra += len(extra)
    print(f"{wav.name:22s} ref={len(ref):2d} hit={len(hit):2d} extra={len(extra):2d} {dt:5.1f}s  extra={sorted(extra)[:3]}")
print(f"TOTAL recall {tot_hit}/{tot_ref} = {tot_hit/max(tot_ref,1):.1%}, extras {tot_extra}")
