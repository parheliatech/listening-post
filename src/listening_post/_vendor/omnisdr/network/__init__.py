"""Vendored OmniSDR network clients (Qt-free subset used by listening-post).

Modified from upstream: the client factory no longer imports the Qt-based
WebSDR client, the handshake-only SpyServer client, or OpenWebRX (vendored in Phase 2).
"""
from __future__ import annotations

from listening_post._vendor.omnisdr.core.models import SDRProtocol
from listening_post._vendor.omnisdr.network.base_client import BaseSDRClient
from listening_post._vendor.omnisdr.network.kiwisdr_client import KiwiSDRClient
from listening_post._vendor.omnisdr.network.rtl_tcp_client import RtlTcpClient
from listening_post._vendor.omnisdr.network.simulator_client import SimulatorSDRClient


def create_sdr_client(protocol: SDRProtocol, iq_buffer, dsp_engine, on_status=None, on_stats=None) -> BaseSDRClient:
    mapping = {
        SDRProtocol.SIMULATOR: SimulatorSDRClient,
        SDRProtocol.RTL_TCP: RtlTcpClient,
        SDRProtocol.KIWISDR: KiwiSDRClient,
    }
    try:
        cls = mapping[protocol]
    except KeyError:
        raise ValueError(f"protocol {protocol!r} is not vendored in listening-post") from None
    return cls(iq_buffer, dsp_engine, on_status=on_status, on_stats=on_stats)
