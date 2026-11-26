"""Typed errors with hints the agent can act on (SPEC §11)."""
from __future__ import annotations


class LPError(Exception):
    code = "error"

    def __init__(self, message: str, hint: str | None = None, **details):
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.details = details

    def to_dict(self) -> dict:
        d = {"error": self.code, "message": self.message}
        if self.hint:
            d["hint"] = self.hint
        if self.details:
            d["details"] = self.details
        return d


class BadFreq(LPError):
    code = "bad_freq"


class BadParam(LPError):
    code = "bad_param"


class NotFound(LPError):
    code = "not_found"


class SourceUnsupported(LPError):
    code = "source_unsupported"


class CapabilityMissing(LPError):
    code = "capability_missing"


class DeviceBusy(LPError):
    code = "device_busy"


class DecoderMissing(LPError):
    code = "decoder_missing"


class EtiquetteLimit(LPError):
    code = "etiquette_limit"


class UpstreamUnavailable(LPError):
    code = "upstream_unavailable"


class Timeout(LPError):
    code = "timeout"
