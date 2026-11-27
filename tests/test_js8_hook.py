"""Core side of the JS8 plugin: band plan and registry hook (the decoder itself is GPL, in plugins/)."""
from listening_post import bandplan
from listening_post.decoders import registry


def test_js8_dials():
    assert bandplan.js8_dial_for(28_079_200) == 28_078_000
    assert bandplan.identify(28_079_200)["js8"]["decoder"] == "js8"
    assert "js8" in bandplan.decoder_hints(28_079_200, specific_only=True)
    assert "js8" not in bandplan.decoder_hints(28_075_000, specific_only=True)  # FT8 window


def test_js8_listed_installed_or_not():
    d = registry.REGISTRY["js8"]
    assert d.slot_s in (0.0, 15.0)
    assert d.info()["installed"] == (d.run is not None)
