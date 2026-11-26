"""Every vendored OmniSDR module must import without PySide6/Qt."""
import importlib
import pkgutil
import sys

import listening_post._vendor.omnisdr as omni


def test_all_vendored_modules_import_without_qt():
    names = [m.name for m in pkgutil.walk_packages(omni.__path__, omni.__name__ + ".")]
    assert len(names) >= 20
    for name in names:
        importlib.import_module(name)
    assert not any(k.startswith("PySide6") for k in sys.modules)


def test_strings_default_to_english():
    from listening_post._vendor.omnisdr.core.i18n import get_language

    assert get_language() == "en"


def test_client_factory_rejects_unvendored_protocols():
    import pytest
    from listening_post._vendor.omnisdr.core.models import SDRProtocol
    from listening_post._vendor.omnisdr.network import create_sdr_client

    with pytest.raises(ValueError):
        create_sdr_client(SDRProtocol.WEBSDR, None, None)
