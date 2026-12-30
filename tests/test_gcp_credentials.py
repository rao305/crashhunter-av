import os
import stat

import pytest

from crashhunter.utils.gcp_credentials import cleanup_credentials, setup_credentials

SOURCE = "GOOGLE_APPLICATION_CREDENTIALS_JSON"
TARGET = "GOOGLE_APPLICATION_CREDENTIALS"


def test_setup(monkeypatch, capsys, caplog):
    content = '{"token":"unique-test-token"}'
    monkeypatch.setenv(SOURCE, content)
    monkeypatch.delenv(TARGET, raising=False)
    path = setup_credentials()
    try:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert os.environ[TARGET] == str(path)
        assert path.read_text() == content
        assert "unique-test-token" not in caplog.text + str(capsys.readouterr())
    finally:
        cleanup_credentials(path)
    assert not path.exists() and TARGET not in os.environ


def test_bad(monkeypatch, capsys, caplog):
    monkeypatch.setenv(SOURCE, '{"unique-test-token":')
    with pytest.raises(ValueError) as exc:
        setup_credentials()
    assert "unique-test-token" not in repr(exc.value) + caplog.text + str(capsys.readouterr())


def test_unset(monkeypatch, tmp_path):
    monkeypatch.delenv(SOURCE, raising=False)
    monkeypatch.setenv(TARGET, "existing")
    assert setup_credentials(tmp_path / "missing") is None
    assert os.environ[TARGET] == "existing"


def test_proc(tmp_path, monkeypatch, capsys, caplog):
    from crashhunter.utils.gcp_credentials import has_credentials

    monkeypatch.delenv(SOURCE, raising=False)
    proc = tmp_path / "environ"
    proc.write_bytes(b"broken\0OTHER=foo\0" + SOURCE.encode() + b"\0")
    assert not has_credentials(proc) and setup_credentials(proc) is None
    prefix = proc.read_bytes() + SOURCE.encode() + b"="
    proc.write_bytes(prefix + b'{"token":"fake=marker"}\0')
    assert has_credentials(proc)
    path = setup_credentials(proc)
    try:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert path.read_text() == '{"token":"fake=marker"}'
    finally:
        cleanup_credentials(path)
    proc.write_bytes(prefix + b"fake=marker\0")
    with pytest.raises(ValueError) as exc:
        setup_credentials(proc)
    assert "fake=marker" not in repr(exc.value) + caplog.text + str(capsys.readouterr())
