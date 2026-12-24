"""AC config files: atomic writes and repair of files a crash left zero-filled."""
from irlmap import ac


def test_zeroed_video_ini_is_restored(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "cfg_dir", lambda: tmp_path)
    good = "[VIDEO]\r\nWIDTH=3840\r\nHEIGHT=2160\r\n"
    (tmp_path / "video.ini").write_bytes(b"\0" * 900)
    (tmp_path / "video.ini.irlmap-backup").write_bytes(good.encode())
    assert ac.cfg_broken(tmp_path / "video.ini")
    assert ac.repair_cfg() == ["video.ini"]
    assert (tmp_path / "video.ini").read_bytes() == good.encode()
    assert list(tmp_path.glob("video.ini.broken_*"))
    assert ac.repair_cfg() == []


def test_safe_write_replaces_whole_file(tmp_path):
    p = tmp_path / "race.ini"
    ac.safe_write(p, "[RACE]\nTRACK=x\n")
    ac.safe_write(p, b"[RACE]\nTRACK=y\n")
    assert p.read_text() == "[RACE]\nTRACK=y\n"
    assert not list(tmp_path.glob("*.irlmap-tmp"))
