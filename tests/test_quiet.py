"""Quiet test starts change only two AC settings and put them back (irlmap/quiet.py)."""
from irlmap import quiet

AUDIO = b"[HEADER]\r\nVERSION=1\r\n\r\n[LEVELS]\r\nMASTER=0.50\r\nENGINE=1.0\r\n"
VIDEO = b"[CAMERA]\nMODE=OCULUS\n[VIDEO]\nAASAMPLES=4\nFULLSCREEN=1\nWIDTH=3840\n"


def test_swap_and_restore(tmp_path):
    (tmp_path / "audio.ini").write_bytes(AUDIO)
    (tmp_path / "video.ini").write_bytes(VIDEO)
    quiet.apply(tmp_path)
    assert b"MASTER=0.0\r\n" in (tmp_path / "audio.ini").read_bytes()
    assert b"FULLSCREEN=0\n" in (tmp_path / "video.ini").read_bytes()
    quiet.apply(tmp_path)          # a second start after a killed test must not take the quiet values for the user's
    v = (tmp_path / "video.ini")
    v.write_bytes(v.read_bytes().replace(b"MODE=OCULUS", b"MODE=DEFAULT"))   # changed meanwhile: stays
    quiet.restore(tmp_path)
    assert (tmp_path / "audio.ini").read_bytes() == AUDIO
    assert v.read_bytes() == VIDEO.replace(b"OCULUS", b"DEFAULT")
    assert not (tmp_path / quiet.STATE).exists()
    quiet.restore(tmp_path)        # nothing left to do
