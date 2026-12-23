"""Clip time ordering, matching, ambiguity, UI selection and V-JEPA transfer."""
import csv
import os
from types import SimpleNamespace
import subprocess

import numpy as np
import pytest

from deeptrainer import jepa,video_study as video

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")


@pytest.fixture
def ctx(tmp_path):
    return SimpleNamespace(work=tmp_path,memory=2<<30,disk=2<<30,check=lambda:None,progress=lambda *_:None)


def test_track_loss_recovery_and_ambiguity(ctx):
    result=video.study(dict(count=8),ctx)
    track=result["trajectory"]
    for i,r in enumerate(track):
        if i==4:
            assert r["x"] is None and r["status"]=="lost"
        else:
            assert r["x"]==48+10*i and r["y"]==48+4*i and r["confidence"]>.9
    assert track[5]["step_pixels"] is None
    assert track[6]["step_pixels"]==pytest.approx(116**.5)
    with (ctx.work/result["trajectory_csv"]).open() as f:
        records=list(csv.DictReader(f))
    assert records[4]["x"]=="" and records[5]["x"]=="98"
    image=np.zeros((64,64,3),dtype=np.uint8)
    image[10:20,10:20]=165
    find=video._tracker(image,(10,10,10,10))
    image[27:37,38:48]=165
    assert find(image)[2]=="ambiguous"


def test_container_seek_timestamps_and_real_jepa(ctx):
    if not video.decoder():
        pytest.skip("Local FFmpeg pair unavailable")
    ffmpeg,_=video.decoder()
    path=ctx.work/"moving patch.mkv"
    frames=np.zeros((12,64,112,3),dtype=np.uint8)
    for i,frame in enumerate(frames):
        if i!=5:
            frame[8:24,10+3*i:26+3*i]=[220,190,62]
    subprocess.run([ffmpeg,"-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","112x64",
                    "-framerate","8","-i","pipe:0","-c:v","ffv1",path],
                   input=frames.tobytes(),timeout=20,check=True)
    params=dict(video=str(path),start=1,stride=2,count=4,roi=[13/112,8/64,16/112,16/64])
    result=video.study(params,ctx)
    samples=result["trajectory"]
    assert [p["frame"] for p in samples]==[1,3,5,7]
    assert [p["seconds"] for p in samples]==pytest.approx([.125,.375,.625,.875])
    assert [p["x"] for p in samples]==[13,19,None,31]
    paths=[str(ctx.work/f) for f in result["frames_for_lab"]]
    report=jepa.analyze(dict(family="vjepa2",images=paths),ctx)
    assert report["frame_count"]==4 and not report["generated_input"] and report["mean_error"] is not None
    with pytest.raises(ValueError,match="interval"):
        video.study(dict(params,start=10),ctx)


def test_reject_external_excessive_and_bad_media(ctx):
    for params in (dict(video="https://example.org/a.mp4"), dict(video="//host/clip.mp4"),
                   dict(start=-1),dict(count=3),dict(stride=999),dict(args=["-help"]),
                   dict(roi=[.9,.5,.3,.2])):
        with pytest.raises(ValueError):
            video.study(params,ctx)
    bad=ctx.work/"list.mp4"
    bad.write_bytes(b"#EXTM3U\n#EXTINF:1,\nhttps://example.org/resource\n")
    with pytest.raises(ValueError):
        video.study(dict(video=str(bad)),ctx)


def test_scrub_and_draw_roi(ctx):
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from deeptrainer.video_study_ui import Plot
    app=QApplication.instance() or QApplication([])
    plot=Plot()
    plot.resize(975,610)
    plot.load(video.study(dict(count=8),ctx))
    plot.show()
    app.processEvents()
    try:
        sent=[]
        plot.configure.connect(sent.append)
        state=plot.control(dict(frame=4,trail=False,selected=[0,2,4,6]))
        assert "no reliable location" in plot.hint.text()
        assert state==plot.control({})
        with pytest.raises(ValueError):
            plot.control(dict(frame=999))
        assert state==plot.control({})
        reference=plot.view.reference
        a,b=reference.topLeft(),reference.bottomRight()
        QTest.mousePress(plot.view,Qt.MouseButton.LeftButton,pos=(a*.9+b*.1).toPoint())
        QTest.mouseRelease(plot.view,Qt.MouseButton.LeftButton,pos=(a*.65+b*.35).toPoint())
        assert sent[0]["roi"]==pytest.approx([.1,.1,.25,.25],abs=.005)
        assert not plot.grab().isNull()
    finally:
        plot.close()
        plot.deleteLater()
