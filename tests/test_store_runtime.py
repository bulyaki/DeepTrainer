"""A packaged process keeps research available without external installation."""
import json
import sys
import pytest

from deeptrainer import store, optional, engines, video_study, research_controls


@pytest.mark.parametrize("channel",["mac","windows"])
def test_store_worker_and_controller(tmp_path,monkeypatch,channel):
    binary=tmp_path/"Contents/MacOS/DeepTrainer" if channel=="mac" else tmp_path/"DeepTrainer.exe"
    root=binary.parent.parent/"Resources" if channel=="mac" else binary.parent
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(sys,"executable",str(binary))
    monkeypatch.setattr(sys,"platform","darwin" if channel=="mac" else "win32")
    monkeypatch.setattr(sys,"frozen",True,raising=False)
    monkeypatch.setenv("DEEPTRAINER_RESEARCH_PYTHON","unknown")
    assert store.store_profile() is None
    (root/"DeepTrainerStore.json").write_text(json.dumps(dict(store=channel)))
    assert store.store_profile()==channel
    assert optional.run("framework_generate",lambda p,c:42,{},None)==42
    assert video_study.decoder() is None
    catalog=research_controls.catalog()
    assert "fleet.deploy" in catalog and "hub.search" in catalog and "installer.install" not in catalog
    with pytest.raises(PermissionError):
        engines.approve({})
