"""Numerical and linked-view invariants for the projection tools."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from deeptrainer.cloud import cloud, EXAMPLES
from deeptrainer.common import canonical


def context(**extras):
    return SimpleNamespace(**dict(dict(memory=2<<30,disk=2<<30,check=lambda:None,progress=lambda *_:None),**extras))


def points(**extras):
    return dict(dict(source="matrix",matrix=[[0,0],[0,0],[1,0],[3,0],[8,0],[8.1,0]],
                   labels=["A","B","C","D","E","F"],groups=["L","L","L","L","R","R"],neighbors=2),
                **extras)


def test_original_neighbors_and_projection():
    data = cloud(points(positions=[5,4,0,2]),context())
    assert data["count"]==4 and data["source_count"]==6 and data["subsampled"]
    first = data["layers"][0]
    assert first["nearest"][0] == [4,2]
    assert first["distances"][0] == pytest.approx([.1,7.1])
    assert np.linalg.norm(np.subtract(first["xyz"][0],first["xyz"][1])) == pytest.approx(.1)
    assert data["preservation"] == 1
    assert sum(first["explained"])==pytest.approx(1)
    same = cloud(points(matrix=[[0,0]]*6,metric="cosine"),context())
    assert same["layers"][0]["nearest"][1] == [0,2]
    assert not np.any(same["layers"][0]["xyz"])
    assert json.loads(canonical(same)) == same


@pytest.mark.parametrize("change",[{"matrix":[[0],[0],[0],[0,1]]},{"labels":["only"]},
   {"matrix":[[float("inf")]]*6},{"matrix":[[False]]*6},{"matrix":[[0]]*1025},
   {"positions":[0,0,2,3]},{"neighbors":6},{"neighbors":1},{"method":"missing"},{"depth":1}])
def test_invalid(change):
    with pytest.raises(ValueError):
        cloud(points(**change),context())


def test_real_activations_and_depth_changes():
    from deeptrainer.common import tiny
    data = cloud(EXAMPLES["cloud"],context())
    c,w = tiny()
    assert len(data["layers"])==2
    expected = w["tokens"][1]+w["positions"][0]
    assert data["layers"][0]["vectors"][0] == expected.tolist()
    assert data["layers"][1]["vectors"][0] != expected.tolist()
    for family in ("ijepa","vjepa2"):
        data = cloud(dict(source=family,positions=[1,4,3,2],depth=-1),context())
        assert data["ids"] == [1,4,3,2] and data["generated"]
        assert data["labels"][0]=="t0 · y0 x1"
        assert data["dimensions"] > 8
        assert len(data["layers"][0]["vectors"]) == 4


def test_umap_fuzzy_clusters_deterministic_and_cancellable():
    rng = np.random.default_rng(8)
    matrix = np.concatenate([rng.normal(x,.06,(15,6)) for x in (-5.,0.,5.)])
    matrix[1] = matrix[0]
    p = dict(source="matrix",matrix=matrix.tolist(),seed=33,neighbors=6,method="umap",epochs=80)
    result = cloud(p,context())
    assert result == cloud(p,context())
    assert result["layers"][0]["xyz"] != cloud(dict(p,method="pca"),context())["layers"][0]["xyz"]
    z = np.array(result["layers"][0]["xyz"])
    distances = np.linalg.norm(z[:,None]-z[None,:],axis=-1)
    np.fill_diagonal(distances,np.inf)
    hits = np.argsort(distances,axis=1)[:,:3]//15 == np.arange(len(z))[:,None]//15
    assert hits.mean() > .7
    assert np.isfinite(z).all()
    from deeptrainer.manifold import umap
    def cancel():
        raise InterruptedError
    with pytest.raises(InterruptedError):
        umap(matrix,neighbors=6,ctx=context(check=cancel))


def test_umap_isolated_vertex_fuzzy_mass():
    from deeptrainer.manifold import _knn_graph, _fuzzy_simplicial_set
    # Nobody chooses row 0, so the symmetric union preserves its outgoing mass.
    x = np.array([0.,10.,11.,12.,13.,14.])
    idx, distances = _knn_graph(abs(x[:,None]-x[None,:]), 3)
    weights = _fuzzy_simplicial_set(idx, distances, len(x))
    assert weights[0,1] == 1.
    assert weights[0].sum() == pytest.approx(np.log2(3), abs=1e-5)


def test_linked_cloud_reopen_filter_lasso_and_keyboard(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from deeptrainer.cloud_ui import Plot
    app = QApplication.instance() or QApplication([])
    plot = Plot()
    plot.resize(940,520)
    plot.show()
    source = tmp_path/"results.json"
    source.write_bytes(canonical(cloud(points(),context())))
    plot.load(json.loads(source.read_bytes()))
    app.processEvents()
    state = plot.control(dict(yaw=1.,zoom=1.1,filter="F",select=[5],rows=True))
    assert state["visible"] == [5]
    assert state["rows"][0]["nearest"][0]==4
    assert state["rows"][0]["vectors"] == [8.1,0]
    plot.control(dict(reset=True,group="R",lasso=[[0,0],[1,0],[1,1],[0,1]]))
    assert plot.control({})["select"] == [4,5]
    plot.control(dict(group="",select=[]))
    q = plot.canvas.projected()[2][0].toPoint()
    QTest.mouseClick(plot.canvas,Qt.MouseButton.LeftButton,pos=q)
    assert plot.control({})["select"] == [2]
    QTest.keyClick(plot.canvas,Qt.Key.Key_Left)
    assert plot.control({})["yaw"] != -.48
    t = cloud(EXAMPLES["cloud"],context())
    plot.load(t)
    plot.control(dict(select=[7],depth=t["layers"][-1]["depth"]))
    assert plot.control(dict(rows=True))["rows"][0]["vectors"] == t["layers"][-1]["vectors"][7]
    assert not plot.grab().isNull()
    plot.close()
    plot.deleteLater()


def test_tsne_annotations_and_input_space_agreement():
    params=points(method="tsne",epochs=80,clusters=2,normalization="zscore",
                  annotations=[dict(id=3,text="boundary")])
    data=cloud(params,context())
    layer=data["layers"][0]
    assert layer["xyz"]==cloud(params,context())["layers"][0]["xyz"]
    assert np.isfinite(layer["xyz"]).all() and np.std(layer["xyz"])>0
    assert layer["effective_clusters"]==2
    assert layer["mutual_information_nats"]==pytest.approx(-(2/3*np.log(2/3)+1/3*np.log(1/3)))
    assert layer["vectors"]==params["matrix"]
    assert layer["tsne"]["iterations"]==80
    for patch in (dict(annotations=[dict(id=6,text="missing")]), dict(clusters=7),
                  dict(matrix=[[1]]*6),dict(normalization="unsupported")):
        with pytest.raises(ValueError):
            cloud({**params,**patch},context())
