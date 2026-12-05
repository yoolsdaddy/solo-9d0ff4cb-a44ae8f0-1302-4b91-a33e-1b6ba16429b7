"""Integration tests for the Flask shared-weight checkpoint demo."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest

from app.app import create_app
from app import model


@pytest.fixture()
def app(tmp_path):
    return create_app(data_dir=str(tmp_path), secret_key="test-key")


@pytest.fixture()
def client(app):
    return app.test_client()


def _session_state(app, client):
    sid = client.session_transaction().get("sid") if False else None
    with client.session_transaction() as sess:
        sid = sess.get("sid")
    return app.extensions["demo_store"].read(sid)


def _npz(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def test_healthz(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.get_data(as_text=True) == "ok"


def test_index_renders_and_shows_sizes(client):
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "共享权重检查点验证" in body
    assert "全量 NPZ" in body and "共享权重 NPZ" in body


def test_initial_values_look_shared_but_independent(client, app):
    state = _session_state(app, client)
    embed = np.asarray(state["embed"])
    bias = np.asarray(state["bias"])
    assert np.allclose(embed, bias)


def test_train_merges_tied_gradients_and_updates_independent(client, app):
    client.post("/train")
    state = _session_state(app, client)
    embed = np.asarray(state["embed"])
    bias = np.asarray(state["bias"])

    grads = model.batch_gradients(model.initial_params())
    expected_embed = model.initial_params().embed - model.LR * model.merged_embed_gradient(grads)
    expected_bias = model.initial_params().bias - model.LR * grads["bias"]
    assert np.allclose(embed, expected_embed, atol=1e-12)
    assert np.allclose(bias, expected_bias, atol=1e-12)
    # Shared and independent weights start identical and must now diverge.
    assert np.max(np.abs(embed - bias)) > 0


def test_export_then_verify_both_formats(client, app):
    client.post("/train")
    for fmt in (model.FORMAT_FULL, model.FORMAT_TIED):
        client.post("/export", data={"fmt": fmt})
        client.post("/verify", data={"fmt": fmt})
        result = _session_state(app, client)["last_verify"]
        assert result["ok"] is True
        assert result["max_after_two_steps_diff"] == 0.0
        assert result["exact_match_after_two_steps"] is True
        assert result["tied_recheck"]["loaded_max_deviation"] == 0.0
        assert result["tied_recheck"]["continuous_max_deviation"] == 0.0
        # The independent weight moved differently from the shared tensor.
        assert result["independent_divergence_after_two_steps"] > 0


def test_verify_detects_difference_when_checkpoint_is_stale(client, app):
    client.post("/export", data={"fmt": model.FORMAT_FULL})
    # Keep training after exporting: the checkpoint no longer matches.
    client.post("/train")
    client.post("/verify", data={"fmt": model.FORMAT_FULL})
    result = _session_state(app, client)["last_verify"]
    assert result["ok"] is True
    assert result["max_after_two_steps_diff"] > 0


def test_download_returns_npz_readable_array_by_array(client):
    client.post("/export", data={"fmt": model.FORMAT_FULL})
    resp = client.get("/download?fmt=full_npz")
    assert resp.status_code == 200
    assert resp.mimetype == "application/octet-stream"
    data = np.load(io.BytesIO(resp.data), allow_pickle=False)
    assert set(data.files) == {"embed", "head", "bias"}
    assert data["embed"].shape == (model.V, model.D)
    assert np.allclose(data["embed"].T, data["head"])

    client.post("/export", data={"fmt": model.FORMAT_TIED})
    resp = client.get("/download?fmt=tied_npz")
    data = np.load(io.BytesIO(resp.data), allow_pickle=False)
    assert "tied_weights" in data.files and "__binding__" in data.files
    binding = json.loads(str(data["__binding__"]))
    assert binding["tied_weights"]["head"]["transform"] == "transpose"


def test_upload_good_checkpoint_applies_to_current_model(client, app):
    good = _npz(
        embed=np.ones((model.V, model.D)),
        head=np.ones((model.V, model.D)).T,
        bias=np.zeros((model.V, model.D)),
    )
    resp = client.post(
        "/load",
        data={"checkpoint": (io.BytesIO(good), "good.npz")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    body = resp.get_data(as_text=True)
    assert "加载成功" in body
    state = _session_state(app, client)
    assert np.allclose(np.asarray(state["embed"]), np.ones((model.V, model.D)))


def test_upload_mismatched_tied_arrays_is_rejected_and_model_kept(client, app):
    before = _session_state(app, client)
    embed = np.zeros((model.V, model.D))
    head = np.zeros((model.D, model.V))
    head[0, 0] = 5.0  # deliberately inconsistent with embed.T
    bad = _npz(embed=embed, head=head, bias=np.zeros((model.V, model.D)))
    resp = client.post(
        "/load",
        data={"checkpoint": (io.BytesIO(bad), "bad.npz")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    body = resp.get_data(as_text=True)
    assert "加载被拒绝" in body
    after = _session_state(app, client)
    assert np.allclose(np.asarray(before["embed"]), np.asarray(after["embed"]))
    assert np.allclose(np.asarray(before["bias"]), np.asarray(after["bias"]))
    assert after["last_load"]["loaded"] is False
    assert "互相矛盾" in after["last_load"]["reason"]


def test_upload_missing_array_is_rejected(client, app):
    bad = _npz(embed=np.zeros((model.V, model.D)), bias=np.zeros((model.V, model.D)))
    client.post(
        "/load",
        data={"checkpoint": (io.BytesIO(bad), "missing.npz")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    last = _session_state(app, client)["last_load"]
    assert last["loaded"] is False
    assert "缺少" in last["reason"]


def test_gradient_check_merged_tied_update():
    p = model.initial_params()
    eps = 1e-6

    def mean_loss(params):
        # Each sample's loss is already divided by the batch size, so summing
        # the per-sample losses yields the mean batch loss used by the gradients.
        return sum(
            model._sample_loss_and_grads(params, s, len(model.SAMPLES))[0]
            for s in model.SAMPLES
        )

    grads = model.batch_gradients(p)
    merged = model.merged_embed_gradient(grads)
    numeric = np.zeros_like(merged)
    for i in range(model.V):
        for j in range(model.D):
            a = p.copy()
            a.embed[i, j] += eps
            a.head = a.embed.T
            b = p.copy()
            b.embed[i, j] -= eps
            b.head = b.embed.T
            numeric[i, j] = (mean_loss(a) - mean_loss(b)) / (2 * eps)
    assert np.max(np.abs(numeric - merged)) < 1e-6


def test_tied_and_independent_weights_diverge_after_steps():
    p = model.initial_params()
    q = model.train_steps(p, 2)
    assert np.max(np.abs(q.head - q.embed.T)) == 0.0
    assert np.max(np.abs(q.bias - q.embed)) > 0.1


@pytest.mark.parametrize("exporter", ["export_full_npz", "export_tied_npz"])
def test_checkpoint_round_trip_is_exact(exporter):
    p = model.train_steps(model.initial_params(), 3)
    raw = getattr(model, exporter)(p)
    loaded, report = model.load_npz(raw, p)
    assert report["loaded"] is True
    assert loaded is not None
    assert model.max_abs_diff(loaded, p) == {"embed": 0.0, "head": 0.0, "bias": 0.0}
