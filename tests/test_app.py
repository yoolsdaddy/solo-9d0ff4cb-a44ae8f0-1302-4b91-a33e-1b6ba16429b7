"""Integration tests for the Flask shared-weight checkpoint demo."""

from __future__ import annotations

import io
import json
import threading

import numpy as np
import pytest

from app.app import create_app
from app import model
from app.batch import BatchError, run_csv_batch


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


# ---------------------------------------------------------------------------
# Optimized batch training
# ---------------------------------------------------------------------------


def _brute_force_rows(params, rows):
    """Per-row gradient accumulation, the reference the batch must match."""
    grads = {k: np.zeros_like(v) for k, v in vars(params).items()}
    for counts, target in rows:
        x = np.asarray(counts, dtype=np.float64)
        logits, hidden = model._forward(params, x)
        probs = model._softmax(logits)
        dlogits = probs.copy()
        dlogits[model.VOCAB.index(target)] -= 1.0
        dlogits /= len(rows)
        grads["head"] += np.outer(hidden, dlogits)
        dhidden = dlogits @ params.head.T
        grads["embed"] += np.outer(x, dhidden)
        grads["bias"] += np.outer(x, dhidden)
    return grads


def _write_csv(tmp_path, text):
    path = tmp_path / "batch.csv"
    path.write_text(text, encoding="utf-8")
    return path


MIXED_CSV = (
    "0,0,0,1,1,b\n"
    "0,0,0,1,1,a\n"
    "2,0,0,0,0,c\n"
    "2,0,0,0,0,c\n"
    "1,1,0,0,1,d\n"
)


def test_builtin_samples_forward_only_distinct_bags():
    # Six samples, five distinct bags: the duplicate bag is forwarded once.
    stats = model.BAG_STATS
    assert stats == {
        "sample_count": 6,
        "bag_count": 5,
        "forward_count": 5,
        "peak_bags": 5,
    }
    # The optimized gradients still equal the old per-row accumulation.
    p = model.initial_params()
    grads = model.batch_gradients(p)
    zeros = {
        "embed": np.zeros_like(p.embed),
        "head": np.zeros_like(p.head),
        "bias": np.zeros_like(p.bias),
    }
    for sample in model.SAMPLES:
        _, de, dh, db = model._sample_loss_and_grads(p, sample, len(model.SAMPLES))
        zeros["embed"] += de
        zeros["head"] += dh
        zeros["bias"] += db
    for key in grads:
        assert np.max(np.abs(grads[key] - zeros[key])) < 1e-12


def test_builtin_path_handles_same_bag_with_different_targets():
    """Bags repeated with different targets are still forwarded once."""
    rng = np.random.default_rng(7)
    base = [
        np.array(v, dtype=np.float64)
        for v in ([0, 0, 0, 1, 1], [1, 1, 0, 0, 1], [1, 1, 0, 0, 0], [1, 1, 0, 1, 0], [1, 0, 1, 0, 1])
    ]
    samples = [
        {"id": i, "x": base[i % 5], "target": model.VOCAB[rng.integers(0, 5)]}
        for i in range(20)
    ]
    p = model.initial_params()
    grads, stats = model.batch_gradient_stats(p, samples)
    assert stats["bag_count"] == 5 and stats["forward_count"] == 5
    ref = {k: np.zeros_like(v) for k, v in vars(p).items()}
    for s in samples:
        x = s["x"]
        logits, hidden = model._forward(p, x)
        probs = model._softmax(logits)
        dlogits = probs.copy()
        dlogits[model.VOCAB.index(s["target"])] -= 1.0
        dlogits /= len(samples)
        ref["head"] += np.outer(hidden, dlogits)
        dhidden = dlogits @ p.head.T
        ref["embed"] += np.outer(x, dhidden)
        ref["bias"] += np.outer(x, dhidden)
    for key in ref:
        assert np.max(np.abs(grads[key] - ref[key])) < 1e-12


def test_csv_batch_mixed_targets_matches_per_row_accumulation(tmp_path):
    path = _write_csv(tmp_path, MIXED_CSV)
    p = model.initial_params()
    result = run_csv_batch(p, path, max_bags_in_memory=2)

    reference = model.sgd_train_step_from_grads(
        p,
        _brute_force_rows(
            p,
            [
                ((0, 0, 0, 1, 1), "b"),
                ((0, 0, 0, 1, 1), "a"),
                ((2, 0, 0, 0, 0), "c"),
                ((2, 0, 0, 0, 0), "c"),
                ((1, 1, 0, 0, 1), "d"),
            ],
        ),
    )
    diff = model.max_abs_diff(result.params, reference)
    assert max(diff.values()) < 1e-12
    assert result.sample_count == 5
    assert result.bag_count == 3
    assert result.forward_count == 3
    # The per-chunk working set never exceeds the configured cap.
    assert result.peak_bags <= 2
    assert result.max_bags_in_memory == 2
    assert result.chunk_count == 2


def test_csv_batch_cap_one_keeps_single_bag_in_memory(tmp_path):
    path = _write_csv(tmp_path, MIXED_CSV)
    p = model.initial_params()
    result = run_csv_batch(p, path, max_bags_in_memory=1)
    assert result.peak_bags == 1
    assert result.chunk_count == 3
    assert result.forward_count == 3
    reference = model.sgd_train_step_from_grads(
        p,
        _brute_force_rows(
            p,
            [
                ((0, 0, 0, 1, 1), "b"),
                ((0, 0, 0, 1, 1), "a"),
                ((2, 0, 0, 0, 0), "c"),
                ((2, 0, 0, 0, 0), "c"),
                ((1, 1, 0, 0, 1), "d"),
            ],
        ),
    )
    assert max(model.max_abs_diff(result.params, reference).values()) < 1e-12


@pytest.mark.parametrize(
    "bad, fragment",
    [
        ("0,0,0,101,0,a\n", "超出范围"),
        ("0,0,0,-1,0,a\n", "超出范围"),
        ("0,0,0,1,0,z\n", "目标词"),
        ("0,0,1.5,1,0,a\n", "不是整数"),
        ("0,0,0,1,0\n", "6 列"),
        ("0,0,0,1,0,a,b\n", "6 列"),
        ("\n\n", "没有有效数据行"),
    ],
)
def test_csv_validation_rejects_whole_batch(tmp_path, bad, fragment):
    path = _write_csv(tmp_path, bad)
    with pytest.raises(BatchError) as excinfo:
        run_csv_batch(model.initial_params(), path, max_bags_in_memory=4)
    assert fragment in excinfo.value.describe()


def test_batch_endpoint_commits_once_with_stats(client, app):
    before = _session_state(app, client)
    resp = client.post(
        "/batch",
        data={"csv": (io.BytesIO(MIXED_CSV.encode()), "mixed.csv"), "max_bags": "2"},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    body = resp.get_data(as_text=True)
    assert "批训练已提交" in body
    state = _session_state(app, client)
    assert state["step"] == 1
    assert state["version"] == before["version"] + 1
    stats = state["last_batch"]
    assert stats["ok"] is True
    assert stats["sample_count"] == 5
    assert stats["bag_count"] == 3
    assert stats["forward_count"] == 3
    assert stats["peak_bags"] <= 2
    assert "内存词袋峰值" in body and "实际前向次数" in body

    # Only one SGD update: compare against directly accumulated gradients.
    p = model.initial_params()
    got = model.Params(
        np.asarray(state["embed"]),
        np.asarray(state["embed"]).T.copy(),
        np.asarray(state["bias"]),
    )
    reference = model.sgd_train_step_from_grads(
        p,
        _brute_force_rows(
            p,
            [
                ((0, 0, 0, 1, 1), "b"),
                ((0, 0, 0, 1, 1), "a"),
                ((2, 0, 0, 0, 0), "c"),
                ((2, 0, 0, 0, 0), "c"),
                ((1, 1, 0, 0, 1), "d"),
            ],
        ),
    )
    assert max(model.max_abs_diff(got, reference).values()) < 1e-12
    assert np.max(np.abs(got.head - got.embed.T)) == 0.0


def test_batch_endpoint_invalid_csv_keeps_weights_and_step(client, app):
    client.post("/train")  # take the session to step 1
    before = _session_state(app, client)
    resp = client.post(
        "/batch",
        data={"csv": (io.BytesIO(b"0,0,0,101,0,a\n"), "bad.csv"), "max_bags": "4"},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    body = resp.get_data(as_text=True)
    assert "批更新已放弃" in body
    after = _session_state(app, client)
    assert after["step"] == before["step"]
    assert len(after["embed"]) == len(before["embed"])
    assert np.allclose(np.asarray(after["embed"]), np.asarray(before["embed"]))
    assert after["last_batch"]["ok"] is False
    assert "101" in after["last_batch"]["reason"]


def test_batch_endpoint_rejects_bad_cap(client, app):
    resp = client.post(
        "/batch",
        data={"csv": (io.BytesIO(b"0,0,0,1,0,a\n"), "x.csv"), "max_bags": "0"},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert "内存词袋数上限需在" in resp.get_data(as_text=True)
    state = _session_state(app, client)
    assert state["step"] == 0


def test_batch_abandoned_when_model_changed_during_compute(client, app, monkeypatch):
    """A single-step train / load / reset landing mid-batch abandons the batch."""
    client.post("/batch", data={"csv": (io.BytesIO(MIXED_CSV.encode()), "a.csv"), "max_bags": "8"})
    before = _session_state(app, client)  # step 1 after a successful batch

    real_run = __import__("app.app", fromlist=["run_csv_batch"]).run_csv_batch

    def interleaved(params, *args, **kwargs):
        # Simulate a concurrent single-step update while the batch computes.
        client.post("/train")
        return real_run(params, *args, **kwargs)

    monkeypatch.setattr("app.app.run_csv_batch", interleaved)
    resp = client.post(
        "/batch",
        data={"csv": (io.BytesIO(MIXED_CSV.encode()), "b.csv"), "max_bags": "8"},
        follow_redirects=True,
    )
    body = resp.get_data(as_text=True)
    assert "已放弃此次批更新" in body
    after = _session_state(app, client)
    # The distinguishing single-step train was committed; the batch was not.
    assert after["step"] == before["step"] + 1
    assert after["last_batch"]["ok"] is False
    assert "已被单步训练" in after["last_batch"]["reason"]
    assert np.allclose(
        np.asarray(after["embed"]),
        model.train_step(
            model.Params(
                np.asarray(before["embed"]),
                np.asarray(before["embed"]).T.copy(),
                np.asarray(before["bias"]),
            )
        ).embed,
    )


@pytest.mark.parametrize("op", ["reset", "load"])
def test_batch_abandoned_when_reset_or_load_commits_mid_compute(
    client, app, monkeypatch, op
):
    client.post("/batch", data={"csv": (io.BytesIO(MIXED_CSV.encode()), "a.csv"), "max_bags": "8"})
    before = _session_state(app, client)
    real_run = __import__("app.app", fromlist=["run_csv_batch"]).run_csv_batch

    def interleaved(params, *args, **kwargs):
        if op == "reset":
            client.post("/reset")
        else:
            good = _npz(
                embed=np.ones((model.V, model.D)),
                head=np.ones((model.V, model.D)).T,
                bias=np.zeros((model.V, model.D)),
            )
            client.post(
                "/load",
                data={"checkpoint": (io.BytesIO(good), "good.npz")},
                content_type="multipart/form-data",
            )
        return real_run(params, *args, **kwargs)

    monkeypatch.setattr("app.app.run_csv_batch", interleaved)
    resp = client.post(
        "/batch",
        data={"csv": (io.BytesIO(MIXED_CSV.encode()), "b.csv"), "max_bags": "8"},
        follow_redirects=True,
    )
    assert "已放弃此次批更新" in resp.get_data(as_text=True)
    after = _session_state(app, client)
    assert after["last_batch"]["ok"] is False
    if op == "reset":
        # Reset committed: weights are back at the initial values.
        assert np.allclose(
            np.asarray(after["embed"]), model.initial_params().embed
        )
        assert after["step"] == 0
    else:
        # Load committed: the uploaded weights are the live ones.
        assert np.allclose(np.asarray(after["embed"]), np.ones((model.V, model.D)))
        assert after["step"] == before["step"]


def test_export_or_verify_during_batch_does_not_block_commit(client, app, monkeypatch):
    """Metadata-only actions mid-batch must not abandon a valid batch."""
    client.get("/")  # establish the session cookie before nested requests
    before = _session_state(app, client)
    real_run = __import__("app.app", fromlist=["run_csv_batch"]).run_csv_batch

    def interleaved(params, *args, **kwargs):
        client.post("/export", data={"fmt": model.FORMAT_FULL})
        client.post("/verify", data={"fmt": model.FORMAT_FULL}, follow_redirects=True)
        return real_run(params, *args, **kwargs)

    monkeypatch.setattr("app.app.run_csv_batch", interleaved)
    resp = client.post(
        "/batch",
        data={"csv": (io.BytesIO(MIXED_CSV.encode()), "b.csv"), "max_bags": "8"},
        follow_redirects=True,
    )
    assert "批训练已提交" in resp.get_data(as_text=True)
    after = _session_state(app, client)
    assert after["step"] == before["step"] + 1
    # Verify's report written mid-batch survived the batch commit.
    assert after["last_verify"]["exact_match_after_two_steps"] is True
