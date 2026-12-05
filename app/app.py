"""Flask UI for the shared-weight checkpoint verification demo."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
    has_request_context,
)

from .model import (
    BAG_STATS,
    STEPS,
    V,
    D,
    FORMAT_FULL,
    FORMAT_TIED,
    Params,
    batch_gradient_stats,
    checkpoint_info,
    export_full_npz,
    export_tied_npz,
    initial_params,
    load_npz,
    max_abs_diff,
    max_diff_value,
    npz_sizes,
    train_steps,
    train_step,
    merged_embed_gradient,
)
from .batch import BatchError, run_csv_batch

MAX_UPLOAD_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_BAGS_IN_MEMORY = 64


class StateStore:
    """Tiny per-session JSON store with atomic writes.

    The demo is intentionally single-container / single-process; a process
    lock plus atomic ``os.replace`` keeps concurrent requests consistent.
    ``version`` is bumped by every committed weight/step change so the CSV
    batch can detect that the model was consumed and updated while it was
    computing off-lock.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.exports = root / "exports"
        self.exports.mkdir(parents=True, exist_ok=True)
        self.scratch = root / "scratch"
        self.scratch.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    @contextmanager
    def locked(self):
        with self._lock:
            yield

    def _path(self, sid: str) -> Path:
        return self.root / f"{sid}.json"

    def read(self, sid: str) -> dict[str, Any]:
        with self._lock:
            path = self._path(sid)
            if not path.exists():
                state = self._fresh()
                self.write(sid, state)
                return state
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)

    def write(self, sid: str, state: dict[str, Any]) -> None:
        with self._lock:
            path = self._path(sid)
            tmp = path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(state, fh, ensure_ascii=False, indent=2)
            os.replace(tmp, path)

    def version(self, sid: str) -> int:
        return int(self.read(sid).get("version", 0))

    def mutate(self, sid: str, fn: Any) -> Any:
        """Apply ``fn(state)`` atomically; return fn's result.

        Callers bump ``state["version"]`` themselves when weights or steps
        changed; metadata-only writes leave it untouched.
        """
        with self._lock:
            state = self.read(sid)
            return fn(state)

    def try_commit_batch(
        self,
        sid: str,
        expected_version: int,
        params: Params,
        step: int,
        stats: dict[str, Any],
    ) -> tuple[bool, str | None]:
        """Commit a batch only if no weight change landed meanwhile."""
        with self._lock:
            state = self.read(sid)
            current_version = int(state.get("version", 0))
            if current_version != expected_version:
                message = (
                    "批计算期间当前模型已被单步训练、加载或重置更新"
                    f"（版本 {expected_version} → {current_version}）"
                )
                state["last_batch"] = {**stats, "ok": False, "reason": message}
                self.write(sid, state)
                return False, message
            state_from_params(state, params)
            state["step"] = int(step)
            state["version"] = current_version + 1
            state["last_batch"] = {**stats, "ok": True}
            self.write(sid, state)
            return True, None

    def record_batch_failure(self, sid: str, stats: dict[str, Any], reason: str) -> None:
        with self._lock:
            state = self.read(sid)
            state["last_batch"] = {**stats, "ok": False, "reason": reason}
            self.write(sid, state)

    def record_batch_start(self, sid: str, config: dict[str, Any]) -> None:
        with self._lock:
            state = self.read(sid)
            state["last_batch"] = {
                "ok": None,
                "running": True,
                "started_at": time.time(),
                "started_version": int(state.get("version", 0)),
                **config,
            }
            self.write(sid, state)

    def _fresh(self) -> dict[str, Any]:
        p = initial_params()
        return {
            "version": 0,
            "step": 0,
            "embed": p.embed.tolist(),
            "bias": p.bias.tolist(),
            "exported": {},
            "last_verify": None,
            "last_load": None,
            "last_batch": None,
            "created_at": time.time(),
        }

    def reset(self, sid: str) -> dict[str, Any]:
        with self._lock:
            self._delete_exports(sid)
            old = self.read(sid)
            state = self._fresh()
            state["version"] = int(old.get("version", 0)) + 1
            self.write(sid, state)
            return state

    def _delete_exports(self, sid: str) -> None:
        for stale in self.exports.glob(f"{sid}-*.npz"):
            try:
                stale.unlink()
            except FileNotFoundError:
                pass

    def export_path(self, sid: str, fmt: str) -> Path:
        return self.exports / f"{sid}-{fmt}.npz"


def params_from_state(state: dict[str, Any]) -> Params:
    embed = np.asarray(state["embed"], dtype=np.float64)
    bias = np.asarray(state["bias"], dtype=np.float64)
    if embed.shape != (V, D) or bias.shape != (V, D):
        raise ValueError("会话状态损坏：参数形状不符")
    return Params(embed, embed.T.copy(), bias)


def state_from_params(state: dict[str, Any], params: Params) -> dict[str, Any]:
    state["embed"] = params.embed.tolist()
    state["bias"] = params.bias.tolist()
    return state


def _fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    return f"{n / 1024:.1f} KiB"


def create_app(data_dir: str | None = None, secret_key: str | None = None) -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = (
        secret_key
        or os.environ.get("FLASK_SECRET_KEY")
        or "dev-only-change-me"
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 512 * 1024
    app.jinja_env.filters["bytes_fmt"] = _fmt_bytes

    root = Path(data_dir or os.environ.get("DATA_DIR", "/tmp/shared-weight-demo"))
    store = StateStore(root)
    app.extensions["demo_store"] = store

    def sid() -> str:
        if "sid" not in session:
            session["sid"] = uuid.uuid4().hex
        return session["sid"]

    def get_state() -> dict[str, Any]:
        return store.read(sid())

    def save_state(state: dict[str, Any]) -> None:
        store.write(sid(), state)

    def commit_params(state: dict[str, Any], params: Params, step: int) -> None:
        """Persist weights/steps and bump the version atomically."""
        state_from_params(state, params)
        state["step"] = int(step)
        state["version"] = int(state.get("version", 0)) + 1
        save_state(state)

    def current() -> tuple[dict[str, Any], Params]:
        state = get_state()
        return state, params_from_state(state)

    @app.context_processor
    def inject_helpers() -> dict[str, Any]:
        # Error pages render too, outside a session-bearing request; don't
        # create state for them.
        if not has_request_context() or "sid" not in session:
            return {"fmt_bytes": _fmt_bytes}
        return {
            "fmt_bytes": _fmt_bytes,
            "state": get_state(),
        }

    @app.get("/")
    def index() -> str:
        state = get_state()
        p = params_from_state(state)
        return render_template(
            "index.html",
            params=p,
            step=state["step"],
            info=checkpoint_info(p),
            tied_deviation=float(np.max(np.abs(p.head - p.embed.T))),
            last_verify=state.get("last_verify"),
            last_load=state.get("last_load"),
            last_batch=state.get("last_batch"),
            bag_stats=BAG_STATS,
            default_max_bags=DEFAULT_MAX_BAGS_IN_MEMORY,
            exported=state.get("exported", {}),
        )

    @app.get("/healthz")
    def healthz() -> tuple[str, int]:
        return "ok", 200

    @app.post("/reset")
    def reset() -> Any:
        with store.locked():
            store.reset(sid())
        flash("已恢复到初始参数。", "ok")
        return redirect(url_for("index"))

    @app.post("/train")
    def train() -> Any:
        with store.locked():
            state, p = current()
            p = train_step(p)
            commit_params(state, p, int(state.get("step", 0)) + 1)
        flash(f"已训练 1 步，当前第 {state['step']} 步。", "ok")
        return redirect(url_for("index"))

    def _save_upload(upload: Any, sid_value: str) -> Path:
        """Copy the uploaded CSV to a temporary file in bounded chunks.

        Werkzeug has already parsed the multipart body into a spooled
        temporary file; copying chunk by chunk keeps our own peak memory at
        one chunk regardless of the CSV size.  Only the size cap is enforced
        here; rows are validated by the streaming parser.
        """
        scratch = store.scratch / f"{sid_value}-{uuid.uuid4().hex}.csv"
        size = 0
        with scratch.open("wb") as out:
            while True:
                chunk = upload.stream.read(64 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    break
                out.write(chunk)
        if size > MAX_UPLOAD_BYTES:
            scratch.unlink(missing_ok=True)
            raise BatchError("CSV 超过 2 MiB 上限")
        if size == 0:
            scratch.unlink(missing_ok=True)
            raise BatchError("CSV 为空")
        return scratch

    @app.post("/batch")
    def batch() -> Any:
        upload = request.files.get("csv")
        if not upload or upload.filename == "":
            flash("请选择无表头 CSV 文件。", "err")
            return redirect(url_for("index"))

        raw_limit = request.form.get("max_bags", "")
        try:
            max_bags = int(raw_limit)
        except ValueError:
            flash("内存词袋数上限必须是正整数。", "err")
            return redirect(url_for("index"))
        if max_bags < 1 or max_bags > 10000:
            flash("内存词袋数上限需在 1～10000 之间。", "err")
            return redirect(url_for("index"))

        sid_value = sid()
        scratch: Path | None = None
        started = time.perf_counter()
        config = {
            "max_bags_in_memory": max_bags,
            "filename": Path(upload.filename).name[:120],
        }
        with store.locked():
            # Snapshot weights and version together.  The batch then computes
            # off-lock so single-step training / load / reset stay responsive.
            state, params = current()
            version = int(state.get("version", 0))
            step = int(state.get("step", 0))
            store.record_batch_start(sid_value, config)
        try:
            scratch = _save_upload(upload, sid_value)
        except BatchError as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            reason = f"上传失败：{exc.describe()}；当前权重与步数已保留。"
            store.record_batch_failure(
                sid_value,
                {**config, "ok": False, "elapsed_ms": elapsed_ms},
                reason,
            )
            flash(reason, "err")
            return redirect(url_for("index"))
        try:
            result = run_csv_batch(
                params,
                scratch,
                max_bags_in_memory=max_bags,
                tmp_root=store.scratch,
            )
        except BatchError as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            reason = f"CSV 校验失败：{exc.describe()}；当前权重与步数已保留。"
            store.record_batch_failure(
                sid_value,
                {**config, "ok": False, "elapsed_ms": elapsed_ms},
                reason,
            )
            flash(reason, "err")
            return redirect(url_for("index"))
        except Exception as exc:  # pragma: no cover - defensive path
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            reason = f"批训练失败：{exc}；当前权重与步数已保留。"
            store.record_batch_failure(
                sid_value,
                {**config, "ok": False, "elapsed_ms": elapsed_ms},
                reason,
            )
            flash(reason, "err")
            return redirect(url_for("index"))
        finally:
            if scratch is not None:
                scratch.unlink(missing_ok=True)

        stats = {
            **config,
            "ok": True,
            "sample_count": result.sample_count,
            "bag_count": result.bag_count,
            "forward_count": result.forward_count,
            "peak_bags": result.peak_bags,
            "elapsed_ms": result.elapsed_ms,
            "total_elapsed_ms": (time.perf_counter() - started) * 1000.0,
            "loss": result.loss,
            "chunk_count": result.chunk_count,
            "rows_per_chunk": result.rows_per_chunk,
            "committed_at": time.time(),
        }
        committed, reason = store.try_commit_batch(
            sid_value, version, result.params, step + 1, stats
        )
        if committed:
            flash(
                "批训练已提交：{samples} 行样本、{bags} 个不同词袋，"
                "实际前向 {fwd} 次，内存词袋峰值 {peak}（上限 {cap}），"
                "耗时 {ms:.1f} ms；权重按整批平均梯度更新一次，步数 → {step}。".format(
                    samples=result.sample_count,
                    bags=result.bag_count,
                    fwd=result.forward_count,
                    peak=result.peak_bags,
                    cap=max_bags,
                    ms=stats["total_elapsed_ms"],
                    step=step + 1,
                ),
                "ok",
            )
        else:
            flash(
                f"{reason}；已放弃此次批更新，当前权重与步数（第 {step} 步）已保留。",
                "err",
            )
        return redirect(url_for("index"))

    def _export(fmt: str) -> dict[str, Any]:
        # The caller must hold store.locked(); _verify and /export do.
        state, p = current()
        if fmt == FORMAT_TIED:
            raw = export_tied_npz(p)
        elif fmt == FORMAT_FULL:
            raw = export_full_npz(p)
        else:
            raise ValueError(f"未知导出格式：{fmt}")
        path = store.export_path(sid(), fmt)
        path.write_bytes(raw)
        meta = {
            "format": fmt,
            "bytes": len(raw),
            "arrays": npz_sizes(raw),
            "exported_at": time.time(),
            "step": state["step"],
            "file": path.name,
        }
        state.setdefault("exported", {})[fmt] = meta
        save_state(state)
        return meta

    @app.post("/export")
    def export() -> Any:
        fmt = request.form.get("fmt", FORMAT_FULL)
        if fmt not in (FORMAT_FULL, FORMAT_TIED):
            flash("未知导出格式。", "err")
            return redirect(url_for("index"))
        with store.locked():
            meta = _export(fmt)
        label = "全量 NPZ（旧脚本可逐数组读取）" if fmt == FORMAT_FULL else "共享权重 NPZ（仅一份共享数组 + 绑定关系）"
        flash(f"已导出{label}，{_fmt_bytes(meta['bytes'])}。", "ok")
        return redirect(url_for("index"))

    @app.get("/download")
    def download() -> Any:
        fmt = request.args.get("fmt", FORMAT_FULL)
        state = get_state()
        meta = state.get("exported", {}).get(fmt)
        path = store.export_path(sid(), fmt)
        if not meta or not path.exists():
            flash("请先导出检查点。", "err")
            return redirect(url_for("index"))
        name = (
            "checkpoint-full.npz" if fmt == FORMAT_FULL else "checkpoint-tied.npz"
        )
        return send_file(
            path,
            as_attachment=True,
            download_name=name,
            mimetype="application/octet-stream",
        )

    def _verify(fmt: str) -> dict[str, Any]:
        """Load exported checkpoint, then compare the next two SGD steps.

        Branch A starts from the checkpoint as re-loaded from disk.  Branch B
        (continuous training) starts from the current in-memory model.  Both
        use the same fixed samples and LR.  When the checkpoint was exported
        at the current step (the intended demo flow) the branches start equal
        and should stay bit-identical; if training happened after the export,
        the differences show how far the file has drifted.
        """
        state, current_params = current()
        exported_meta = state.get("exported", {}).get(fmt)
        if not exported_meta:
            # No export yet: take one now so the comparison always has a file.
            exported_meta = _export(fmt)
            state = get_state()
        path = store.export_path(sid(), fmt)
        if not path.exists():
            exported_meta = _export(fmt)
        raw = path.read_bytes()

        loaded, load_report = load_npz(raw, current_params)
        result: dict[str, Any] = {
            "fmt": fmt,
            "created_at": time.time(),
            "checkpoint_bytes": len(raw),
            # Prove the round-trip starts from this exact exported file.
            "checkpoint_step": exported_meta["step"],
            "arrays": npz_sizes(raw),
            "load_report": load_report,
            "steps": STEPS,
        }
        if loaded is None:
            result["ok"] = False
            result["reason"] = load_report.get("reason") or "加载失败"
            result["current_kept"] = True
            state["last_verify"] = _jsonable(result)
            save_state(state)
            return _jsonable(result)

        # The loaded model must equal the checkpointed model before training.
        initial_diff = max_abs_diff(loaded, current_params)
        loaded_after = train_steps(loaded, STEPS)
        continuous_after = train_steps(current_params, STEPS)

        diff = max_abs_diff(loaded_after, continuous_after)
        tie_dev_loaded = float(np.max(np.abs(loaded_after.head - loaded_after.embed.T)))
        tie_dev_cont = float(
            np.max(np.abs(continuous_after.head - continuous_after.embed.T))
        )
        independent_delta = float(
            np.max(np.abs(loaded_after.bias - loaded_after.embed))
        )
        movement = max_abs_diff(current_params, continuous_after)
        grads, grad_stats = batch_gradient_stats(current_params)
        merged = merged_embed_gradient(grads)

        result.update(
            {
                "ok": True,
                "loaded": load_report,
                "max_roundtrip_diff": max_diff_value(initial_diff),
                "initial_roundtrip_diff": initial_diff,
                "after_two_steps_diff": diff,
                "max_after_two_steps_diff": max_diff_value(diff),
                "exact_match_after_two_steps": max_diff_value(diff) == 0.0,
                "tied_recheck": {
                    "loaded_max_deviation": tie_dev_loaded,
                    "continuous_max_deviation": tie_dev_cont,
                },
                "independent_divergence_after_two_steps": independent_delta,
                "training_movement": movement,
                "bag_stats": grad_stats,
                "gradient_summary": {
                    "embed_norm": float(np.linalg.norm(grads["embed"])),
                    "head_norm": float(np.linalg.norm(grads["head"])),
                    "merged_norm": float(np.linalg.norm(merged)),
                },
            }
        )
        state["last_verify"] = _jsonable(result)
        save_state(state)
        return _jsonable(result)

    @app.post("/verify")
    def verify() -> Any:
        fmt = request.form.get("fmt", FORMAT_FULL)
        if fmt not in (FORMAT_FULL, FORMAT_TIED):
            flash("未知格式。", "err")
            return redirect(url_for("index"))
        with store.locked():
            result = _verify(fmt)
            # _verify may itself have written the export metadata through
            # _export(); flash after the lock is released.
        if result.get("ok") and result.get("exact_match_after_two_steps"):
            flash(
                "加载后续训 2 步与连续训练 2 步权重完全一致（差异 0）；"
                "内置样例每个不同词袋也只前向一次。",
                "ok",
            )
        elif result.get("ok"):
            flash(
                "加载成功，但检查点与当前模型不同步：两步后最大差异 "
                f"{result['max_after_two_steps_diff']:.3g}（导出时在第 "
                f"{result['checkpoint_step']} 步）。",
                "err",
            )
        else:
            flash(f"检查点被拒绝：{result.get('reason')}", "err")
        return redirect(url_for("index"))

    @app.post("/load")
    def load_upload() -> Any:
        upload = request.files.get("checkpoint")
        if not upload or upload.filename == "":
            flash("请选择要加载的 NPZ 文件。", "err")
            return redirect(url_for("index"))
        raw = upload.read()
        with store.locked():
            state, current_params = current()
            result: dict[str, Any] = {"created_at": time.time()}
            # Only the size and the original name are surfaced; the filename is
            # never used to build a path on disk.
            result["filename"] = Path(upload.filename).name[:120]
            result["bytes"] = len(raw)
            if len(raw) > MAX_UPLOAD_BYTES:
                result.update({"loaded": False, "reason": "文件超过 2 MiB 上限"})
                state["last_load"] = result
                save_state(state)
                flash(result["reason"], "err")
                return redirect(url_for("index"))

            loaded, report = load_npz(raw, current_params)
            result["report"] = report
            if loaded is None:
                result["loaded"] = False
                result["reason"] = report.get("reason") or "加载失败"
                result["current_kept"] = True
                state["last_load"] = _jsonable(result)
                save_state(state)
                flash(
                    "加载被拒绝，已保留当前模型。" + (report.get("reason") or ""),
                    "err",
                )
                return redirect(url_for("index"))

            changed = max_abs_diff(current_params, loaded)
            state_from_params(state, loaded)
            state["version"] = int(state.get("version", 0)) + 1
            result.update({"loaded": True, "changed": changed})
            state["last_load"] = _jsonable(result)
            save_state(state)
        if report.get("format") == FORMAT_TIED:
            flash(
                "已加载共享权重检查点：embed 与 head 由同一数组派生的绑定关系恢复。",
                "ok",
            )
        else:
            flash("已加载全量检查点：embed/head 转置关系已验证一致。", "ok")
        return redirect(url_for("index"))

    @app.errorhandler(413)
    def too_large(_err: Any) -> Any:
        flash("上传文件过大（上限 2 MiB）。", "err")
        return redirect(url_for("index"))

    return app


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
