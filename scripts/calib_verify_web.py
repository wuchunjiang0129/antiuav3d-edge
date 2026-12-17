"""Local PC live preview + one-click capture & calibrated MonoUAV3D 3D verification web UI.

Runs on Windows PC (default http://127.0.0.1:8767). Pulls live clean 1280x720 frames from
RK3588 cam_stream (http://192.168.1.131:8768) and runs verify_monouav3d_frame() locally.
"""
import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

import cv2
import numpy as np

from calib_3d_verify import (
    DEFAULT_CALIB,
    DEFAULT_OUT,
    capture_rk3588_snapshot,
    load_camera_calib,
    load_monouav3d_bundle,
    verify_monouav3d_frame,
)

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Step 1 · 真实内参 3D 测距实时拍照验证台</title>
<style>
  :root { --bg:#0b1120; --panel:#111827; --panel2:#1e293b; --border:#273549; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --good:#22c55e; --warn:#f59e0b; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); }
  header { padding:14px 22px; background:var(--panel); border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
  header h1 { font-size:17px; }
  .badge { font-size:12px; padding:3px 10px; border-radius:999px; background:rgba(56,189,248,0.16); color:var(--accent); border:1px solid rgba(56,189,248,0.35); }
  main { padding:18px 22px; max-width:1580px; margin:0 auto; display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  @media (max-width:1100px) { main { grid-template-columns:1fr; } }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .panel h2 { font-size:15px; margin-bottom:12px; display:flex; justify-content:space-between; align-items:center; }
  .stage { background:#020617; border:1px solid var(--border); border-radius:10px; min-height:340px; display:flex; align-items:center; justify-content:center; overflow:hidden; }
  .stage img { max-width:100%; max-height:520px; display:block; }
  .controls { display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin-top:12px; }
  input, select { background:var(--panel2); color:var(--text); border:1px solid var(--border); border-radius:7px; padding:7px 10px; font-size:13px; }
  .btn { background:var(--panel2); color:var(--text); border:1px solid var(--border); padding:8px 16px; border-radius:8px; cursor:pointer; font-size:13px; font-weight:700; }
  .btn.primary { background:#0284c7; border-color:#38bdf8; color:#fff; }
  .btn.primary:hover { background:#0369a1; }
  .btn:disabled { opacity:0.5; cursor:wait; }
  table { width:100%; border-collapse:collapse; font-size:13px; margin-top:10px; }
  th, td { padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; }
  th { color:var(--muted); font-size:12px; }
  .mono { font-family:ui-monospace,Consolas,monospace; font-size:12px; }
  .history { display:flex; gap:8px; flex-wrap:wrap; margin-top:12px; }
  .chip { padding:5px 10px; border-radius:7px; background:var(--panel2); border:1px solid var(--border); cursor:pointer; font-size:12px; }
  .chip:hover { border-color:var(--accent); }
  .note { font-size:12px; color:var(--muted); margin-top:8px; }
</style>
</head>
<body>
<header>
  <h1>Step 1 · 真实内参 MonoUAV3D 实时拍照测距验证台</h1>
  <span class="badge" id="calibInfo">加载内参中...</span>
</header>
<main>
  <section class="panel">
    <h2>
      <span>📷 RK3588 实时画面（1280×720 无网格）</span>
      <button class="btn" id="reloadStreamBtn">重连画面</button>
    </h2>
    <div class="stage">
      <img id="liveStream" src="/proxy_stream.mjpg" alt="等待 RK3588 相机流...">
    </div>
    <div class="controls">
      <label class="mono">卷尺真实距离(m,可选):
        <input type="number" id="trueDist" step="0.1" min="0" placeholder="例如 5.0" style="width:110px;">
      </label>
      <label class="mono">分类阈值:
        <input type="number" id="thrInput" step="0.05" min="0.05" max="0.95" value="0.20" style="width:76px;">
      </label>
      <label class="mono"><input type="checkbox" id="undistCheck" checked> 启用去畸变</label>
      <button class="btn primary" id="captureBtn">📸 拍照并 3D 测距</button>
    </div>
    <div class="note">提示：摆好目标无人机后点「拍照并 3D 测距」，约 1 秒出 2D 橙框 + 3D 青蓝立体框（金色面为车头/机头方向），原图与结果自动存入 D:\RflyDet\antiuav3d\outputs\calib_verify\</div>
  </section>

  <section class="panel">
    <h2>
      <span>🎯 拍照检测与 3D 测距结果</span>
      <span class="mono" id="shotStatus" style="color:var(--muted);">尚未拍照</span>
    </h2>
    <div class="stage">
      <img id="resultImg" style="display:none;" alt="3D overlay result">
      <span id="resultEmpty" style="color:var(--muted);font-size:13px;">点击左侧「拍照并 3D 测距」查看结果</span>
    </div>
    <table id="detTable">
      <thead>
        <tr><th>2D 分类分</th><th>预测距离 Z</th><th>与真值误差</th><th>尺寸 L×W×H (m)</th><th>姿态 R/P/Y (°)</th><th>框高(px)</th></tr>
      </thead>
      <tbody></tbody>
    </table>
    <div class="note mono" id="savePathNote"></div>
    <div class="history" id="historyList"></div>
  </section>
</main>
<script>
async function loadInfo() {
  const r = await fetch("/api/info");
  const d = await r.json();
  document.getElementById("calibInfo").textContent =
    `fx=${d.fx.toFixed(1)} fy=${d.fy.toFixed(1)} (${d.image_size[0]}×${d.image_size[1]}, RMS=${d.rms_px}px)`;
  renderHistory(d.history || []);
}

function renderResult(data, shotId) {
  document.getElementById("resultEmpty").style.display = "none";
  const img = document.getElementById("resultImg");
  img.style.display = "block";
  img.src = `/api/shot_image?id=${encodeURIComponent(shotId)}&t=${Date.now()}`;
  document.getElementById("shotStatus").textContent =
    `耗时 ${data.forward_ms} ms · 检出 ${data.detections.length} 个 (最高分 ${data.max_cls_score})`;
  document.getElementById("savePathNote").textContent = data.saved_files?.overlay ? `已保存: ${data.saved_files.overlay}` : "";
  const tbody = document.querySelector("#detTable tbody");
  if (!data.detections.length) {
    tbody.innerHTML = `<tr><td colspan="6" style="color:var(--warn);">当前阈值 ${data.threshold_used} 未检出目标（画面最高分 ${data.max_cls_score}，可调低阈值再试）</td></tr>`;
    return;
  }
  tbody.innerHTML = data.detections.map(det => `
    <tr>
      <td class="mono"><strong>${det.cls_score.toFixed(3)}</strong></td>
      <td class="mono" style="color:var(--accent);"><strong>${det.z_m.toFixed(2)} m</strong></td>
      <td class="mono">${det.error_m !== null ? `${det.error_m >= 0 ? "+" : ""}${det.error_m.toFixed(2)} m (${det.error_pct}%)` : "-"}</td>
      <td class="mono">${det.lwh_m.join(" × ")}</td>
      <td class="mono">${det.rpy_deg.join(" / ")}</td>
      <td class="mono">${det.box_h_px}</td>
    </tr>
  `).join("");
}

function renderHistory(ids) {
  const el = document.getElementById("historyList");
  el.innerHTML = ids.map(id => `<span class="chip mono" onclick="openShot('${id}')">📁 ${id}</span>`).join("");
}

async function openShot(id) {
  const r = await fetch(`/api/shot_json?id=${encodeURIComponent(id)}`);
  const data = await r.json();
  renderResult(data, id);
}

document.getElementById("reloadStreamBtn").addEventListener("click", () => {
  document.getElementById("liveStream").src = `/proxy_stream.mjpg?t=${Date.now()}`;
});

document.getElementById("captureBtn").addEventListener("click", async () => {
  const btn = document.getElementById("captureBtn");
  btn.disabled = true;
  btn.textContent = "⏳ 拍照推理中...";
  try {
    const td = document.getElementById("trueDist").value;
    const thr = parseFloat(document.getElementById("thrInput").value) || 0.20;
    const undist = document.getElementById("undistCheck").checked;
    const resp = await fetch("/api/capture_verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        true_distance_m: td ? parseFloat(td) : null,
        cls_threshold: thr,
        undistort: undist,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Capture failed");
    renderResult(data, data.shot_id);
    loadInfo();
  } catch (e) {
    alert("拍照验证失败: " + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "📸 拍照并 3D 测距";
  }
});

loadInfo();
</script>
</body>
</html>
"""


def make_handler(rk_base_url: str, calib_path: Path, model_bundle: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, body: bytes, ctype: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj, status: int = 200):
            self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

        def do_GET(self):
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            try:
                if parsed.path in ("/", "/index.html"):
                    self._send(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                elif parsed.path == "/api/info":
                    cal = load_camera_calib(calib_path)
                    hist = []
                    if DEFAULT_OUT.exists():
                        hist = sorted([p.name for p in DEFAULT_OUT.iterdir() if p.is_dir() and (p / "result.json").exists()], reverse=True)[:12]
                    self._send_json({
                        "fx": float(cal["K"][0, 0]),
                        "fy": float(cal["K"][1, 1]),
                        "cx": float(cal["K"][0, 2]),
                        "cy": float(cal["K"][1, 2]),
                        "image_size": list(cal["calib_size"]),
                        "rms_px": cal["meta"].get("rms_px"),
                        "history": hist,
                    })
                elif parsed.path == "/api/shot_image":
                    sid = qs.get("id", [""])[0]
                    p = DEFAULT_OUT / Path(sid).name / "overlay.png"
                    if not p.exists():
                        self._send_json({"error": "not found"}, 404)
                        return
                    self._send(p.read_bytes(), "image/png")
                elif parsed.path == "/api/shot_json":
                    sid = qs.get("id", [""])[0]
                    p = DEFAULT_OUT / Path(sid).name / "result.json"
                    if not p.exists():
                        self._send_json({"error": "not found"}, 404)
                        return
                    self._send(p.read_bytes(), "application/json; charset=utf-8")
                elif parsed.path == "/proxy_stream.mjpg":
                    with urlopen(f"{rk_base_url}/stream.mjpg", timeout=5.0) as upstream:
                        self.send_response(200)
                        self.send_header("Content-Type", upstream.headers.get("Content-Type", "multipart/x-mixed-replace; boundary=frame"))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        while True:
                            chunk = upstream.read(16384)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                else:
                    self._send_json({"error": "not found"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)

        def do_POST(self):
            try:
                if self.path == "/api/capture_verify":
                    length = int(self.headers.get("Content-Length", "0"))
                    payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                    img = capture_rk3588_snapshot(f"{rk_base_url}/snapshot.jpg")
                    shot_id = datetime.now().strftime("%Y%m%d_%H%M%S")
                    res = verify_monouav3d_frame(
                        img,
                        calib_path=calib_path,
                        cls_threshold=float(payload.get("cls_threshold", 0.20)),
                        true_distance_m=payload.get("true_distance_m"),
                        undistort=bool(payload.get("undistort", True)),
                        save_dir=DEFAULT_OUT / shot_id,
                        model_bundle=model_bundle,
                    )
                    res.pop("overlay_bgr", None)
                    res["shot_id"] = shot_id
                    self._send_json(res)
                else:
                    self._send_json({"error": "not found"}, 404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--rk-url", default="http://192.168.1.131:8768")
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    args = parser.parse_args()

    print("Loading official MonoUAV3D checkpoint into memory...", flush=True)
    bundle = load_monouav3d_bundle()
    print(f"Ready! Open http://{args.host}:{args.port} in your browser.", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.rk_url, args.calib, bundle))
    server.serve_forever()


if __name__ == "__main__":
    main()
