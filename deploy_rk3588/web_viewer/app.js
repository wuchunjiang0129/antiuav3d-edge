(() => {
  "use strict";

  // ==================== Configuration & Constants ====================
  const COLORS = {
    bgCanvas: "#070d18",
    grid: "rgba(100, 148, 212, 0.14)",
    gridStrong: "rgba(100, 148, 212, 0.28)",
    textPrimary: "#e6eefb",
    textSecondary: "#98abc7",
    textMuted: "#647896",
    cyan: "#22d3ee",
    emerald: "#22e58a",
    amber: "#f59e0b",
    coral: "#ff4d6d",
    violet: "#a78bfa",
    sky: "#38bdf8",
    yellow: "#facc15",
    rawDashed: "rgba(148, 163, 184, 0.72)",
    cursorRed: "#ff3b5c",
  };

  const STAGE_DEFS = [
    { key: "lightfc", metaKey: "lightfc_ms", label: "LightFC", color: COLORS.emerald },
    { key: "roi_prep", metaKey: "roi_prep_ms", label: "ROI Prep", color: COLORS.cyan },
    { key: "pose", metaKey: "pose_npu_ms", label: "C_v2.rknn", color: COLORS.violet },
    { key: "eskf", metaKey: "eskf_ms", label: "ESKF", color: COLORS.sky },
    { key: "yolo", metaKey: "yolo_ms", label: "YOLO", color: COLORS.amber },
  ];

  // ==================== Global State ====================
  const state = {
    viewMode: "replay", // "replay" | "live"
    trace: null,
    beforeAfter: null,
    frames: [],
    meta: null,
    currentIdx: 0,
    playing: false,
    speed: 1.0,
    loop: true,
    rafId: null,
    lastTickTs: 0,
    accumMs: 0,

    // Cached replay snapshot so switching Live -> Replay restores seamlessly
    replayCache: {
      loaded: false,
      trace: null,
      meta: null,
      frames: [],
      currentIdx: 0,
    },

    // Live camera polling state (non-overlapping async loop)
    liveSessionId: 0,
    liveTimerId: null,
    liveLastSeq: null,
    liveImg: null,
    liveFrameTimestamps: [],
    liveResetMsgTimer: null,

    // Image cache: imagePath -> { img, loaded, error }
    imageCache: new Map(),
    lastLoadedImg: null,

    // Overlay toggles
    overlays: {
      bbox: true,
      bearing: true,
      axes: true,
      hud: true,
    },

    // Interactive 3D orbit view for Panel A (radians)
    orbit: {
      yaw: -0.62,
      pitch: 0.36,
      dragging: false,
      lastX: 0,
      lastY: 0,
    },

    // Chart scrubbing state
    chartMeta: {
      depth: { padL: 48, padR: 16 },
      rpy: { padL: 48, padR: 16 },
    },
  };

  // ==================== DOM Helpers ====================
  const $ = (id) => document.getElementById(id);

  const dom = {
    statusDot: $("statusDot"),
    btnModeReplay: $("btnModeReplay"),
    btnModeLive: $("btnModeLive"),
    liveControls: $("liveControls"),
    liveStatusPill: $("liveStatusPill"),
    livePillText: $("livePillText"),
    btnLiveReset: $("btnLiveReset"),
    metaSource: $("metaSource"),
    metaBackend: $("metaBackend"),
    metaFrames: $("metaFrames"),
    btnReload: $("btnReload"),

    kpiTrackFps: $("kpiTrackFps"),
    kpiEffFps: $("kpiEffFps"),
    kpiRoiP50: $("kpiRoiP50"),
    kpiPoseP50: $("kpiPoseP50"),
    kpiEskfP50: $("kpiEskfP50"),
    kpiSpeedupCard: $("kpiSpeedupCard"),
    kpiSpeedupBadge: $("kpiSpeedupBadge"),

    beforeAfterBanner: $("beforeAfterBanner"),
    baBeforeLabel: $("baBeforeLabel"),
    baBeforeMetrics: $("baBeforeMetrics"),
    baAfterLabel: $("baAfterLabel"),
    baAfterMetrics: $("baAfterMetrics"),
    baRoiSpeedup: $("baRoiSpeedup"),
    baFpsSpeedup: $("baFpsSpeedup"),
    baTotalDelta: $("baTotalDelta"),

    modeBadge: $("modeBadge"),
    frameCounter: $("frameCounter"),
    chkBbox: $("chkBbox"),
    chkBearing: $("chkBearing"),
    chkAxes: $("chkAxes"),
    chkHud: $("chkHud"),

    videoStage: $("videoStage"),
    videoCanvas: $("videoCanvas"),
    stageOverlay: $("stageOverlay"),
    loadingSpinner: $("loadingSpinner"),
    stageMsgTitle: $("stageMsgTitle"),
    stageMsgDetail: $("stageMsgDetail"),

    btnFirst: $("btnFirst"),
    btnPrev: $("btnPrev"),
    btnPlay: $("btnPlay"),
    playIcon: $("playIcon"),
    playText: $("playText"),
    btnNext: $("btnNext"),
    btnLast: $("btnLast"),
    chkLoop: $("chkLoop"),
    frameSlider: $("frameSlider"),
    scrubberTicksCanvas: $("scrubberTicksCanvas"),
    scrubberTime: $("scrubberTime"),
    transportBar: $("transportBar"),
    liveFooterBar: $("liveFooterBar"),
    liveFooterPill: $("liveFooterPill"),
    liveSeqStat: $("liveSeqStat"),
    liveUiHzStat: $("liveUiHzStat"),
    liveHistStat: $("liveHistStat"),
    liveResetMsg: $("liveResetMsg"),
    btnLiveResetFooter: $("btnLiveResetFooter"),

    sphereBox: $("sphereBox"),
    sphereCanvas: $("sphereCanvas"),
    btnResetView: $("btnResetView"),

    latencyBox: $("latencyBox"),
    latencyCanvas: $("latencyCanvas"),
    latencyBudgetBadge: $("latencyBudgetBadge"),

    flagInit: $("flagInit"),
    flagCoast: $("flagCoast"),
    valPx: $("valPx"),
    valPy: $("valPy"),
    valPz: $("valPz"),
    valBx: $("valBx"),
    valBy: $("valBy"),
    valBz: $("valBz"),
    valBNorm: $("valBNorm"),
    valRawZ: $("valRawZ"),
    valFiltZ: $("valFiltZ"),
    valDeltaZ: $("valDeltaZ"),
    valFiltR: $("valFiltR"),
    valFiltP: $("valFiltP"),
    valFiltY: $("valFiltY"),
    valRawR: $("valRawR"),
    valRawP: $("valRawP"),
    valRawY: $("valRawY"),
    valVx: $("valVx"),
    valVy: $("valVy"),
    valVz: $("valVz"),
    valWx: $("valWx"),
    valWy: $("valWy"),
    valWz: $("valWz"),

    depthChartBox: $("depthChartBox"),
    depthChartCanvas: $("depthChartCanvas"),
    depthChartReadout: $("depthChartReadout"),

    rpyChartBox: $("rpyChartBox"),
    rpyChartCanvas: $("rpyChartCanvas"),
    rpyChartReadout: $("rpyChartReadout"),
  };

  // ==================== Utility Functions ====================
  function isFiniteNum(v) {
    return typeof v === "number" && Number.isFinite(v);
  }

  function fmt(v, digits = 2, fallback = "--") {
    return isFiniteNum(v) ? v.toFixed(digits) : fallback;
  }

  function fmtSigned(v, digits = 2, fallback = "--") {
    if (!isFiniteNum(v)) return fallback;
    const s = v.toFixed(digits);
    return v >= 0 ? `+${s}` : s;
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function isYoloFrame(frame) {
    if (!frame) return false;
    const m = String(frame.mode || "").toUpperCase();
    return m.includes("YOLO") || (frame.ms && isFiniteNum(frame.ms.yolo) && frame.ms.yolo > 0);
  }

  function isSearchFrame(frame) {
    if (!frame) return false;
    return String(frame.mode || "").toUpperCase() === "SEARCH";
  }

  function isCoastFrame(frame) {
    if (!frame) return false;
    return Boolean(frame.coasting) || String(frame.mode || "").toUpperCase().includes("COAST");
  }

  function setupCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(1, Math.round(rect.width));
    const cssH = Math.max(1, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: cssW, h: cssH };
  }

  function drawArrow2D(ctx, x1, y1, x2, y2, color, lineWidth = 2, headLen = 9) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy);
    if (len < 1.5) return;
    const ang = Math.atan2(dy, dx);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.lineCap = "round";

    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    const hl = Math.min(headLen, len * 0.45);
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - hl * Math.cos(ang - Math.PI / 6.5), y2 - hl * Math.sin(ang - Math.PI / 6.5));
    ctx.lineTo(x2 - hl * Math.cos(ang + Math.PI / 6.5), y2 - hl * Math.sin(ang + Math.PI / 6.5));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  function resolveImageUrl(imageField) {
    if (!imageField) return null;
    if (imageField.startsWith("http://") || imageField.startsWith("https://") || imageField.startsWith("/")) {
      return imageField;
    }
    return "/" + imageField.replace(/^\.?\//, "");
  }

  // ==================== Data Loading ====================
  function showStageMessage(title, detail, isError = false) {
    dom.stageOverlay.classList.remove("hidden");
    dom.loadingSpinner.style.display = isError ? "none" : "block";
    dom.stageMsgTitle.textContent = title;
    dom.stageMsgDetail.textContent = detail;
    dom.statusDot.classList.remove("online", "error", "live");
    if (isError) dom.statusDot.classList.add("error");
  }

  function hideStageMessage() {
    dom.stageOverlay.classList.add("hidden");
    dom.statusDot.classList.remove("error", "online", "live");
    dom.statusDot.classList.add(state.viewMode === "live" ? "live" : "online");
  }

  async function loadAllData() {
    stopPlayback();
    showStageMessage("正在加载 RK3588 遥测数据…", "GET /viewer_trace.json & /before_after.json", false);

    try {
      const bust = `?_t=${Date.now()}`;
      const [traceRes, baRes] = await Promise.all([
        fetch(`/viewer_trace.json${bust}`, { cache: "no-store" }),
        fetch(`/before_after.json${bust}`, { cache: "no-store" }).catch(() => null),
      ]);

      if (!traceRes.ok) {
        let extra = `HTTP ${traceRes.status}`;
        try {
          const errJson = await traceRes.json();
          if (errJson && errJson.expected_path) {
            extra = `未找到数据文件: ${errJson.expected_path}`;
          }
        } catch (_) {}
        showStageMessage(
          "等待 RK3588 实测轨迹数据 (viewer_trace.json)",
          `${extra} — 请先运行端侧采集脚本生成 viewer_trace.json 与 frames/*.jpg，然后点击「刷新数据」。`,
          true
        );
        return;
      }

      const traceData = await traceRes.json();
      let baData = null;
      if (baRes && baRes.ok) {
        try {
          const parsed = await baRes.json();
          if (parsed && parsed.before && parsed.after) {
            baData = parsed;
          }
        } catch (_) {}
      }

      if (!traceData || !Array.isArray(traceData.frames) || traceData.frames.length === 0) {
        showStageMessage(
          "viewer_trace.json 中无有效帧数据",
          "frames 数组为空，请检查导出数据完整性。",
          true
        );
        return;
      }

      state.trace = traceData;
      state.meta = traceData.meta || {};
      state.frames = traceData.frames;
      state.beforeAfter = baData;
      state.currentIdx = 0;
      state.imageCache.clear();
      state.lastLoadedImg = null;
      state.replayCache = {
        loaded: true,
        trace: traceData,
        meta: state.meta,
        frames: state.frames,
        currentIdx: 0,
      };

      if (state.viewMode !== "replay") {
        return;
      }

      dom.frameSlider.min = "0";
      dom.frameSlider.max = String(Math.max(0, state.frames.length - 1));
      dom.frameSlider.value = "0";

      populateMetaAndKpis();
      populateBeforeAfterBanner();
      populateLatencyMeta();
      hideStageMessage();

      preloadAround(0);
      backgroundPrefetchFrames();
      renderAll();
    } catch (err) {
      if (state.viewMode !== "replay") return;
      showStageMessage(
        "无法连接到本地遥测服务",
        String(err && err.message ? err.message : err),
        true
      );
    }
  }

  // ==================== RK3588 Live Camera Mode ====================
  function setLivePillState(connected, text) {
    dom.liveStatusPill.classList.toggle("connecting", !connected);
    dom.liveFooterPill.classList.toggle("connecting", !connected);
    dom.livePillText.textContent = text || (connected ? "● LIVE" : "● 连接中");
    if (state.viewMode === "live") {
      dom.statusDot.classList.remove("online", "error", "live");
      if (connected) dom.statusDot.classList.add("live");
    }
  }

  function loadLiveImage(url, timeoutMs = 2500) {
    return new Promise((resolve) => {
      const img = new Image();
      let settled = false;
      const done = (ok) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolve({ ok, img: ok ? img : null });
      };
      const timer = setTimeout(() => done(false), timeoutMs);
      img.onload = () => done(true);
      img.onerror = () => done(false);
      img.src = url;
    });
  }

  function cancelLiveLoop() {
    state.liveSessionId += 1;
    if (state.liveTimerId !== null) {
      clearTimeout(state.liveTimerId);
      state.liveTimerId = null;
    }
  }

  async function livePollStep(sessionId) {
    if (sessionId !== state.liveSessionId || state.viewMode !== "live") return;

    try {
      const res = await fetch(`/api/live/state?_t=${Date.now()}`, { cache: "no-store" });
      if (sessionId !== state.liveSessionId || state.viewMode !== "live") return;

      let payload = null;
      try {
        payload = await res.json();
      } catch (_) {}

      if (!res.ok || !payload || !payload.ok) {
        const detail =
          (payload && (payload.error || payload.detail)) ||
          `HTTP ${res.status} — 请确认 RK3588 实时相机服务已启动`;
        setLivePillState(false, "● 重连中");
        if (!state.liveImg) {
          showStageMessage("等待 RK3588 实时相机流 (/api/live/state)…", detail, false);
        }
        state.liveTimerId = setTimeout(() => livePollStep(sessionId), 600);
        return;
      }

      // Build rolling window frames array with latest guaranteed at the tail
      const hist = Array.isArray(payload.history) ? payload.history.slice() : [];
      const latest = payload.latest || null;
      if (latest) {
        if (hist.length === 0) {
          hist.push(latest);
        } else {
          const tail = hist[hist.length - 1];
          if (tail && tail.idx === latest.idx && tail.source_index === latest.source_index) {
            hist[hist.length - 1] = latest;
          } else {
            hist.push(latest);
          }
        }
      }

      if (payload.meta) {
        state.meta = payload.meta;
      }
      state.frames = hist;
      state.currentIdx = Math.max(0, hist.length - 1);

      const seq = payload.seq;
      const isNewSeq = seq !== undefined && seq !== null && seq !== state.liveLastSeq;

      // Load fresh JPEG when seq advances (non-overlapping with next poll)
      if (isNewSeq) {
        let frameUrl = `/api/live/frame.jpg?seq=${encodeURIComponent(seq)}`;
        if (latest && typeof latest.image === "string" && latest.image.startsWith("/api/live/frame.jpg")) {
          frameUrl = latest.image.includes("seq=")
            ? latest.image
            : `${latest.image}${latest.image.includes("?") ? "&" : "?"}seq=${encodeURIComponent(seq)}`;
        }
        const imgRes = await loadLiveImage(frameUrl, 2500);
        if (sessionId !== state.liveSessionId || state.viewMode !== "live") return;

        if (imgRes.ok && imgRes.img) {
          state.liveImg = imgRes.img;
          const now = performance.now();
          state.liveFrameTimestamps.push(now);
          while (state.liveFrameTimestamps.length > 0 && now - state.liveFrameTimestamps[0] > 2000) {
            state.liveFrameTimestamps.shift();
          }
        }
        state.liveLastSeq = seq;
      }

      // Compute measured UI stream Hz over 2s window
      const tsArr = state.liveFrameTimestamps;
      let uiHz = null;
      if (tsArr.length >= 2) {
        const spanSec = (tsArr[tsArr.length - 1] - tsArr[0]) / 1000;
        if (spanSec > 0.05) uiHz = (tsArr.length - 1) / spanSec;
      }

      setLivePillState(true, `● LIVE #${seq != null ? seq : "--"}`);
      dom.liveSeqStat.textContent = `SEQ #${seq != null ? seq : "--"}`;
      dom.liveUiHzStat.textContent = `UI ${isFiniteNum(uiHz) ? uiHz.toFixed(1) : "--"} Hz`;
      dom.liveHistStat.textContent = `滚动窗口 ${state.frames.length} / 150`;

      populateMetaAndKpis();
      populateLatencyMeta();
      hideStageMessage();

      if (state.frames.length > 0) {
        renderAll();
      } else {
        renderVideoCanvas();
      }

      state.liveTimerId = setTimeout(() => livePollStep(sessionId), 40);
    } catch (err) {
      if (sessionId !== state.liveSessionId || state.viewMode !== "live") return;
      setLivePillState(false, "● 断开");
      if (!state.liveImg) {
        showStageMessage(
          "等待 RK3588 实时相机流 (/api/live/state)…",
          String(err && err.message ? err.message : err),
          false
        );
      }
      state.liveTimerId = setTimeout(() => livePollStep(sessionId), 650);
    }
  }

  async function triggerLiveReset() {
    if (state.viewMode !== "live") return;
    const btns = [dom.btnLiveReset, dom.btnLiveResetFooter];
    btns.forEach((b) => {
      if (b) b.disabled = true;
    });
    if (state.liveResetMsgTimer) {
      clearTimeout(state.liveResetMsgTimer);
      state.liveResetMsgTimer = null;
    }
    dom.liveResetMsg.classList.remove("err");
    dom.liveResetMsg.textContent = "正在触发重锁定…";

    try {
      const res = await fetch("/api/live/reset", { method: "POST", cache: "no-store" });
      let data = null;
      try {
        data = await res.json();
      } catch (_) {}
      if (!res.ok || (data && data.ok === false)) {
        const msg = (data && data.error) || `HTTP ${res.status}`;
        dom.liveResetMsg.classList.add("err");
        dom.liveResetMsg.textContent = `重锁定失败: ${msg}`;
      } else {
        dom.liveResetMsg.classList.remove("err");
        dom.liveResetMsg.textContent = "✓ 已触发 YOLO 重检测 & ESKF 重置";
      }
    } catch (err) {
      dom.liveResetMsg.classList.add("err");
      dom.liveResetMsg.textContent = `请求异常: ${err && err.message ? err.message : err}`;
    } finally {
      btns.forEach((b) => {
        if (b) b.disabled = false;
      });
      state.liveResetMsgTimer = setTimeout(() => {
        dom.liveResetMsg.textContent = "";
      }, 3200);
    }
  }

  function switchMode(targetMode) {
    if (targetMode !== "replay" && targetMode !== "live") return;
    if (targetMode === state.viewMode) return;

    if (targetMode === "live") {
      stopPlayback();
      // Snapshot replay state
      if (state.frames.length > 0 && state.trace) {
        state.replayCache = {
          loaded: true,
          trace: state.trace,
          meta: state.meta,
          frames: state.frames,
          currentIdx: state.currentIdx,
        };
      }

      state.viewMode = "live";
      cancelLiveLoop();
      state.liveLastSeq = null;
      state.liveImg = null;
      state.liveFrameTimestamps = [];
      state.frames = [];
      state.currentIdx = 0;

      // Update UI chrome
      dom.btnModeReplay.classList.remove("active");
      dom.btnModeReplay.setAttribute("aria-selected", "false");
      dom.btnModeLive.classList.add("active", "live-tab");
      dom.btnModeLive.setAttribute("aria-selected", "true");

      dom.liveControls.classList.remove("hidden");
      dom.btnReload.classList.add("hidden");
      dom.beforeAfterBanner.classList.add("hidden");
      dom.kpiSpeedupCard.classList.add("hidden");
      dom.transportBar.classList.add("hidden");
      dom.liveFooterBar.classList.remove("hidden");
      dom.depthChartBox.classList.add("live-locked");
      dom.rpyChartBox.classList.add("live-locked");
      dom.liveResetMsg.textContent = "";

      setLivePillState(false, "● 连接中");
      showStageMessage("正在连接 RK3588 实时相机流…", "GET /api/live/state & /api/live/frame.jpg", false);

      const sid = state.liveSessionId;
      livePollStep(sid);
    } else {
      cancelLiveLoop();
      state.viewMode = "replay";
      state.liveImg = null;
      state.liveLastSeq = null;

      // Update UI chrome
      dom.btnModeLive.classList.remove("active", "live-tab");
      dom.btnModeLive.setAttribute("aria-selected", "false");
      dom.btnModeReplay.classList.add("active");
      dom.btnModeReplay.setAttribute("aria-selected", "true");

      dom.liveControls.classList.add("hidden");
      dom.btnReload.classList.remove("hidden");
      dom.transportBar.classList.remove("hidden");
      dom.liveFooterBar.classList.add("hidden");
      dom.depthChartBox.classList.remove("live-locked");
      dom.rpyChartBox.classList.remove("live-locked");

      if (state.replayCache.loaded && state.replayCache.frames.length > 0) {
        state.trace = state.replayCache.trace;
        state.meta = state.replayCache.meta;
        state.frames = state.replayCache.frames;
        state.currentIdx = clamp(state.replayCache.currentIdx, 0, state.frames.length - 1);

        dom.frameSlider.min = "0";
        dom.frameSlider.max = String(Math.max(0, state.frames.length - 1));
        dom.frameSlider.value = String(state.currentIdx);

        populateMetaAndKpis();
        populateBeforeAfterBanner();
        populateLatencyMeta();
        hideStageMessage();
        renderAll();
      } else {
        loadAllData();
      }
    }
  }

  function getImageEntry(frame) {
    const url = resolveImageUrl(frame && frame.image);
    if (!url) return null;
    let entry = state.imageCache.get(url);
    if (!entry) {
      const img = new Image();
      entry = { img, loaded: false, error: false, url };
      img.onload = () => {
        entry.loaded = true;
        const cur = state.frames[state.currentIdx];
        if (cur && resolveImageUrl(cur.image) === url) {
          state.lastLoadedImg = img;
          renderVideoCanvas();
        }
      };
      img.onerror = () => {
        entry.error = true;
      };
      img.src = url;
      state.imageCache.set(url, entry);
    }
    return entry;
  }

  function preloadAround(idx) {
    if (!state.frames.length) return;
    const total = state.frames.length;
    for (let offset = 0; offset <= 12; offset++) {
      const f = state.frames[(idx + offset) % total];
      if (f) getImageEntry(f);
    }
  }

  function backgroundPrefetchFrames() {
    // Progressive batch prefetch for smooth 60fps scrubbing up to 600 frames
    const maxPrefetch = Math.min(state.frames.length, 600);
    let cursor = 0;
    const step = () => {
      const batchEnd = Math.min(cursor + 8, maxPrefetch);
      for (; cursor < batchEnd; cursor++) {
        getImageEntry(state.frames[cursor]);
      }
      if (cursor < maxPrefetch) {
        setTimeout(step, 40);
      }
    };
    setTimeout(step, 80);
  }

  // ==================== Header KPIs & Before/After ====================
  function populateMetaAndKpis() {
    const meta = state.meta || {};
    const lat = meta.latency_ms || {};

    dom.metaSource.textContent = `数据源: ${meta.source || "RK3588"}`;
    const coreTxt = meta.pose_core ? ` · Core ${meta.pose_core}` : "";
    dom.metaBackend.textContent = `后端: ${(meta.backend || "rknn").toUpperCase()}${coreTxt}`;
    const fpsTxt = isFiniteNum(meta.source_fps) ? ` @ ${meta.source_fps.toFixed(0)} FPS` : "";
    if (state.viewMode === "live") {
      const totalSeen = isFiniteNum(meta.frames) ? meta.frames : state.frames.length;
      dom.metaFrames.textContent = `实时帧: ${totalSeen}${fpsTxt}`;
    } else {
      dom.metaFrames.textContent = `帧数: ${state.frames.length}${fpsTxt}`;
    }

    dom.kpiTrackFps.textContent = fmt(meta.track_only_fps, 1);
    dom.kpiEffFps.textContent = fmt(meta.effective_fps, 1);
    dom.kpiRoiP50.innerHTML = `${fmt(lat.roi_prep_ms && lat.roi_prep_ms.p50, 2)}<small>ms</small>`;
    dom.kpiPoseP50.innerHTML = `${fmt(lat.pose_npu_ms && lat.pose_npu_ms.p50, 2)}<small>ms</small>`;
    dom.kpiEskfP50.innerHTML = `${fmt(lat.eskf_ms && lat.eskf_ms.p50, 2)}<small>ms</small>`;
  }

  function populateBeforeAfterBanner() {
    const ba = state.beforeAfter;
    if (!ba || !ba.before || !ba.after) {
      dom.beforeAfterBanner.classList.add("hidden");
      dom.kpiSpeedupCard.classList.add("hidden");
      return;
    }

    const b = ba.before;
    const a = ba.after;

    dom.baBeforeLabel.textContent = b.label || "优化前";
    dom.baAfterLabel.textContent = a.label || "优化后";

    dom.baBeforeMetrics.textContent =
      `ROI P50 ${fmt(b.roi_prep_p50_ms, 2)}ms · Total P50 ${fmt(b.total_p50_ms, 2)}ms · Track ${fmt(b.track_only_fps, 1)} FPS · Eff ${fmt(b.effective_fps, 1)} FPS`;
    dom.baAfterMetrics.textContent =
      `ROI P50 ${fmt(a.roi_prep_p50_ms, 2)}ms · Total P50 ${fmt(a.total_p50_ms, 2)}ms · Track ${fmt(a.track_only_fps, 1)} FPS · Eff ${fmt(a.effective_fps, 1)} FPS`;

    const roiSpeedup =
      isFiniteNum(b.roi_prep_p50_ms) && isFiniteNum(a.roi_prep_p50_ms) && a.roi_prep_p50_ms > 0
        ? b.roi_prep_p50_ms / a.roi_prep_p50_ms
        : null;
    const fpsSpeedup =
      isFiniteNum(a.effective_fps) && isFiniteNum(b.effective_fps) && b.effective_fps > 0
        ? a.effective_fps / b.effective_fps
        : null;
    const totalReduction =
      isFiniteNum(b.total_p50_ms) && isFiniteNum(a.total_p50_ms) && b.total_p50_ms > 0
        ? ((b.total_p50_ms - a.total_p50_ms) / b.total_p50_ms) * 100
        : null;

    dom.baRoiSpeedup.textContent = isFiniteNum(roiSpeedup) ? `ROI 提速 ${roiSpeedup.toFixed(1)}×` : "ROI --×";
    dom.baFpsSpeedup.textContent = isFiniteNum(fpsSpeedup)
      ? `Eff FPS ${fpsSpeedup.toFixed(2)}×`
      : "FPS --×";
    dom.baTotalDelta.textContent = isFiniteNum(totalReduction)
      ? `单帧 P50 ↓${totalReduction.toFixed(1)}%`
      : "耗时 --%";

    dom.kpiSpeedupBadge.textContent = isFiniteNum(fpsSpeedup)
      ? `${fmt(b.effective_fps, 1)}→${fmt(a.effective_fps, 1)} (${fpsSpeedup.toFixed(2)}×)`
      : isFiniteNum(roiSpeedup)
        ? `ROI ${roiSpeedup.toFixed(1)}×`
        : "--";

    dom.beforeAfterBanner.classList.remove("hidden");
    dom.kpiSpeedupCard.classList.remove("hidden");
  }

  function populateLatencyMeta() {
    const lat = (state.meta && state.meta.latency_ms) || {};
    const map = [
      ["Lightfc", lat.lightfc_ms],
      ["Roi", lat.roi_prep_ms],
      ["Pose", lat.pose_npu_ms],
      ["Eskf", lat.eskf_ms],
      ["Yolo", lat.yolo_ms],
      ["Total", lat.total_ms],
    ];
    for (const [suffix, obj] of map) {
      const elP50 = $(`latP50${suffix}`);
      const elP95 = $(`latP95${suffix}`);
      if (elP50) elP50.textContent = obj && isFiniteNum(obj.p50) ? `${obj.p50.toFixed(2)}ms` : "--";
      if (elP95) elP95.textContent = obj && isFiniteNum(obj.p95) ? `${obj.p95.toFixed(2)}ms` : "--";
    }
  }

  // ==================== Camera Projection Math ====================
  function getIntrinsics() {
    const meta = state.meta || {};
    const imgSize = Array.isArray(meta.image_size) && meta.image_size.length === 2 ? meta.image_size : [1280, 720];
    const K =
      Array.isArray(meta.K) && meta.K.length === 3
        ? meta.K
        : [
            [467.22, 0, imgSize[0] / 2],
            [0, 467.48, imgSize[1] / 2],
            [0, 0, 1],
          ];
    return { imgW: imgSize[0], imgH: imgSize[1], K };
  }

  function projectCamPoint(P, K, drawRect, imgW, imgH) {
    if (!Array.isArray(P) || P.length < 3) return null;
    const [X, Y, Z] = P;
    if (!isFiniteNum(X) || !isFiniteNum(Y) || !isFiniteNum(Z) || Z <= 0.05) return null;
    const u = (K[0][0] * X + K[0][1] * Y) / Z + K[0][2];
    const v = (K[1][0] * X + K[1][1] * Y) / Z + K[1][2];
    const sx = drawRect.w / imgW;
    const sy = drawRect.h / imgH;
    return {
      x: drawRect.x + u * sx,
      y: drawRect.y + v * sy,
      z: Z,
    };
  }

  // ==================== 1. Main Video Canvas ====================
  function renderVideoCanvas() {
    const { ctx, w, h } = setupCanvas(dom.videoCanvas);
    ctx.fillStyle = "#040811";
    ctx.fillRect(0, 0, w, h);

    if (!state.frames.length) return;
    const frame = state.frames[state.currentIdx];
    const { imgW, imgH, K } = getIntrinsics();

    // Compute fitted 16:9 (or image aspect) draw rectangle
    const aspect = imgW / imgH;
    let drawW = w;
    let drawH = w / aspect;
    if (drawH > h) {
      drawH = h;
      drawW = h * aspect;
    }
    const drawRect = {
      x: (w - drawW) / 2,
      y: (h - drawH) / 2,
      w: drawW,
      h: drawH,
    };
    const sx = drawRect.w / imgW;
    const sy = drawRect.h / imgH;

    // Draw frame image (direct live image in live mode, cached image in replay mode)
    let imgToDraw = null;
    let entry = null;
    if (state.viewMode === "live") {
      imgToDraw = state.liveImg;
    } else {
      entry = getImageEntry(frame);
      if (entry && entry.loaded) {
        imgToDraw = entry.img;
        state.lastLoadedImg = entry.img;
      } else if (state.lastLoadedImg) {
        imgToDraw = state.lastLoadedImg;
      }
    }

    if (imgToDraw) {
      ctx.drawImage(imgToDraw, drawRect.x, drawRect.y, drawRect.w, drawRect.h);
    } else {
      // Subtle grid placeholder if JPEG missing
      ctx.fillStyle = "#08101f";
      ctx.fillRect(drawRect.x, drawRect.y, drawRect.w, drawRect.h);
      ctx.strokeStyle = "rgba(56, 189, 248, 0.08)";
      ctx.lineWidth = 1;
      for (let gx = drawRect.x; gx < drawRect.x + drawRect.w; gx += 40) {
        ctx.beginPath();
        ctx.moveTo(gx, drawRect.y);
        ctx.lineTo(gx, drawRect.y + drawRect.h);
        ctx.stroke();
      }
      for (let gy = drawRect.y; gy < drawRect.y + drawRect.h; gy += 40) {
        ctx.beginPath();
        ctx.moveTo(drawRect.x, gy);
        ctx.lineTo(drawRect.x + drawRect.w, gy);
        ctx.stroke();
      }
      ctx.fillStyle = "rgba(152, 171, 199, 0.6)";
      ctx.font = "12px var(--font-mono), monospace";
      ctx.textAlign = "center";
      ctx.fillText(
        state.viewMode === "live"
          ? "等待 RK3588 实时图像帧…"
          : entry && entry.error
            ? `帧图像缺失: ${frame.image || "--"}`
            : `加载帧图像: ${frame.image || "--"}`,
        drawRect.x + drawRect.w / 2,
        drawRect.y + drawRect.h / 2
      );
      ctx.textAlign = "left";
    }

    // Subtle viewport frame border
    ctx.strokeStyle = "rgba(56, 189, 248, 0.22)";
    ctx.lineWidth = 1;
    ctx.strokeRect(drawRect.x + 0.5, drawRect.y + 0.5, drawRect.w - 1, drawRect.h - 1);

    // Clip overlays to image region
    ctx.save();
    ctx.beginPath();
    ctx.rect(drawRect.x, drawRect.y, drawRect.w, drawRect.h);
    ctx.clip();

    // --- Overlay 1: 2D Tracking Box + Fading 2D Center Trail ---
    if (state.overlays.bbox) {
      drawBboxAndTrail(ctx, frame, drawRect, sx, sy);
    }

    // --- Overlay 2: 3D Bearing Vector (Optical Center -> Target) ---
    if (state.overlays.bearing) {
      drawBearingOverlay(ctx, frame, K, drawRect, imgW, imgH, sx, sy);
    }

    // --- Overlay 3: Explicit 3D Body Frame Tri-Axis ---
    if (state.overlays.axes) {
      drawBodyAxesOverlay(ctx, frame, K, drawRect, imgW, imgH);
    }

    // --- Overlay 4: Video HUD Values ---
    if (state.overlays.hud) {
      drawVideoHudOverlay(ctx, frame, drawRect);
    }

    // --- SEARCH mode prominent live status pill ---
    if (isSearchFrame(frame)) {
      drawSearchBannerOverlay(ctx, drawRect);
    }

    ctx.restore();
  }

  function drawSearchBannerOverlay(ctx, drawRect) {
    const label = "搜索目标中 (将无人机放到镜头前)...";
    ctx.save();
    ctx.font = "bold 13px sans-serif";
    const tw = ctx.measureText(label).width;
    const padX = 16;
    const bw = tw + padX * 2 + 16;
    const bh = 32;
    const bx = drawRect.x + (drawRect.w - bw) / 2;
    const by = drawRect.y + drawRect.h - bh - 16;

    ctx.fillStyle = "rgba(6, 14, 28, 0.84)";
    ctx.strokeStyle = "rgba(56, 189, 248, 0.72)";
    ctx.lineWidth = 1.4;
    drawRoundedRect(ctx, bx, by, bw, bh, 999);
    ctx.fill();
    ctx.stroke();

    // Cyan indicator dot
    ctx.fillStyle = COLORS.sky;
    ctx.shadowColor = "rgba(56, 189, 248, 0.85)";
    ctx.shadowBlur = 8;
    ctx.beginPath();
    ctx.arc(bx + 16, by + bh / 2, 4.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;

    ctx.fillStyle = "#e0f2fe";
    ctx.textBaseline = "middle";
    ctx.fillText(label, bx + 28, by + bh / 2 + 0.5);
    ctx.restore();
  }

  function getFrameCenterImg(f) {
    if (f && Array.isArray(f.rectified_uv) && f.rectified_uv.length >= 2 && isFiniteNum(f.rectified_uv[0]) && isFiniteNum(f.rectified_uv[1])) {
      return [f.rectified_uv[0], f.rectified_uv[1]];
    }
    if (f && Array.isArray(f.bbox_xywh) && f.bbox_xywh.length >= 4 && isFiniteNum(f.bbox_xywh[0])) {
      return [f.bbox_xywh[0] + f.bbox_xywh[2] / 2, f.bbox_xywh[1] + f.bbox_xywh[3] / 2];
    }
    return null;
  }

  function drawBboxAndTrail(ctx, frame, drawRect, sx, sy) {
    // Fading 2D center trail (last 28 frames)
    const trailLen = 28;
    const startIdx = Math.max(0, state.currentIdx - trailLen);
    let prevPt = null;
    for (let i = startIdx; i <= state.currentIdx; i++) {
      const f = state.frames[i];
      const c = getFrameCenterImg(f);
      if (!c) {
        prevPt = null;
        continue;
      }
      const px = drawRect.x + c[0] * sx;
      const py = drawRect.y + c[1] * sy;
      if (prevPt) {
        const t = (i - startIdx) / Math.max(1, state.currentIdx - startIdx);
        ctx.strokeStyle = isYoloFrame(f)
          ? `rgba(245, 158, 11, ${0.15 + 0.65 * t})`
          : `rgba(34, 229, 138, ${0.12 + 0.72 * t})`;
        ctx.lineWidth = 1.2 + 1.6 * t;
        ctx.beginPath();
        ctx.moveTo(prevPt.x, prevPt.y);
        ctx.lineTo(px, py);
        ctx.stroke();
      }
      prevPt = { x: px, y: py };
    }

    // Current 2D bounding box
    const bb = frame.bbox_xywh;
    if (!Array.isArray(bb) || bb.length < 4 || !isFiniteNum(bb[0]) || !isFiniteNum(bb[2]) || bb[2] <= 0 || bb[3] <= 0) {
      return;
    }

    const bx = drawRect.x + bb[0] * sx;
    const by = drawRect.y + bb[1] * sy;
    const bw = bb[2] * sx;
    const bh = bb[3] * sy;

    const isYolo = isYoloFrame(frame);
    const isCoast = isCoastFrame(frame);
    const boxColor = isCoast ? COLORS.coral : isYolo ? COLORS.amber : COLORS.emerald;

    ctx.save();
    // Subtle translucent fill & thin outline
    ctx.fillStyle = isCoast
      ? "rgba(255, 77, 109, 0.08)"
      : isYolo
        ? "rgba(245, 158, 11, 0.08)"
        : "rgba(34, 229, 138, 0.07)";
    ctx.fillRect(bx, by, bw, bh);

    ctx.strokeStyle = boxColor;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1;
    ctx.strokeRect(bx, by, bw, bh);

    // Crisp aerospace corner brackets
    ctx.globalAlpha = 1.0;
    ctx.lineWidth = 2.4;
    ctx.shadowColor = boxColor;
    ctx.shadowBlur = 8;
    const cl = Math.max(8, Math.min(18, Math.min(bw, bh) * 0.28));

    ctx.beginPath();
    // TL
    ctx.moveTo(bx, by + cl);
    ctx.lineTo(bx, by);
    ctx.lineTo(bx + cl, by);
    // TR
    ctx.moveTo(bx + bw - cl, by);
    ctx.lineTo(bx + bw, by);
    ctx.lineTo(bx + bw, by + cl);
    // BR
    ctx.moveTo(bx + bw, by + bh - cl);
    ctx.lineTo(bx + bw, by + bh);
    ctx.lineTo(bx + bw - cl, by + bh);
    // BL
    ctx.moveTo(bx + cl, by + bh);
    ctx.lineTo(bx, by + bh);
    ctx.lineTo(bx, by + bh - cl);
    ctx.stroke();

    // Label pill above box
    ctx.shadowBlur = 0;
    const tagText = `${frame.mode || "TRACK"}${isCoast ? " · COAST" : ""}`;
    ctx.font = "bold 11px Consolas, ui-monospace, monospace";
    const tw = ctx.measureText(tagText).width;
    const tagW = tw + 12;
    const tagH = 18;
    const tagX = clamp(bx, drawRect.x + 4, drawRect.x + drawRect.w - tagW - 4);
    const tagY = by - tagH - 4 >= drawRect.y + 4 ? by - tagH - 4 : by + bh + 4;

    ctx.fillStyle = "rgba(6, 11, 20, 0.86)";
    drawRoundedRect(ctx, tagX, tagY, tagW, tagH, 4);
    ctx.fill();
    ctx.strokeStyle = boxColor;
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = boxColor;
    ctx.fillText(tagText, tagX + 6, tagY + 13);
    ctx.restore();
  }

  function drawBearingOverlay(ctx, frame, K, drawRect, imgW, imgH, sx, sy) {
    const cx = drawRect.x + K[0][2] * sx;
    const cy = drawRect.y + K[1][2] * sy;

    // Optical center reticle (cx, cy)
    ctx.save();
    ctx.strokeStyle = "rgba(34, 211, 238, 0.72)";
    ctx.lineWidth = 1.25;
    const r = 9;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(cx - 16, cy);
    ctx.lineTo(cx - 4, cy);
    ctx.moveTo(cx + 4, cy);
    ctx.lineTo(cx + 16, cy);
    ctx.moveTo(cx, cy - 16);
    ctx.lineTo(cx, cy - 4);
    ctx.moveTo(cx, cy + 4);
    ctx.lineTo(cx, cy + 16);
    ctx.stroke();

    ctx.fillStyle = "rgba(34, 211, 238, 0.85)";
    ctx.font = "10.5px Consolas, ui-monospace, monospace";
    ctx.fillText("光轴 O(cx,cy)", cx + 12, cy - 8);

    // Target rectified UV (fallback to projected bearing_cam or bbox center)
    let tx = null;
    let ty = null;
    if (Array.isArray(frame.rectified_uv) && isFiniteNum(frame.rectified_uv[0]) && isFiniteNum(frame.rectified_uv[1])) {
      tx = drawRect.x + frame.rectified_uv[0] * sx;
      ty = drawRect.y + frame.rectified_uv[1] * sy;
    } else if (Array.isArray(frame.bearing_cam) && isFiniteNum(frame.bearing_cam[2]) && frame.bearing_cam[2] > 0.05) {
      const p = projectCamPoint(frame.bearing_cam, K, drawRect, imgW, imgH);
      if (p) {
        tx = p.x;
        ty = p.y;
      }
    } else {
      const c = getFrameCenterImg(frame);
      if (c) {
        tx = drawRect.x + c[0] * sx;
        ty = drawRect.y + c[1] * sy;
      }
    }

    if (tx !== null && ty !== null) {
      // Glowing dashed ray + arrow from optical center to target
      ctx.save();
      ctx.shadowColor = "rgba(250, 204, 21, 0.65)";
      ctx.shadowBlur = 7;
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "rgba(250, 204, 21, 0.88)";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(tx, ty);
      ctx.stroke();
      ctx.setLineDash([]);

      drawArrow2D(ctx, cx, cy, tx, ty, COLORS.yellow, 1.8, 10);

      // Target rectified point dot
      ctx.fillStyle = COLORS.yellow;
      ctx.beginPath();
      ctx.arc(tx, ty, 3.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      // Bearing vector annotation near midpoint
      if (Array.isArray(frame.bearing_cam) && frame.bearing_cam.length === 3 && isFiniteNum(frame.bearing_cam[0])) {
        const mx = (cx + tx) / 2;
        const my = (cy + ty) / 2;
        const bTxt = `b=[${frame.bearing_cam[0].toFixed(2)}, ${frame.bearing_cam[1].toFixed(2)}, ${frame.bearing_cam[2].toFixed(2)}]`;
        ctx.font = "10.5px Consolas, ui-monospace, monospace";
        const bw = ctx.measureText(bTxt).width + 10;
        ctx.fillStyle = "rgba(6, 11, 20, 0.78)";
        drawRoundedRect(ctx, mx - bw / 2, my - 18, bw, 16, 4);
        ctx.fill();
        ctx.fillStyle = COLORS.yellow;
        ctx.fillText(bTxt, mx - bw / 2 + 5, my - 6.5);
      }
    }

    ctx.restore();
  }

  function drawBodyAxesOverlay(ctx, frame, K, drawRect, imgW, imgH) {
    const p = frame.p_cam_m;
    const R = frame.R_cam_from_body;
    if (
      !Array.isArray(p) ||
      p.length < 3 ||
      !Array.isArray(R) ||
      R.length < 3 ||
      !Array.isArray(R[0]) ||
      !Array.isArray(R[1]) ||
      !Array.isArray(R[2])
    ) {
      return;
    }
    if (!isFiniteNum(p[0]) || !isFiniteNum(p[1]) || !isFiniteNum(p[2]) || p[2] <= 0.08) return;

    const origin2D = projectCamPoint(p, K, drawRect, imgW, imgH);
    if (!origin2D) return;

    // Adaptive physical axis length in meters (scales naturally with target range)
    const axisLenM = clamp(0.22 * p[2], 0.22, 1.45);

    const axesSpec = [
      { name: "X_fwd", short: "X", col: 0, color: COLORS.coral },
      { name: "Y_right", short: "Y", col: 1, color: COLORS.emerald },
      { name: "Z_up", short: "Z", col: 2, color: COLORS.sky },
    ];

    const projected = [];
    for (const ax of axesSpec) {
      const tip3D = [
        p[0] + axisLenM * R[0][ax.col],
        p[1] + axisLenM * R[1][ax.col],
        p[2] + axisLenM * R[2][ax.col],
      ];
      const tip2D = projectCamPoint(tip3D, K, drawRect, imgW, imgH);
      if (tip2D) {
        projected.push({ ...ax, tip2D });
      }
    }

    // Painter's algorithm: draw farthest axis tip first (larger Z first)
    projected.sort((a, b) => b.tip2D.z - a.tip2D.z);

    ctx.save();
    // Subtle 3D origin ring
    ctx.strokeStyle = "rgba(255, 255, 255, 0.72)";
    ctx.fillStyle = "rgba(34, 211, 238, 0.35)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(origin2D.x, origin2D.y, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    for (const ax of projected) {
      // Dark halo for contrast against bright video pixels
      ctx.strokeStyle = "rgba(4, 8, 17, 0.75)";
      ctx.lineWidth = 5;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(origin2D.x, origin2D.y);
      ctx.lineTo(ax.tip2D.x, ax.tip2D.y);
      ctx.stroke();

      drawArrow2D(ctx, origin2D.x, origin2D.y, ax.tip2D.x, ax.tip2D.y, ax.color, 2.8, 11);

      // Axis label badge at tip
      const dx = ax.tip2D.x - origin2D.x;
      const dy = ax.tip2D.y - origin2D.y;
      const dist = Math.hypot(dx, dy) || 1;
      const lx = ax.tip2D.x + (dx / dist) * 12;
      const ly = ax.tip2D.y + (dy / dist) * 12;

      ctx.font = "bold 11px Consolas, ui-monospace, monospace";
      ctx.fillStyle = "rgba(4, 8, 17, 0.82)";
      ctx.beginPath();
      ctx.arc(lx, ly, 8.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = ax.color;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(ax.short, lx, ly + 0.5);
    }

    ctx.restore();
  }

  function drawVideoHudOverlay(ctx, frame, drawRect) {
    const p = Array.isArray(frame.p_cam_m) ? frame.p_cam_m : null;
    const rpy = Array.isArray(frame.filtered_rpy_deg) ? frame.filtered_rpy_deg : frame.raw_rpy_deg;
    const b = Array.isArray(frame.bearing_cam) ? frame.bearing_cam : null;
    const bNorm =
      b && isFiniteNum(b[0]) && isFiniteNum(b[1]) && isFiniteNum(b[2])
        ? Math.hypot(b[0], b[1], b[2])
        : null;

    const searching = isSearchFrame(frame);
    const coasting = isCoastFrame(frame);
    const lines = [
      `MODE  ${frame.mode || "--"}${searching ? " [搜索目标中]" : coasting ? " [COASTING]" : ""}`,
      `FRAME #${String(frame.idx != null ? frame.idx : state.currentIdx).padStart(4, "0")}  (SRC #${frame.source_index != null ? frame.source_index : "--"})`,
      `DEPTH Z = ${p && isFiniteNum(p[2]) ? p[2].toFixed(2) : "--"} m  (Raw ${fmt(frame.raw_depth_z, 2)} m)`,
      `R/P/Y ${rpy ? `${fmtSigned(rpy[0], 1)}° / ${fmtSigned(rpy[1], 1)}° / ${fmtSigned(rpy[2], 1)}°` : "--"}`,
      `||b|| ${fmt(bNorm, 4)}   LAT ${frame.ms ? fmt(frame.ms.total, 1) : "--"} ms`,
    ];

    const padX = 10;
    const padY = 8;
    const lineH = 16;
    const boxW = 294;
    const boxH = padY * 2 + lines.length * lineH;
    const bx = drawRect.x + 12;
    const by = drawRect.y + 12;

    ctx.save();
    ctx.fillStyle = "rgba(6, 11, 22, 0.78)";
    ctx.strokeStyle = searching
      ? "rgba(56, 189, 248, 0.55)"
      : isYoloFrame(frame)
        ? "rgba(245, 158, 11, 0.55)"
        : coasting
          ? "rgba(255, 77, 109, 0.6)"
          : "rgba(34, 211, 238, 0.42)";
    ctx.lineWidth = 1;
    drawRoundedRect(ctx, bx, by, boxW, boxH, 7);
    ctx.fill();
    ctx.stroke();

    ctx.font = "11.5px Consolas, ui-monospace, monospace";
    lines.forEach((txt, idx) => {
      if (idx === 0) {
        ctx.fillStyle = searching
          ? COLORS.sky
          : coasting
            ? COLORS.coral
            : isYoloFrame(frame)
              ? COLORS.amber
              : COLORS.emerald;
      } else if (idx === 2) {
        ctx.fillStyle = COLORS.cyan;
      } else {
        ctx.fillStyle = "#dce8fb";
      }
      ctx.fillText(txt, bx + padX, by + padY + 12 + idx * lineH);
    });
    ctx.restore();
  }

  // ==================== 2. Panel A: 3D Unit Sphere (S^2) + Body Attitude ====================
  function camToDisplay3D(v) {
    // Camera frame: +X Right, +Y Down, +Z Forward -> Display 3D: +X Right, +Y Forward, +Z Up
    return [v[0], v[2], -v[1]];
  }

  function rotateOrbit3D(p) {
    const cy = Math.cos(state.orbit.yaw);
    const sy = Math.sin(state.orbit.yaw);
    const cp = Math.cos(state.orbit.pitch);
    const sp = Math.sin(state.orbit.pitch);

    // Rotate around display Z (up) by yaw
    const x1 = p[0] * cy - p[1] * sy;
    const y1 = p[0] * sy + p[1] * cy;
    const z1 = p[2];

    // Rotate around screen X by pitch
    const x2 = x1;
    const y2 = y1 * cp - z1 * sp;
    const z2 = y1 * sp + z1 * cp;

    // Screen x = x2, Screen y = -z2, Depth = y2 (larger = farther)
    return { sx: x2, sy: -z2, depth: y2 };
  }

  function projectIso(p3, cx, cy, scale) {
    const r = rotateOrbit3D(p3);
    const persp = 1 / (1 + r.depth * 0.14);
    return {
      x: cx + r.sx * scale * persp,
      y: cy + r.sy * scale * persp,
      depth: r.depth,
    };
  }

  function render3DPanel() {
    const { ctx, w, h } = setupCanvas(dom.sphereCanvas);
    ctx.fillStyle = COLORS.bgCanvas;
    ctx.fillRect(0, 0, w, h);

    // Subtle radial backdrop
    const grad = ctx.createRadialGradient(w * 0.3, h * 0.5, 10, w * 0.3, h * 0.5, w * 0.6);
    grad.addColorStop(0, "rgba(34, 211, 238, 0.06)");
    grad.addColorStop(1, "transparent");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // Vertical split: Left = Bearing Unit Sphere (S^2), Right = Body Frame Attitude Cube
    const splitX = Math.round(w * 0.55);
    ctx.strokeStyle = "rgba(100, 148, 212, 0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(splitX + 0.5, 10);
    ctx.lineTo(splitX + 0.5, h - 10);
    ctx.stroke();

    const frame = state.frames[state.currentIdx];
    renderUnitSphereSubView(ctx, 0, 0, splitX, h, frame);
    renderAttitudeSubView(ctx, splitX, 0, w - splitX, h, frame);
  }

  function renderUnitSphereSubView(ctx, ox, oy, vw, vh, frame) {
    const cx = ox + vw * 0.5;
    const cy = oy + vh * 0.53;
    const radius = Math.min(vw, vh) * 0.36;

    // Sub-title
    ctx.fillStyle = COLORS.textSecondary;
    ctx.font = "11px sans-serif";
    ctx.fillText("视线单位球 S² (Camera Frame)", ox + 10, oy + 16);

    // Outer sphere silhouette
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.25)";
    ctx.fillStyle = "rgba(14, 28, 52, 0.35)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Wireframe latitude/longitude rings
    const drawCircle3D = (ptFn, strokeStyle, dash = []) => {
      ctx.beginPath();
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = 1;
      ctx.setLineDash(dash);
      const steps = 48;
      for (let i = 0; i <= steps; i++) {
        const a = (i / steps) * Math.PI * 2;
        const q = projectIso(ptFn(a), cx, cy, radius);
        if (i === 0) ctx.moveTo(q.x, q.y);
        else ctx.lineTo(q.x, q.y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    };

    // Equator (horizontal plane z=0 in display -> y_cam=0)
    drawCircle3D((a) => [Math.cos(a), Math.sin(a), 0], "rgba(100, 148, 212, 0.24)");
    // Meridians
    drawCircle3D((a) => [Math.cos(a), 0, Math.sin(a)], "rgba(100, 148, 212, 0.16)", [3, 3]);
    drawCircle3D((a) => [0, Math.cos(a), Math.sin(a)], "rgba(100, 148, 212, 0.16)", [3, 3]);

    // Camera axes (+X Right, +Y Down, +Z Fwd optical axis)
    const origin = projectIso([0, 0, 0], cx, cy, radius);
    const camAxes = [
      { vec: camToDisplay3D([1.15, 0, 0]), label: "+X(R)", color: "rgba(255, 77, 109, 0.65)" },
      { vec: camToDisplay3D([0, 1.15, 0]), label: "+Y(D)", color: "rgba(34, 229, 138, 0.65)" },
      { vec: camToDisplay3D([0, 0, 1.22]), label: "+Z(Fwd)", color: "rgba(34, 211, 238, 0.8)" },
    ];
    for (const a of camAxes) {
      const tip = projectIso(a.vec, cx, cy, radius);
      drawArrow2D(ctx, origin.x, origin.y, tip.x, tip.y, a.color, 1.3, 6);
      ctx.fillStyle = a.color;
      ctx.font = "9.5px Consolas, ui-monospace, monospace";
      ctx.fillText(a.label, tip.x + 3, tip.y + 3);
    }

    // Cyan bearing trajectory trail on S^2
    const trailStart = Math.max(0, state.currentIdx - 60);
    let prev = null;
    for (let i = trailStart; i <= state.currentIdx; i++) {
      const b = state.frames[i] && state.frames[i].bearing_cam;
      if (!Array.isArray(b) || b.length < 3 || !isFiniteNum(b[0])) {
        prev = null;
        continue;
      }
      const norm = Math.hypot(b[0], b[1], b[2]) || 1;
      const disp = camToDisplay3D([b[0] / norm, b[1] / norm, b[2] / norm]);
      const pt = projectIso(disp, cx, cy, radius);
      if (prev) {
        const t = (i - trailStart) / Math.max(1, state.currentIdx - trailStart);
        ctx.strokeStyle = `rgba(34, 211, 238, ${0.15 + 0.85 * t})`;
        ctx.lineWidth = 1.1 + 1.5 * t;
        ctx.beginPath();
        ctx.moveTo(prev.x, prev.y);
        ctx.lineTo(pt.x, pt.y);
        ctx.stroke();
      }
      prev = pt;
    }

    // Yellow current bearing vector arrow
    if (frame && Array.isArray(frame.bearing_cam) && frame.bearing_cam.length === 3 && isFiniteNum(frame.bearing_cam[0])) {
      const b = frame.bearing_cam;
      const norm = Math.hypot(b[0], b[1], b[2]) || 1;
      const u = [b[0] / norm, b[1] / norm, b[2] / norm];
      const tip = projectIso(camToDisplay3D(u), cx, cy, radius);

      ctx.shadowColor = "rgba(250, 204, 21, 0.8)";
      ctx.shadowBlur = 8;
      drawArrow2D(ctx, origin.x, origin.y, tip.x, tip.y, COLORS.yellow, 2.4, 9);
      ctx.fillStyle = COLORS.yellow;
      ctx.beginPath();
      ctx.arc(tip.x, tip.y, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      // Azimuth / Elevation readout
      const azDeg = (Math.atan2(u[0], u[2]) * 180) / Math.PI;
      const elDeg = (Math.atan2(-u[1], Math.hypot(u[0], u[2])) * 180) / Math.PI;
      ctx.fillStyle = COLORS.yellow;
      ctx.font = "10.5px Consolas, ui-monospace, monospace";
      ctx.fillText(`Az ${fmtSigned(azDeg, 1)}°  El ${fmtSigned(elDeg, 1)}°`, ox + 10, oy + vh - 10);
    } else {
      ctx.fillStyle = COLORS.textMuted;
      ctx.font = "10.5px sans-serif";
      ctx.fillText("等待目标锁定视线…", ox + 10, oy + vh - 10);
    }

    ctx.restore();
  }

  function renderAttitudeSubView(ctx, ox, oy, vw, vh, frame) {
    const cx = ox + vw * 0.5;
    const cy = oy + vh * 0.53;
    const scale = Math.min(vw, vh) * 0.34;

    ctx.fillStyle = COLORS.textSecondary;
    ctx.font = "11px sans-serif";
    ctx.fillText("机身姿态 (R_cam←body)", ox + 10, oy + 16);

    const hasValidR =
      frame &&
      Array.isArray(frame.R_cam_from_body) &&
      frame.R_cam_from_body.length === 3 &&
      Array.isArray(frame.R_cam_from_body[0]) &&
      isFiniteNum(frame.R_cam_from_body[0][0]);
    const R = hasValidR
      ? frame.R_cam_from_body
      : [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
        ];

    // Helper: transform body vector -> camera vector -> display 3D -> 2D screen
    const bodyToScreen = (vb) => {
      const vc = [
        R[0][0] * vb[0] + R[0][1] * vb[1] + R[0][2] * vb[2],
        R[1][0] * vb[0] + R[1][1] * vb[1] + R[1][2] * vb[2],
        R[2][0] * vb[0] + R[2][1] * vb[1] + R[2][2] * vb[2],
      ];
      return projectIso(camToDisplay3D(vc), cx, cy, scale);
    };

    ctx.save();

    // 1. Faint reference cube in camera-aligned display frame
    const s = 0.78;
    const refVerts = [
      [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],
      [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s],
    ].map((v) => projectIso(v, cx, cy, scale));
    const cubeEdges = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    ctx.strokeStyle = "rgba(100, 148, 212, 0.16)";
    ctx.lineWidth = 1;
    for (const [i, j] of cubeEdges) {
      ctx.beginPath();
      ctx.moveTo(refVerts[i].x, refVerts[i].y);
      ctx.lineTo(refVerts[j].x, refVerts[j].y);
      ctx.stroke();
    }

    // 2. Rotating Body-Frame Attitude Cube (wireframe UAV fuselage box)
    const bx = 0.44;
    const by = 0.34;
    const bz = 0.16;
    const bodyVerts = [
      [-bx, -by, -bz], [bx, -by, -bz], [bx, by, -bz], [-bx, by, -bz],
      [-bx, -by, bz], [bx, -by, bz], [bx, by, bz], [-bx, by, bz],
    ].map(bodyToScreen);

    ctx.strokeStyle = "rgba(34, 211, 238, 0.5)";
    ctx.lineWidth = 1.25;
    for (const [i, j] of cubeEdges) {
      ctx.beginPath();
      ctx.moveTo(bodyVerts[i].x, bodyVerts[i].y);
      ctx.lineTo(bodyVerts[j].x, bodyVerts[j].y);
      ctx.stroke();
    }

    // 3. Wireframe X-Quadrotor Arms + 4 Rotor Rings
    const armLen = 0.74;
    const rotors = [
      { pos: [armLen * 0.72, armLen * 0.72, 0.06], front: true },
      { pos: [armLen * 0.72, -armLen * 0.72, 0.06], front: true },
      { pos: [-armLen * 0.72, armLen * 0.72, 0.06], front: false },
      { pos: [-armLen * 0.72, -armLen * 0.72, 0.06], front: false },
    ];
    const center2D = bodyToScreen([0, 0, 0]);

    for (const r of rotors) {
      const rp = bodyToScreen(r.pos);
      ctx.strokeStyle = r.front ? "rgba(255, 77, 109, 0.78)" : "rgba(148, 163, 184, 0.65)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(center2D.x, center2D.y);
      ctx.lineTo(rp.x, rp.y);
      ctx.stroke();

      // Rotor disc projected as 3D circle in body XY plane
      ctx.beginPath();
      const rr = 0.26;
      for (let k = 0; k <= 20; k++) {
        const a = (k / 20) * Math.PI * 2;
        const q = bodyToScreen([r.pos[0] + rr * Math.cos(a), r.pos[1] + rr * Math.sin(a), r.pos[2]]);
        if (k === 0) ctx.moveTo(q.x, q.y);
        else ctx.lineTo(q.x, q.y);
      }
      ctx.strokeStyle = r.front ? "rgba(255, 77, 109, 0.85)" : "rgba(56, 189, 248, 0.68)";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    // 4. Explicit Body Frame Tri-Axes (depth sorted)
    const axes = [
      { vec: [1.1, 0, 0], label: "X", color: COLORS.coral },
      { vec: [0, 1.1, 0], label: "Y", color: COLORS.emerald },
      { vec: [0, 0, 1.1], label: "Z", color: COLORS.sky },
    ].map((a) => ({ ...a, tip: bodyToScreen(a.vec) }));

    axes.sort((a, b) => b.tip.depth - a.tip.depth);
    for (const a of axes) {
      drawArrow2D(ctx, center2D.x, center2D.y, a.tip.x, a.tip.y, a.color, 2.5, 9);
      ctx.fillStyle = a.color;
      ctx.font = "bold 11px Consolas, ui-monospace, monospace";
      ctx.fillText(a.label, a.tip.x + 4, a.tip.y + 4);
    }

    // Bottom attitude readout
    const rpy = frame && (Array.isArray(frame.filtered_rpy_deg) ? frame.filtered_rpy_deg : frame.raw_rpy_deg);
    ctx.fillStyle = hasValidR ? COLORS.textSecondary : COLORS.textMuted;
    ctx.font = "10.5px Consolas, ui-monospace, monospace";
    const rpyStr = !hasValidR
      ? "等待姿态锁定…"
      : rpy
        ? `R ${fmtSigned(rpy[0], 1)}°  P ${fmtSigned(rpy[1], 1)}°  Y ${fmtSigned(rpy[2], 1)}°`
        : "R --  P --  Y --";
    ctx.fillText(rpyStr, ox + 10, oy + vh - 10);
    ctx.restore();
  }

  // ==================== 3. Panel B: Stage Latency Stacked Bar ====================
  function renderLatencyPanel() {
    const { ctx, w, h } = setupCanvas(dom.latencyCanvas);
    ctx.fillStyle = COLORS.bgCanvas;
    ctx.fillRect(0, 0, w, h);

    const frame = state.frames[state.currentIdx];
    const fms = (frame && frame.ms) || {};
    const metaLat = (state.meta && state.meta.latency_ms) || {};

    // Update current frame latency table cells
    const setCur = (id, val) => {
      const el = $(id);
      if (el) el.textContent = isFiniteNum(val) ? `${val.toFixed(2)}ms` : "--";
    };
    setCur("latCurLightfc", fms.lightfc);
    setCur("latCurRoi", fms.roi_prep);
    setCur("latCurPose", fms.pose);
    setCur("latCurEskf", fms.eskf);
    setCur("latCurYolo", fms.yolo);
    setCur("latCurTotal", fms.total);

    // Budget badge
    const curTotal = isFiniteNum(fms.total)
      ? fms.total
      : STAGE_DEFS.reduce((acc, s) => acc + (isFiniteNum(fms[s.key]) ? fms[s.key] : 0), 0);
    dom.latencyBudgetBadge.classList.remove("warn", "over");
    if (isFiniteNum(curTotal) && curTotal > 0) {
      const instFps = 1000 / curTotal;
      dom.latencyBudgetBadge.textContent = `${curTotal.toFixed(1)} ms (${instFps.toFixed(0)} FPS)`;
      if (curTotal > 33.33) dom.latencyBudgetBadge.classList.add("over");
      else if (curTotal > 16.67) dom.latencyBudgetBadge.classList.add("warn");
    } else {
      dom.latencyBudgetBadge.textContent = "-- ms";
    }

    // Build rows for stacked bars
    const curSegs = STAGE_DEFS.map((s) => ({
      label: s.label,
      color: s.color,
      val: isFiniteNum(fms[s.key]) ? Math.max(0, fms[s.key]) : 0,
    }));

    // P50 bar (exclude sparse YOLO from P50 track bar if total_ms.p50 is track-dominated)
    const p50Segs = STAGE_DEFS.filter((s) => s.key !== "yolo").map((s) => ({
      label: s.label,
      color: s.color,
      val: metaLat[s.metaKey] && isFiniteNum(metaLat[s.metaKey].p50) ? Math.max(0, metaLat[s.metaKey].p50) : 0,
    }));

    const curSum = curSegs.reduce((a, b) => a + b.val, 0);
    const p50Sum = p50Segs.reduce((a, b) => a + b.val, 0);

    // Dynamic axis max: at least 25ms, expands gracefully on YOLO frames
    const rawMax = Math.max(25, curSum * 1.15, p50Sum * 1.25, 18);
    const maxMs = rawMax <= 30 ? 30 : rawMax <= 45 ? 45 : Math.ceil(rawMax / 10) * 10;

    const padL = 56;
    const padR = 54;
    const padT = 22;
    const padB = 20;
    const plotW = Math.max(40, w - padL - padR);
    const toX = (ms) => padL + clamp(ms / maxMs, 0, 1) * plotW;

    // Grid lines & X axis ms ticks
    ctx.save();
    ctx.font = "10px Consolas, ui-monospace, monospace";
    const step = maxMs <= 30 ? 5 : maxMs <= 50 ? 10 : 20;
    for (let t = 0; t <= maxMs; t += step) {
      const x = toX(t);
      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, padT - 4);
      ctx.lineTo(x, h - padB);
      ctx.stroke();

      ctx.fillStyle = COLORS.textMuted;
      ctx.textAlign = "center";
      ctx.fillText(`${t}`, x, h - 6);
    }
    ctx.textAlign = "right";
    ctx.fillStyle = COLORS.textMuted;
    ctx.fillText("ms", w - 8, h - 6);

    // Draw stacked bar helper
    const drawStackedRow = (rowLabel, segs, totalVal, y, barH) => {
      ctx.fillStyle = COLORS.textSecondary;
      ctx.font = "11px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(rowLabel, padL - 8, y + barH * 0.68);

      // Bar track background
      ctx.fillStyle = "rgba(15, 25, 44, 0.9)";
      drawRoundedRect(ctx, padL, y, plotW, barH, 4);
      ctx.fill();

      let acc = 0;
      for (const seg of segs) {
        if (seg.val <= 0) continue;
        const x1 = toX(acc);
        const x2 = toX(acc + seg.val);
        const segW = Math.max(1.5, x2 - x1);
        ctx.fillStyle = seg.color;
        ctx.fillRect(x1, y + 1, segW, barH - 2);

        if (segW >= 34) {
          ctx.fillStyle = "#04101c";
          ctx.font = "bold 9.5px Consolas, ui-monospace, monospace";
          ctx.textAlign = "center";
          ctx.fillText(`${seg.val.toFixed(1)}`, x1 + segW / 2, y + barH * 0.66);
        }
        acc += seg.val;
      }

      // Total value label at right end
      ctx.fillStyle = COLORS.textPrimary;
      ctx.font = "bold 10.5px Consolas, ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText(`${totalVal.toFixed(1)}ms`, Math.min(w - 48, toX(acc) + 5), y + barH * 0.68);
    };

    const barH = 22;
    drawStackedRow("当前帧", curSegs, curTotal || curSum, padT + 2, barH);
    const metaTotalP50 = metaLat.total_ms && isFiniteNum(metaLat.total_ms.p50) ? metaLat.total_ms.p50 : p50Sum;
    drawStackedRow("全局P50", p50Segs, metaTotalP50, padT + barH + 14, barH);

    // 60 FPS (16.67 ms) reference line
    const x60 = toX(16.67);
    ctx.strokeStyle = COLORS.emerald;
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(x60, padT - 6);
    ctx.lineTo(x60, h - padB);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = COLORS.emerald;
    ctx.font = "bold 9.5px Consolas, ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText("60FPS (16.67ms)", x60, 12);

    // 30 FPS (33.33 ms) reference line if in range
    if (maxMs >= 34) {
      const x30 = toX(33.33);
      ctx.strokeStyle = "rgba(245, 158, 11, 0.72)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x30, padT - 4);
      ctx.lineTo(x30, h - padB);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "rgba(245, 158, 11, 0.85)";
      ctx.fillText("30FPS", x30, 12);
    }

    ctx.restore();
  }

  // ==================== 4. Panel C: Numeric Telemetry Grid ====================
  function renderNumericTelemetry() {
    const frame = state.frames[state.currentIdx];
    if (!frame) return;

    // Header mode badge & frame counter
    const modeStr = frame.mode || "TRACK";
    const searching = isSearchFrame(frame);
    const coasting = isCoastFrame(frame);
    dom.modeBadge.textContent = searching
      ? "SEARCH · 搜索目标中"
      : coasting
        ? `${modeStr}${modeStr.toUpperCase().includes("COAST") ? "" : " · COAST"}`
        : modeStr;
    dom.modeBadge.classList.remove("mode-lightfc", "mode-yolo", "mode-coast", "mode-search");
    if (searching) dom.modeBadge.classList.add("mode-search");
    else if (coasting) dom.modeBadge.classList.add("mode-coast");
    else if (isYoloFrame(frame)) dom.modeBadge.classList.add("mode-yolo");
    else dom.modeBadge.classList.add("mode-lightfc");

    const fIdx = frame.idx != null ? frame.idx : state.currentIdx;
    const srcTxt = frame.source_index != null ? ` | Src #${frame.source_index}` : "";
    if (state.viewMode === "live") {
      dom.frameCounter.textContent = `LIVE #${String(fIdx).padStart(4, "0")}${srcTxt}`;
    } else {
      dom.frameCounter.textContent = `Frame ${String(fIdx).padStart(3, "0")} / ${String(state.frames.length - 1).padStart(3, "0")}${srcTxt}`;
    }

    // Scrubber sync (replay mode)
    if (state.viewMode === "replay") {
      dom.frameSlider.value = String(state.currentIdx);
      const fps = state.meta && isFiniteNum(state.meta.source_fps) && state.meta.source_fps > 0 ? state.meta.source_fps : 30;
      const curSec = state.currentIdx / fps;
      const totSec = Math.max(0, state.frames.length - 1) / fps;
      dom.scrubberTime.textContent = `${curSec.toFixed(2)}s / ${totSec.toFixed(2)}s`;
    }

    // Status flags
    dom.flagInit.textContent = frame.initialized ? "ESKF INIT" : "UNINIT";
    dom.flagInit.className = `flag-pill ${frame.initialized ? "ok" : ""}`;

    dom.flagCoast.textContent = searching ? "SEARCH" : coasting ? "COASTING" : "LOCKED";
    dom.flagCoast.className = `flag-pill ${searching ? "" : coasting ? "alert" : "ok"}`;

    // Position p_cam_m
    const p = Array.isArray(frame.p_cam_m) ? frame.p_cam_m : [];
    dom.valPx.textContent = fmtSigned(p[0], 3);
    dom.valPy.textContent = fmtSigned(p[1], 3);
    dom.valPz.textContent = fmt(p[2], 3);

    // Bearing b_cam
    const b = Array.isArray(frame.bearing_cam) ? frame.bearing_cam : [];
    dom.valBx.textContent = fmtSigned(b[0], 4);
    dom.valBy.textContent = fmtSigned(b[1], 4);
    dom.valBz.textContent = fmtSigned(b[2], 4);
    const bNorm = isFiniteNum(b[0]) && isFiniteNum(b[1]) && isFiniteNum(b[2]) ? Math.hypot(b[0], b[1], b[2]) : null;
    dom.valBNorm.textContent = `‖b‖=${fmt(bNorm, 4)}`;

    // Depth Raw vs Filtered
    const rawZ = frame.raw_depth_z;
    const filtZ = p[2];
    dom.valRawZ.textContent = fmt(rawZ, 3);
    dom.valFiltZ.textContent = fmt(filtZ, 3);
    const dz = isFiniteNum(filtZ) && isFiniteNum(rawZ) ? filtZ - rawZ : null;
    dom.valDeltaZ.textContent = fmtSigned(dz, 3);

    // Attitude Filtered vs Raw R/P/Y
    const frpy = Array.isArray(frame.filtered_rpy_deg) ? frame.filtered_rpy_deg : [];
    const rrpy = Array.isArray(frame.raw_rpy_deg) ? frame.raw_rpy_deg : [];
    dom.valFiltR.textContent = `${fmtSigned(frpy[0], 1)}°`;
    dom.valFiltP.textContent = `${fmtSigned(frpy[1], 1)}°`;
    dom.valFiltY.textContent = `${fmtSigned(frpy[2], 1)}°`;
    dom.valRawR.textContent = `Raw ${fmtSigned(rrpy[0], 1)}°`;
    dom.valRawP.textContent = `Raw ${fmtSigned(rrpy[1], 1)}°`;
    dom.valRawY.textContent = `Raw ${fmtSigned(rrpy[2], 1)}°`;

    // Body velocity & angular velocity
    const vb = Array.isArray(frame.v_body_m_s) ? frame.v_body_m_s : [];
    dom.valVx.textContent = fmtSigned(vb[0], 2);
    dom.valVy.textContent = fmtSigned(vb[1], 2);
    dom.valVz.textContent = fmtSigned(vb[2], 2);

    const wb = Array.isArray(frame.omega_body_rad_s) ? frame.omega_body_rad_s : [];
    dom.valWx.textContent = fmtSigned(wb[0], 2);
    dom.valWy.textContent = fmtSigned(wb[1], 2);
    dom.valWz.textContent = fmtSigned(wb[2], 2);
  }

  // ==================== 5. Scrubber YOLO Tick Track ====================
  function renderScrubberTicks() {
    const { ctx, w, h } = setupCanvas(dom.scrubberTicksCanvas);
    ctx.clearRect(0, 0, w, h);
    const n = state.frames.length;
    if (n <= 1) return;

    const pad = 7;
    const span = Math.max(1, w - pad * 2);

    // Progress fill behind slider
    const progX = pad + (state.currentIdx / (n - 1)) * span;
    ctx.fillStyle = "rgba(34, 211, 238, 0.35)";
    ctx.fillRect(pad, h / 2 - 2.5, Math.max(0, progX - pad), 5);

    // YOLO_VERIFY amber tick marks & coasting coral ticks
    for (let i = 0; i < n; i++) {
      const f = state.frames[i];
      const x = pad + (i / (n - 1)) * span;
      if (isYoloFrame(f)) {
        ctx.fillStyle = "rgba(245, 158, 11, 0.9)";
        ctx.fillRect(x - 1, 1, 2.2, 6);
      }
      if (f.coasting) {
        ctx.fillStyle = "rgba(255, 77, 109, 0.9)";
        ctx.fillRect(x - 1, h - 6, 2.2, 5);
      }
    }
  }

  // ==================== 6. Bottom Synchronized Charts ====================
  function computeRange(values, defaultMin, defaultMax, padRatio = 0.12) {
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of values) {
      if (isFiniteNum(v)) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [defaultMin, defaultMax];
    if (Math.abs(hi - lo) < 1e-3) {
      return [lo - 1, hi + 1];
    }
    const pad = (hi - lo) * padRatio;
    return [lo - pad, hi + pad];
  }

  function renderDepthChart() {
    const { ctx, w, h } = setupCanvas(dom.depthChartCanvas);
    ctx.fillStyle = COLORS.bgCanvas;
    ctx.fillRect(0, 0, w, h);

    const n = state.frames.length;
    if (!n) return;

    const padL = 48;
    const padR = 16;
    const padT = 16;
    const padB = 24;
    state.chartMeta.depth = { padL, padR };

    const plotW = Math.max(20, w - padL - padR);
    const plotH = Math.max(20, h - padT - padB);

    const rawSeries = state.frames.map((f) => (isFiniteNum(f.raw_depth_z) ? f.raw_depth_z : null));
    const filtSeries = state.frames.map((f) =>
      Array.isArray(f.p_cam_m) && isFiniteNum(f.p_cam_m[2]) ? f.p_cam_m[2] : null
    );

    const [yMin, yMax] = computeRange([...rawSeries, ...filtSeries], 0, 5, 0.14);
    const toX = (i) => padL + (n > 1 ? (i / (n - 1)) * plotW : plotW / 2);
    const toY = (v) => padT + (1 - (v - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

    // Grid & Y ticks
    drawChartGrid(ctx, padL, padT, plotW, plotH, yMin, yMax, n, 4, "m");

    // YOLO_VERIFY vertical ticks
    drawYoloTicks(ctx, padL, padT, plotW, plotH, n);

    // Raw RAD dashed line
    ctx.save();
    ctx.strokeStyle = COLORS.rawDashed;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([5, 4]);
    drawPolyline(ctx, rawSeries, toX, toY);
    ctx.setLineDash([]);

    // Dynamic-RAD Filtered solid cyan line + subtle area glow
    ctx.strokeStyle = COLORS.cyan;
    ctx.lineWidth = 2.2;
    ctx.shadowColor = "rgba(34, 211, 238, 0.45)";
    ctx.shadowBlur = 6;
    drawPolyline(ctx, filtSeries, toX, toY);
    ctx.shadowBlur = 0;

    // Red vertical cursor
    const cx = toX(state.currentIdx);
    drawCursorLine(ctx, cx, padT, plotH);

    // Highlight current frame points
    const curRaw = rawSeries[state.currentIdx];
    const curFilt = filtSeries[state.currentIdx];
    if (isFiniteNum(curRaw)) {
      ctx.fillStyle = "#cbd5e1";
      ctx.beginPath();
      ctx.arc(cx, toY(curRaw), 3.4, 0, Math.PI * 2);
      ctx.fill();
    }
    if (isFiniteNum(curFilt)) {
      ctx.fillStyle = COLORS.cyan;
      ctx.strokeStyle = "#04101c";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, toY(curFilt), 4.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();

    dom.depthChartReadout.textContent = `Frame ${state.currentIdx} · Filtered ${fmt(curFilt, 2)} m · Raw ${fmt(curRaw, 2)} m`;
  }

  function renderRpyChart() {
    const { ctx, w, h } = setupCanvas(dom.rpyChartCanvas);
    ctx.fillStyle = COLORS.bgCanvas;
    ctx.fillRect(0, 0, w, h);

    const n = state.frames.length;
    if (!n) return;

    const padL = 48;
    const padR = 16;
    const padT = 16;
    const padB = 24;
    state.chartMeta.rpy = { padL, padR };

    const plotW = Math.max(20, w - padL - padR);
    const plotH = Math.max(20, h - padT - padB);

    const getArrVal = (arr, k) => (Array.isArray(arr) && isFiniteNum(arr[k]) ? arr[k] : null);
    const filtR = state.frames.map((f) => getArrVal(f.filtered_rpy_deg, 0));
    const filtP = state.frames.map((f) => getArrVal(f.filtered_rpy_deg, 1));
    const filtY = state.frames.map((f) => getArrVal(f.filtered_rpy_deg, 2));
    const rawR = state.frames.map((f) => getArrVal(f.raw_rpy_deg, 0));
    const rawP = state.frames.map((f) => getArrVal(f.raw_rpy_deg, 1));
    const rawY = state.frames.map((f) => getArrVal(f.raw_rpy_deg, 2));

    const [yMin, yMax] = computeRange(
      [...filtR, ...filtP, ...filtY, ...rawR, ...rawP, ...rawY],
      -45,
      45,
      0.12
    );
    const toX = (i) => padL + (n > 1 ? (i / (n - 1)) * plotW : plotW / 2);
    const toY = (v) => padT + (1 - (v - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

    drawChartGrid(ctx, padL, padT, plotW, plotH, yMin, yMax, n, 4, "°");

    // Zero degree reference line
    if (yMin < 0 && yMax > 0) {
      const y0 = toY(0);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y0);
      ctx.lineTo(padL + plotW, y0);
      ctx.stroke();
    }

    // YOLO_VERIFY vertical ticks
    drawYoloTicks(ctx, padL, padT, plotW, plotH, n);

    ctx.save();
    // Raw faint scatter dots
    const drawDots = (series, rgba) => {
      ctx.fillStyle = rgba;
      for (let i = 0; i < series.length; i++) {
        const v = series[i];
        if (!isFiniteNum(v)) continue;
        ctx.beginPath();
        ctx.arc(toX(i), toY(v), 1.9, 0, Math.PI * 2);
        ctx.fill();
      }
    };
    drawDots(rawR, "rgba(255, 77, 109, 0.35)");
    drawDots(rawP, "rgba(34, 229, 138, 0.35)");
    drawDots(rawY, "rgba(56, 189, 248, 0.35)");

    // Filtered solid curves
    const curves = [
      { data: filtR, color: COLORS.coral },
      { data: filtP, color: COLORS.emerald },
      { data: filtY, color: COLORS.sky },
    ];
    for (const c of curves) {
      ctx.strokeStyle = c.color;
      ctx.lineWidth = 2;
      drawPolyline(ctx, c.data, toX, toY);
    }

    // Red vertical cursor
    const cx = toX(state.currentIdx);
    drawCursorLine(ctx, cx, padT, plotH);

    // Highlight current frame points
    for (const c of curves) {
      const v = c.data[state.currentIdx];
      if (!isFiniteNum(v)) continue;
      ctx.fillStyle = c.color;
      ctx.strokeStyle = "#04101c";
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.arc(cx, toY(v), 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();

    dom.rpyChartReadout.textContent =
      `R ${fmtSigned(filtR[state.currentIdx], 1)}° · P ${fmtSigned(filtP[state.currentIdx], 1)}° · Y ${fmtSigned(filtY[state.currentIdx], 1)}°`;
  }

  function drawChartGrid(ctx, padL, padT, plotW, plotH, yMin, yMax, n, yTicks, unit) {
    ctx.save();
    ctx.font = "10px Consolas, ui-monospace, monospace";
    for (let k = 0; k <= yTicks; k++) {
      const frac = k / yTicks;
      const y = padT + frac * plotH;
      const val = yMax - frac * (yMax - yMin);

      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();

      ctx.fillStyle = COLORS.textMuted;
      ctx.textAlign = "right";
      const label = Math.abs(yMax - yMin) >= 10 ? val.toFixed(0) : val.toFixed(1);
      ctx.fillText(`${label}${unit}`, padL - 6, y + 3.5);
    }

    // X axis frame ticks
    const xTicks = Math.min(6, Math.max(2, n - 1));
    ctx.textAlign = "center";
    for (let k = 0; k <= xTicks; k++) {
      const idx = n > 1 ? Math.round((k / xTicks) * (n - 1)) : 0;
      const x = padL + (n > 1 ? (idx / (n - 1)) * plotW : plotW / 2);
      ctx.strokeStyle = "rgba(100, 148, 212, 0.09)";
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = COLORS.textMuted;
      ctx.fillText(`#${idx}`, x, padT + plotH + 15);
    }

    // Plot border
    ctx.strokeStyle = "rgba(100, 148, 212, 0.22)";
    ctx.strokeRect(padL, padT, plotW, plotH);
    ctx.restore();
  }

  function drawYoloTicks(ctx, padL, padT, plotW, plotH, n) {
    if (n <= 1) return;
    ctx.save();
    for (let i = 0; i < n; i++) {
      const f = state.frames[i];
      if (!isYoloFrame(f)) continue;
      const x = padL + (i / (n - 1)) * plotW;
      // Subtle translucent vertical band
      ctx.fillStyle = "rgba(245, 158, 11, 0.08)";
      ctx.fillRect(x - 1.5, padT, 3, plotH);
      // Crisp top & bottom amber tick
      ctx.fillStyle = COLORS.amber;
      ctx.fillRect(x - 1, padT, 2, 7);
      ctx.fillRect(x - 1, padT + plotH - 5, 2, 5);
    }
    ctx.restore();
  }

  function drawPolyline(ctx, series, toX, toY) {
    ctx.beginPath();
    let drawing = false;
    for (let i = 0; i < series.length; i++) {
      const v = series[i];
      if (!isFiniteNum(v)) {
        drawing = false;
        continue;
      }
      const x = toX(i);
      const y = toY(v);
      if (!drawing) {
        ctx.moveTo(x, y);
        drawing = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
  }

  function drawCursorLine(ctx, x, padT, plotH) {
    ctx.save();
    ctx.strokeStyle = COLORS.cursorRed;
    ctx.lineWidth = 1.6;
    ctx.shadowColor = "rgba(255, 59, 92, 0.65)";
    ctx.shadowBlur = 5;
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Small top triangle indicator
    ctx.fillStyle = COLORS.cursorRed;
    ctx.beginPath();
    ctx.moveTo(x, padT + 5);
    ctx.lineTo(x - 4.5, padT - 2);
    ctx.lineTo(x + 4.5, padT - 2);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  // ==================== Master Render & Playback ====================
  function renderAll() {
    if (!state.frames.length) return;
    renderNumericTelemetry();
    renderVideoCanvas();
    renderScrubberTicks();
    render3DPanel();
    renderLatencyPanel();
    renderDepthChart();
    renderRpyChart();
  }

  function setFrame(idx) {
    if (!state.frames.length) return;
    const clamped = clamp(Math.round(idx), 0, state.frames.length - 1);
    if (clamped !== state.currentIdx) {
      state.currentIdx = clamped;
      preloadAround(clamped);
    }
    renderAll();
  }

  function updatePlayButtonUI() {
    dom.playIcon.textContent = state.playing ? "⏸" : "▶";
    dom.playText.textContent = state.playing ? "暂停" : "播放";
    dom.btnPlay.classList.toggle("playing", state.playing);
  }

  function startPlayback() {
    if (!state.frames.length) return;
    if (state.currentIdx >= state.frames.length - 1) {
      state.currentIdx = 0;
    }
    state.playing = true;
    state.lastTickTs = performance.now();
    state.accumMs = 0;
    updatePlayButtonUI();
    state.rafId = requestAnimationFrame(playbackTick);
  }

  function stopPlayback() {
    state.playing = false;
    if (state.rafId !== null) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    updatePlayButtonUI();
  }

  function togglePlayback() {
    if (state.playing) stopPlayback();
    else startPlayback();
  }

  function playbackTick(ts) {
    if (!state.playing) return;
    const dt = Math.min(120, Math.max(0, ts - state.lastTickTs));
    state.lastTickTs = ts;
    const baseFps =
      state.meta && isFiniteNum(state.meta.source_fps) && state.meta.source_fps > 0
        ? state.meta.source_fps
        : 30;
    const frameIntervalMs = 1000 / (baseFps * state.speed);
    state.accumMs += dt;

    if (state.accumMs >= frameIntervalMs) {
      const steps = Math.floor(state.accumMs / frameIntervalMs);
      state.accumMs -= steps * frameIntervalMs;
      let nextIdx = state.currentIdx + steps;
      if (nextIdx >= state.frames.length) {
        if (state.loop) {
          nextIdx = nextIdx % state.frames.length;
        } else {
          setFrame(state.frames.length - 1);
          stopPlayback();
          return;
        }
      }
      setFrame(nextIdx);
    }

    state.rafId = requestAnimationFrame(playbackTick);
  }

  // ==================== Interactive Controls & Events ====================
  function bindChartScrub(canvas, key) {
    let scrubbing = false;
    const pickFrame = (clientX) => {
      if (!state.frames.length) return;
      const rect = canvas.getBoundingClientRect();
      const { padL, padR } = state.chartMeta[key];
      const plotW = Math.max(1, rect.width - padL - padR);
      const frac = clamp((clientX - rect.left - padL) / plotW, 0, 1);
      const idx = Math.round(frac * (state.frames.length - 1));
      setFrame(idx);
    };

    canvas.addEventListener("pointerdown", (e) => {
      if (state.viewMode === "live") return;
      scrubbing = true;
      canvas.setPointerCapture(e.pointerId);
      stopPlayback();
      pickFrame(e.clientX);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!scrubbing) return;
      pickFrame(e.clientX);
    });
    canvas.addEventListener("pointerup", (e) => {
      if (!scrubbing) return;
      scrubbing = false;
      try {
        canvas.releasePointerCapture(e.pointerId);
      } catch (_) {}
    });
    canvas.addEventListener("pointercancel", () => {
      scrubbing = false;
    });
  }

  function bindOrbitControls() {
    const c = dom.sphereCanvas;
    c.addEventListener("pointerdown", (e) => {
      state.orbit.dragging = true;
      state.orbit.lastX = e.clientX;
      state.orbit.lastY = e.clientY;
      c.setPointerCapture(e.pointerId);
    });
    c.addEventListener("pointermove", (e) => {
      if (!state.orbit.dragging) return;
      const dx = e.clientX - state.orbit.lastX;
      const dy = e.clientY - state.orbit.lastY;
      state.orbit.lastX = e.clientX;
      state.orbit.lastY = e.clientY;
      state.orbit.yaw += dx * 0.012;
      state.orbit.pitch = clamp(state.orbit.pitch + dy * 0.012, -1.35, 1.35);
      render3DPanel();
    });
    const endDrag = (e) => {
      if (!state.orbit.dragging) return;
      state.orbit.dragging = false;
      try {
        c.releasePointerCapture(e.pointerId);
      } catch (_) {}
    };
    c.addEventListener("pointerup", endDrag);
    c.addEventListener("pointercancel", endDrag);

    const resetOrbit = () => {
      state.orbit.yaw = -0.62;
      state.orbit.pitch = 0.36;
      render3DPanel();
    };
    c.addEventListener("dblclick", resetOrbit);
    dom.btnResetView.addEventListener("click", resetOrbit);
  }

  function bindEvents() {
    dom.btnModeReplay.addEventListener("click", () => switchMode("replay"));
    dom.btnModeLive.addEventListener("click", () => switchMode("live"));
    dom.btnLiveReset.addEventListener("click", triggerLiveReset);
    dom.btnLiveResetFooter.addEventListener("click", triggerLiveReset);
    dom.btnReload.addEventListener("click", () => loadAllData());

    // Overlay toggles
    const wireToggle = (el, key) => {
      el.addEventListener("change", () => {
        state.overlays[key] = el.checked;
        renderVideoCanvas();
      });
    };
    wireToggle(dom.chkBbox, "bbox");
    wireToggle(dom.chkBearing, "bearing");
    wireToggle(dom.chkAxes, "axes");
    wireToggle(dom.chkHud, "hud");

    // Transport buttons
    dom.btnPlay.addEventListener("click", togglePlayback);
    dom.btnFirst.addEventListener("click", () => {
      stopPlayback();
      setFrame(0);
    });
    dom.btnLast.addEventListener("click", () => {
      stopPlayback();
      setFrame(state.frames.length - 1);
    });
    dom.btnPrev.addEventListener("click", () => {
      stopPlayback();
      setFrame(state.currentIdx - 1);
    });
    dom.btnNext.addEventListener("click", () => {
      stopPlayback();
      setFrame(state.currentIdx + 1);
    });

    dom.chkLoop.addEventListener("change", () => {
      state.loop = dom.chkLoop.checked;
    });

    // Speed buttons
    document.querySelectorAll(".btn-speed").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sp = parseFloat(btn.dataset.speed || "1");
        if (Number.isFinite(sp)) {
          state.speed = sp;
          document.querySelectorAll(".btn-speed").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
        }
      });
    });

    // Scrubber slider
    dom.frameSlider.addEventListener("input", () => {
      stopPlayback();
      setFrame(parseInt(dom.frameSlider.value, 10));
    });

    // Keyboard shortcuts (replay mode only)
    window.addEventListener("keydown", (e) => {
      if (state.viewMode !== "replay") return;
      const tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : "";
      if (tag === "INPUT" && e.target.type !== "range" && e.target.type !== "checkbox") return;
      if (tag === "TEXTAREA" || tag === "SELECT") return;

      if (e.code === "Space") {
        e.preventDefault();
        togglePlayback();
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        stopPlayback();
        setFrame(state.currentIdx - (e.shiftKey ? 10 : 1));
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        stopPlayback();
        setFrame(state.currentIdx + (e.shiftKey ? 10 : 1));
      } else if (e.code === "Home") {
        e.preventDefault();
        stopPlayback();
        setFrame(0);
      } else if (e.code === "End") {
        e.preventDefault();
        stopPlayback();
        setFrame(state.frames.length - 1);
      }
    });

    bindOrbitControls();
    bindChartScrub(dom.depthChartCanvas, "depth");
    bindChartScrub(dom.rpyChartCanvas, "rpy");

    // Responsive redraw on resize
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => {
        if (state.frames.length) renderAll();
      });
      [
        dom.videoStage,
        dom.sphereBox,
        dom.latencyBox,
        dom.depthChartBox,
        dom.rpyChartBox,
      ].forEach((el) => el && ro.observe(el));
    } else {
      window.addEventListener("resize", () => {
        if (state.frames.length) renderAll();
      });
    }
  }

  // ==================== Boot ====================
  bindEvents();
  loadAllData();
})();
