// Browser-side hand + pose landmarks for the webcam OVERLAY and the automatic start/stop only
// (2026-12-17). MediaPipe Tasks for JavaScript (HandLandmarker + PoseLandmarker, VIDEO mode),
// loaded from app/static/vendor/mediapipe/ (scripts/fetch_mediapipe_web.sh): no CDN, works
// offline. GPU delegate first, CPU if the GPU one cannot start.
//
// Recognition does NOT use these landmarks: the word is still cut from the 30 fps recording
// and processed on the server by Python MediaPipe Holistic 0.10.21 (what the model was
// trained on).
//
// Output of detect(): {l, r, pose} in the layout of the server overlay / training files:
//   l, r  = 21 [x, y] points of the signer's LEFT / RIGHT hand (image fractions) or null
//   pose  = 12 [x, y] points = MediaPipe pose landmarks 11..22 (shoulders .. thumbs) or null
"use strict";

const BrowserPose = (() => {
  const BASE = "/static/vendor/mediapipe";
  let hand = null, pose = null, lastT = -1;
  // Pose (shoulders, elbows, wrists) only on every `poseEvery`-th frame: arms move far slower
  // than fingers, and hand + pose on every frame cost ~2x (measured on the laptop's Intel GPU:
  // hand ~21 ms, pose ~26 ms per frame). In between, the last pose is kept.
  let poseEvery = 3, frameNo = 0, lastPose = null;
  const info = { ready: false, delegate: null, error: null, ms: 0,      // ms: last detect() time
                 renderer: "", tooSlow: false };
  // speed check on frames 31-60: the GPU needs ~25 frames to reach full speed (measured:
  // ~60-100 ms at first, then 25-35 ms). A median above SLOW_MS (software WebGL: ~2,600 ms,
  // CPU delegate on this laptop: 120-230 ms) means the page would stutter -> server overlay.
  const SLOW_MS = 80, WARMUP = 30, CHECK = 30;
  const times = [];                // detect times of the first WARMUP + CHECK frames (also for tests)
  info.times = times;

  /** The WebGL renderer name: a software one (SwiftShader, llvmpipe) makes the GPU delegate
   *  far slower than the CPU one (seconds per frame), so it is skipped then. */
  function glRenderer() {
    try {
      const gl = document.createElement("canvas").getContext("webgl2");
      if (!gl) return "none";
      const ext = gl.getExtension("WEBGL_debug_renderer_info");
      return ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : String(gl.getParameter(gl.RENDERER));
    } catch (e) { return "none"; }
  }

  async function create(vision, delegate) {
    const common = { runningMode: "VIDEO" };
    const h = await vision.HandLandmarker.createFromOptions(vision.fileset, {
      ...common, numHands: 2,
      minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
      baseOptions: { modelAssetPath: `${BASE}/hand_landmarker.task`, delegate } });
    const p = await vision.PoseLandmarker.createFromOptions(vision.fileset, {
      ...common, numPoses: 1,
      baseOptions: { modelAssetPath: `${BASE}/pose_landmarker_lite.task`, delegate } });
    return [h, p];
  }

  /** Load the bundle, wasm and models (once). Resolves to true if the browser can track. */
  let loading = null;
  function init(opts = {}) {
    poseEvery = Math.max(1, Math.round(opts.poseEvery || poseEvery));
    if (loading) return loading;
    loading = (async () => {
      try {
        const mod = await import(`${BASE}/vision_bundle.mjs`);
        const vision = { HandLandmarker: mod.HandLandmarker, PoseLandmarker: mod.PoseLandmarker,
                         fileset: { wasmLoaderPath: `${BASE}/wasm/vision_wasm_internal.js`,
                                    wasmBinaryPath: `${BASE}/wasm/vision_wasm_internal.wasm` } };
        info.renderer = glRenderer();
        const software = /swiftshader|llvmpipe|software|^none$/i.test(info.renderer);
        for (const delegate of software ? ["CPU"] : ["GPU", "CPU"]) {
          try {
            [hand, pose] = await create(vision, delegate);
            info.delegate = delegate;
            break;
          } catch (e) {
            console.warn(`MediaPipe (browser) ${delegate} delegate failed`, e);
            info.error = String(e && e.message || e);
          }
        }
        info.ready = !!(hand && pose);
        if (info.ready) {
          // warm-up on a blank image: the first GPU detection compiles shaders (2-3 s); do it
          // now ("Loading hand tracking…") instead of freezing the first camera frame
          const c = document.createElement("canvas"); c.width = 640; c.height = 480;
          c.getContext("2d").fillRect(0, 0, 640, 480);
          const t0 = performance.now();
          hand.detectForVideo(c, t0); pose.detectForVideo(c, t0);
          info.warmupMs = Math.round(performance.now() - t0);
        }
      } catch (e) {
        console.warn("MediaPipe (browser) could not be loaded", e);
        info.error = String(e && e.message || e);
        info.ready = false;
      }
      return info.ready;
    })();
    return loading;
  }

  const xy = lm => [Math.round(lm.x * 1000) / 1000, Math.round(lm.y * 1000) / 1000];
  const dist2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;

  /** Put each detected hand on the signer's own side: nearest pose wrist (like Holistic,
   *  which crops the hands from the body), or the handedness label when there is no body.
   *  The label refers to the signer's hands for an un-mirrored camera image. */
  function assignHands(hands, labels, poseXY) {
    const out = { l: null, r: null };
    if (!hands.length) return out;
    if (poseXY) {
      const lw = poseXY[4], rw = poseXY[5];                 // pose 15 / 16 = left / right wrist
      const cost = hands.map(h => [dist2(h[0], lw), dist2(h[0], rw)]);
      if (hands.length === 1) {
        out[cost[0][0] <= cost[0][1] ? "l" : "r"] = hands[0];
      } else {                                            // two hands: cheaper of the 2 pairings
        const keep = cost[0][0] + cost[1][1] <= cost[0][1] + cost[1][0];
        out.l = keep ? hands[0] : hands[1];
        out.r = keep ? hands[1] : hands[0];
      }
      return out;
    }
    hands.forEach((h, i) => {
      const side = labels[i] === "Left" ? "l" : "r";
      if (!out[side]) out[side] = h; else out[side === "l" ? "r" : "l"] = h;
    });
    return out;
  }

  /** Landmarks of the current video frame, or null if the frame was already processed. */
  function detect(video) {
    if (!info.ready || video.readyState < 2) return null;
    const t = video.currentTime;
    if (t === lastT) return null;                       // same camera frame as last time
    lastT = t;
    const now = performance.now();
    const hr = hand.detectForVideo(video, now);
    if (frameNo++ % poseEvery === 0 || !lastPose) {
      const pr = pose.detectForVideo(video, now);
      lastPose = { xy: pr.landmarks && pr.landmarks.length ? pr.landmarks[0].slice(11, 23).map(xy) : null };
    }
    const poseXY = lastPose.xy;
    const hands = (hr.landmarks || []).map(h => h.map(xy));
    const labels = (hr.handedness || []).map(c => c && c[0] ? c[0].categoryName : "");
    info.ms = performance.now() - now;                  // camera frame -> landmarks (the lag)
    if (times.length < WARMUP + CHECK) {
      times.push(Math.round(info.ms));
      if (times.length === WARMUP + CHECK) {
        const t = times.slice(WARMUP).sort((a, b) => a - b);
        info.tooSlow = t[CHECK >> 1] > SLOW_MS;
      }
    }
    return { ...assignHands(hands, labels, poseXY), pose: poseXY, t: now };
  }

  return { init, detect, info, assignHands };
})();
window.BrowserPose = BrowserPose;
