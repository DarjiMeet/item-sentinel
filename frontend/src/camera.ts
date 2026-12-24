// Cameras on the device running the dashboard. The browser opens the camera and
// streams its frames to the backend, which processes them like any other source.
// The browser shows its own live video; the backend only sends back what to draw over it.
import { useEffect, useState } from "react";
import { socketUrl, type Overlay, type Zoom } from "./api";

export type CameraDevice = { deviceId: string; label: string };

export type UploadState = {
  status: "idle" | "connecting" | "streaming" | "busy" | "ended";
  fps: number;
  /** Round trip of a frame to the backend, in ms (0 = not measured yet). */
  rttMs: number;
};

/** The newest overlay from the backend. Updates arrive for every processed frame, so they
 *  bypass React state: subscribers draw them directly. */
export type OverlayFeed = {
  latest: Overlay | null;
  subscribe: (fn: () => void) => () => void;
};

function overlayFeed(): OverlayFeed & { publish: (o: Overlay | null) => void } {
  const subs = new Set<() => void>();
  const feed = {
    latest: null as Overlay | null,
    subscribe: (fn: () => void) => {
      subs.add(fn);
      return () => void subs.delete(fn);
    },
    publish: (o: Overlay | null) => {
      feed.latest = o;
      subs.forEach((fn) => fn());
    },
  };
  return feed;
}

// Recognition crops each object from the full frame, so more pixels help small or distant
// items; but every frame is JPEG-encoded here and decoded by the backend, which on a
// 4-core PC caps 1080p at ~20 fps where 720p holds 30. "auto" picks by CPU threads.
export type StreamQuality = "auto" | "720" | "1080";
export const autoQuality = (): "720" | "1080" => ((navigator.hardwareConcurrency || 4) >= 8 ? "1080" : "720");

function videoConstraints(q: StreamQuality): MediaTrackConstraints {
  const p = q === "auto" ? autoQuality() : q;
  const [width, height] = p === "1080" ? [1920, 1080] : [1280, 720];
  return { width: { ideal: width }, height: { ideal: height }, frameRate: { ideal: 60 } };
}
// Evidence clips are stored from these frames as they arrive, so this is also clip quality.
const JPEG_QUALITY = 0.8;
// Frames allowed on the way to the backend (sent, not yet acknowledged). Enough to keep a
// slow link busy, few enough that frames never queue up and fall behind (see pacingWindow).
const MIN_IN_FLIGHT = 2;
const MAX_IN_FLIGHT = 6;

/**
 * How many frames to keep in flight: what the link delivers per round trip, plus one.
 * Over a tunnel each frame spends ~100+ ms on the way, so a fixed window of 2 would cap
 * the rate at 2 / RTT while the backend idles. Sizing it from the delivered rate (not the
 * camera's) keeps at most about one frame queued when the link is the bottleneck; when it
 * isn't, the window grows by one per second until the camera's rate is reached.
 */
export function pacingWindow(baseRttMs: number, deliveredFps: number) {
  if (!(baseRttMs > 0)) return MIN_IN_FLIGHT;
  const needed = Math.ceil((baseRttMs * Math.max(deliveredFps, 1)) / 1000) + 1;
  return Math.min(MAX_IN_FLIGHT, Math.max(MIN_IN_FLIGHT, needed));
}

const CAMERA_KEY = "traceguard.camera";
const QUALITY_KEY = "traceguard.streamQuality";
const OWNER_KEY = "traceguard.streamingSession";

export const INSECURE_CONTEXT =
  "Browsers only allow camera access on https:// or http://localhost. Open the dashboard via localhost on this PC, or serve it over HTTPS.";

const store = {
  get(key: string) {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  },
  set(key: string, value: string | null) {
    try {
      if (value === null) localStorage.removeItem(key);
      else localStorage.setItem(key, value);
    } catch {
      /* storage unavailable: preferences just aren't remembered */
    }
  },
};

/** Only the browser that started a camera session streams it; other viewers just watch. */
export const ownsSession = (sid: string) => store.get(OWNER_KEY) === sid;
export const setStreamingSession = (sid: string | null) => store.set(OWNER_KEY, sid);

export const cameraSupported = () => !!navigator.mediaDevices?.getUserMedia;

async function listCameras(): Promise<CameraDevice[]> {
  const all = await navigator.mediaDevices.enumerateDevices();
  return all
    .filter((d) => d.kind === "videoinput")
    .map((d, i) => ({ deviceId: d.deviceId, label: d.label || `Camera ${i + 1}` }));
}

const errorName = (e: unknown) => (e as { name?: string } | null)?.name;

async function openCamera(deviceId: string | null, quality: StreamQuality): Promise<MediaStream> {
  const video = videoConstraints(quality);
  if (deviceId) {
    try {
      return await navigator.mediaDevices.getUserMedia({ video: { ...video, deviceId: { exact: deviceId } } });
    } catch (e) {
      // The remembered camera is gone: fall back to the default one.
      if (!["OverconstrainedError", "NotFoundError"].includes(errorName(e) ?? "")) throw e;
    }
  }
  return navigator.mediaDevices.getUserMedia({ video });
}

function describeError(e: unknown): string {
  switch (errorName(e)) {
    case "NotAllowedError":
      return "Camera access is blocked. Allow it for this site (camera icon in the address bar), then click Retry.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No camera found on this device. Plug one in and it will be picked up automatically.";
    case "NotReadableError":
      return "The camera is in use by another app (Teams, Zoom, Camera…). Close it, then click Retry.";
    default:
      return String(e);
  }
}

const stopTracks = (s: MediaStream) => s.getTracks().forEach((t) => t.stop());

/** Lists this device's cameras (re-listed on plug/unplug) and keeps the chosen one open while enabled. */
export function useBrowserCamera(enabled: boolean) {
  const [devices, setDevices] = useState<CameraDevice[]>([]);
  const [request, setRequest] = useState({
    deviceId: store.get(CAMERA_KEY),
    quality: (store.get(QUALITY_KEY) as StreamQuality | null) ?? "auto",
    attempt: 0,
  });
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [opening, setOpening] = useState(false);

  useEffect(() => {
    if (!enabled) return;
    if (!cameraSupported()) return setError(INSECURE_CONTEXT);
    let live = true;
    let opened: MediaStream | null = null;
    const retry = () => setRequest((r) => ({ ...r, attempt: r.attempt + 1 }));
    setOpening(true);
    setError(null);
    openCamera(request.deviceId, request.quality)
      .then(async (s) => {
        if (!live) return stopTracks(s);
        opened = s;
        setStream(s);
        const id = s.getVideoTracks()[0]?.getSettings().deviceId;
        if (id) store.set(CAMERA_KEY, id);
        const cams = await listCameras(); // names are only visible once permission is granted
        if (live) setDevices(cams);
      })
      .catch((e) => {
        if (!live) return;
        setError(describeError(e));
        listCameras().then((cams) => live && setDevices(cams));
      })
      .finally(() => live && setOpening(false));

    // Plugging a camera in or out: refresh the list, and reopen if we have no working camera.
    const onDeviceChange = () =>
      listCameras().then((cams) => {
        if (!live) return;
        setDevices(cams);
        if (!opened || opened.getVideoTracks()[0]?.readyState === "ended") retry();
      });
    navigator.mediaDevices.addEventListener("devicechange", onDeviceChange);
    return () => {
      live = false;
      navigator.mediaDevices.removeEventListener("devicechange", onDeviceChange);
      if (opened) stopTracks(opened);
      setStream(null);
    };
  }, [enabled, request]);

  useEffect(() => {
    const track = stream?.getVideoTracks()[0];
    if (!track) return;
    const onEnded = () => setError("The camera was disconnected. Plug it back in or pick another one.");
    track.addEventListener("ended", onEnded);
    return () => track.removeEventListener("ended", onEnded);
  }, [stream]);

  const track = stream?.getVideoTracks()[0];
  const settings = track?.getSettings();
  const deviceId = settings?.deviceId ?? "";
  return {
    devices,
    deviceId,
    label: devices.find((d) => d.deviceId === deviceId)?.label ?? track?.label ?? "",
    resolution: settings?.width ? `${settings.width}×${settings.height}` : "",
    size: settings?.width && settings.height ? ([settings.width, settings.height] as [number, number]) : null,
    stream,
    error,
    opening,
    quality: request.quality,
    setQuality: (quality: StreamQuality) => {
      store.set(QUALITY_KEY, quality);
      setRequest((r) => ({ ...r, quality, attempt: r.attempt + 1 }));
    },
    select: (id: string) => setRequest((r) => ({ ...r, deviceId: id, attempt: r.attempt + 1 })),
    retry: () => setRequest((r) => ({ ...r, attempt: r.attempt + 1 })),
  };
}

export type BrowserCamera = ReturnType<typeof useBrowserCamera>;

/** A still of the current preview frame, at the camera's full resolution (the same size the frames are streamed at). */
export function captureStill(video: HTMLVideoElement): string | null {
  if (!video.videoWidth) return null;
  const c = document.createElement("canvas");
  c.width = video.videoWidth;
  c.height = video.videoHeight;
  c.getContext("2d")!.drawImage(video, 0, 0);
  return c.toDataURL("image/jpeg", 0.9);
}

/** Which part of a camera frame to send (source rect) and at what size (w, h). */
export type Crop = { sx: number; sy: number; sw: number; sh: number; w: number; h: number };

/** The zoomed part of a fw x fh camera frame, always sent at the session's zoom size, so the
 *  backend sees the same frame size even if the camera reopens at another resolution. */
export function cropFor(zoom: Zoom | null | undefined, fw: number, fh: number): Crop {
  if (!zoom) return { sx: 0, sy: 0, sw: fw, sh: fh, w: fw, h: fh };
  const [x1, y1, x2, y2] = zoom.box;
  const kx = fw / zoom.frame[0];
  const ky = fh / zoom.frame[1];
  return { sx: x1 * kx, sy: y1 * ky, sw: (x2 - x1) * kx, sh: (y2 - y1) * ky, w: x2 - x1, h: y2 - y1 };
}

type Encoder = (src: CanvasImageSource, c: Crop) => Promise<Blob>;

function jpegEncoder(): Encoder {
  if (typeof OffscreenCanvas !== "undefined") {
    const canvas = new OffscreenCanvas(1, 1);
    const ctx = canvas.getContext("2d")!;
    return (src, c) => {
      if (canvas.width !== c.w || canvas.height !== c.h) [canvas.width, canvas.height] = [c.w, c.h];
      ctx.drawImage(src, c.sx, c.sy, c.sw, c.sh, 0, 0, c.w, c.h);
      return canvas.convertToBlob({ type: "image/jpeg", quality: JPEG_QUALITY });
    };
  }
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d")!;
  return (src, c) => {
    if (canvas.width !== c.w || canvas.height !== c.h) [canvas.width, canvas.height] = [c.w, c.h];
    ctx.drawImage(src, c.sx, c.sy, c.sw, c.sh, 0, 0, c.w, c.h);
    return new Promise((resolve, reject) =>
      canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("JPEG encode failed"))), "image/jpeg", JPEG_QUALITY),
    );
  };
}

/** ready(encoding): whether to take a new frame, given how many are still being encoded. */
type Sink = { ready: (encoding: number) => boolean; send: (jpeg: Blob | ArrayBuffer) => void };

// Parallel encoders: one 1080p JPEG takes ~25-40 ms, so a single encoder caps out
// below a 30 fps camera.
const ENCODERS = Math.max(1, Math.min(3, (navigator.hardwareConcurrency || 4) - 1));

/** Encodes and sends camera frames until the returned function is called. Frames are
 *  skipped, never queued, while every encoder is busy or the sink isn't ready. */
function streamFrames(track: MediaStreamTrack, sink: Sink, zoom: Zoom | null): () => void {
  const Processor = (window as any).MediaStreamTrackProcessor;
  return Processor && typeof Worker !== "undefined" && typeof OffscreenCanvas !== "undefined"
    ? encodeInWorkers(track, sink, Processor, zoom)
    : encodeOnMainThread(track, sink, zoom);
}

/** Chromium: read every camera frame (also in a background tab) and hand it to whichever
 *  encoder worker is free, so reading never waits for encoding. */
function encodeInWorkers(track: MediaStreamTrack, sink: Sink, Processor: any, zoom: Zoom | null): () => void {
  let stopped = false;
  const own = track.clone();
  const reader: ReadableStreamDefaultReader<VideoFrame> = new Processor({ track: own, maxBufferSize: 2 }).readable.getReader();
  const workers = Array.from(
    { length: ENCODERS },
    () => new Worker(new URL("./encoder.worker.ts", import.meta.url), { type: "module" }),
  );
  const idle = [...workers];
  let seq = 0;
  let lastSent = 0;
  for (const w of workers) {
    w.onmessage = (e: MessageEvent<{ seq: number; buf?: ArrayBuffer }>) => {
      idle.push(w);
      // Encoders can finish out of order: never send a frame older than one already sent.
      if (!stopped && e.data.buf && e.data.seq > lastSent) {
        lastSent = e.data.seq;
        sink.send(e.data.buf);
      }
    };
  }
  (async () => {
    while (!stopped) {
      const { value: frame, done } = await reader.read();
      if (done || !frame) break;
      const w = sink.ready(ENCODERS - idle.length) ? idle.pop() : undefined;
      if (!w) {
        frame.close();
        continue;
      }
      const crop = cropFor(zoom, frame.displayWidth, frame.displayHeight);
      w.postMessage({ seq: ++seq, frame, quality: JPEG_QUALITY, crop }, [frame]);
    }
  })().catch(() => {});
  return () => {
    stopped = true;
    reader.cancel().catch(() => {});
    own.stop();
    workers.forEach((w) => w.terminate());
  };
}

/** Other browsers: sample a playing <video> at the camera's frame rate and encode here.
 *  Background tabs may throttle the timer. */
function encodeOnMainThread(track: MediaStreamTrack, sink: Sink, zoom: Zoom | null): () => void {
  let stopped = false;
  const encode = jpegEncoder();
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.srcObject = new MediaStream([track]);
  video.play().catch(() => {});
  const interval = 1000 / (track.getSettings().frameRate || 30);
  let timer: number | undefined;
  const tick = async () => {
    if (stopped) return;
    if (video.videoWidth && sink.ready(0)) {
      const jpeg = await encode(video, cropFor(zoom, video.videoWidth, video.videoHeight)).catch(() => null);
      if (jpeg && !stopped) sink.send(jpeg);
    }
    if (!stopped) timer = window.setTimeout(tick, interval);
  };
  tick();
  return () => {
    stopped = true;
    window.clearTimeout(timer);
    video.pause();
    video.srcObject = null;
  };
}

/** While enabled, streams camera frames (the session's zoomed part of them) to its ingest
 *  socket as JPEG, as fast as the backend acknowledges them, and passes on the overlays it
 *  sends back. */
export function useFrameUploader(sid: string, stream: MediaStream | null, enabled: boolean, zoom: Zoom | null = null) {
  const zoomKey = JSON.stringify(zoom);
  const [state, setState] = useState<UploadState>({ status: "idle", fps: 0, rttMs: 0 });
  const [overlay] = useState(overlayFeed);

  useEffect(() => {
    const track = stream?.getVideoTracks()[0];
    if (!enabled || !track) {
      setState({ status: "idle", fps: 0, rttMs: 0 });
      return;
    }
    let stopped = false;
    let ws: WebSocket | null = null;
    let retry: number | undefined;
    // Pacing (per connection): send times of unacknowledged frames, oldest first.
    let sentAt: number[] = [];
    let acked = 0;
    // The round trip without queueing: drops to any lower sample at once, drifts up 2%/s so a
    // slower route is followed. (A standing queue then can't inflate it quickly.)
    let baseRtt = 0;
    let rtt = 0;
    let delivered = 0; // acknowledged in the current second
    let window_ = MIN_IN_FLIGHT;

    const connect = () => {
      setState((s) => ({ ...s, status: "connecting" }));
      const sock = new WebSocket(socketUrl(`/api/sessions/${sid}/ingest`));
      ws = sock;
      sentAt = [];
      acked = 0;
      sock.onopen = () => setState((s) => ({ ...s, status: "streaming" }));
      sock.onmessage = (e) => {
        const msg = JSON.parse(e.data) as { ack?: number; overlay?: Overlay };
        if (msg.ack !== undefined) {
          const now = performance.now();
          let t = now;
          for (; acked < msg.ack && sentAt.length; acked++, delivered++) t = sentAt.shift()!;
          const sample = now - t;
          rtt = rtt ? rtt * 0.8 + sample * 0.2 : sample;
          if (!baseRtt || sample < baseRtt) baseRtt = sample;
        }
        if (msg.overlay) overlay.publish(msg.overlay);
      };
      sock.onclose = (e) => {
        if (ws === sock) ws = null;
        overlay.publish(null);
        if (stopped) return;
        if (e.code === 1000 || e.code === 4404) return setState({ status: "ended", fps: 0, rttMs: 0 });
        // 4409: another window streams this session; take over if it goes away.
        setState({ status: e.code === 4409 ? "busy" : "connecting", fps: 0, rttMs: 0 });
        retry = window.setTimeout(connect, e.code === 4409 ? 3000 : 1500);
      };
    };
    connect();

    const stopFrames = streamFrames(track, {
      ready: (encoding) =>
        !!ws && ws.readyState === WebSocket.OPEN && sentAt.length + encoding < window_,
      send: (jpeg) => {
        if (ws?.readyState === WebSocket.OPEN) {
          ws.send(jpeg);
          sentAt.push(performance.now());
        }
      },
    }, zoom);
    const meter = window.setInterval(() => {
      const fps = delivered;
      delivered = 0;
      window_ = pacingWindow(baseRtt, fps);
      baseRtt *= 1.02;
      setState((s) => (s.status === "streaming" ? { ...s, fps, rttMs: Math.round(rtt) } : s));
    }, 1000);

    return () => {
      stopped = true;
      stopFrames();
      window.clearTimeout(retry);
      window.clearInterval(meter);
      ws?.close();
      overlay.publish(null);
    };
  }, [sid, stream, enabled, zoomKey]);

  return { ...state, overlay: overlay as OverlayFeed };
}
