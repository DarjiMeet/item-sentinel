// The live camera as this browser sees it, with the backend's detections drawn over it.
// The video plays at the camera's own frame rate whatever the processing rate; only the
// small overlay comes from the backend.
import { useEffect, useRef, type CSSProperties } from "react";
import type { Overlay, Zoom } from "../api";
import type { OverlayFeed } from "../camera";

// Hide boxes the backend has stopped refreshing instead of freezing them on the video.
const STALE_MS = 1000;
const REGION_COLOR = "#00c8c8";
const FONT = '600 {px}px Inter, "Segoe UI", system-ui, sans-serif';

export function LiveView({
  stream,
  feed,
  zoom,
  showNames = true,
}: {
  stream: MediaStream;
  feed: OverlayFeed;
  zoom?: Zoom | null;
  /** Labels (product names and the like) on the boxes. */
  showNames?: boolean;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const names = useRef(showNames);
  names.current = showNames;

  useEffect(() => {
    const video = videoRef.current!;
    video.srcObject = stream;
    video.play().catch(() => {});
    return () => {
      video.srcObject = null;
    };
  }, [stream]);

  useEffect(() => {
    const canvas = canvasRef.current!;
    let frame = 0;
    let stale: number | undefined;
    const redraw = () => {
      if (!frame) frame = requestAnimationFrame(() => {
        frame = 0;
        draw(canvas, feed.latest, names.current);
      });
    };
    const unsubscribe = feed.subscribe(() => {
      redraw();
      window.clearTimeout(stale);
      stale = window.setTimeout(() => draw(canvas, null), STALE_MS);
    });
    const resize = new ResizeObserver(redraw);
    resize.observe(canvas);
    return () => {
      unsubscribe();
      resize.disconnect();
      cancelAnimationFrame(frame);
      window.clearTimeout(stale);
    };
  }, [feed]);

  // Toggling names applies at once, not only with the next detections.
  useEffect(() => draw(canvasRef.current!, feed.latest, showNames), [showNames]);

  const [box, video] = zoom ? zoomStyles(zoom) : [undefined, undefined];
  return (
    <div className={zoom ? "live-view zoomed" : "live-view"} style={box}>
      <video ref={videoRef} autoPlay muted playsInline style={video} />
      <canvas ref={canvasRef} />
    </div>
  );
}

/** Shows only the zoomed part of the video: the box takes the zoom's shape (at most 70% of
 *  the window high), and the video is scaled and shifted so that part fills it. */
function zoomStyles({ box: [x1, y1, x2, y2], frame: [fw, fh] }: Zoom): [CSSProperties, CSSProperties] {
  const zw = x2 - x1;
  const zh = y2 - y1;
  const pct = (v: number) => `${v * 100}%`;
  return [
    { aspectRatio: `${zw} / ${zh}`, width: `min(100%, calc(70vh * ${zw / zh}))` },
    { width: pct(fw / zw), height: pct(fh / zh), left: pct(-x1 / zw), top: pct(-y1 / zh) },
  ];
}

function draw(canvas: HTMLCanvasElement, o: Overlay | null, names = true) {
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth;
  const cssH = canvas.clientHeight;
  const w = Math.round(cssW * dpr);
  const h = Math.round(cssH * dpr);
  if (canvas.width !== w || canvas.height !== h) [canvas.width, canvas.height] = [w, h];
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, w, h);
  if (!o || !w || !h) return;

  // Same fit as the video's object-fit: contain.
  const k = Math.min(w / o.width, h / o.height);
  const ox = (w - o.width * k) / 2;
  const oy = (h - o.height * k) / 2;
  const X = (x: number) => ox + x * k;
  const Y = (y: number) => oy + y * k;
  const line = (cssW < 700 ? 1.5 : 2) * dpr;

  ctx.lineJoin = "round";
  ctx.lineWidth = line;
  ctx.strokeStyle = REGION_COLOR;
  ctx.beginPath();
  o.region.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
  ctx.closePath();
  ctx.stroke();

  const labels = new Labels(ctx, dpr, cssW, ox, oy, o.width * k, o.height * k);
  for (const it of o.items) {
    if (it.kind === "path") {
      ctx.lineWidth = line;
      ctx.strokeStyle = it.color;
      ctx.setLineDash([]);
      ctx.beginPath();
      it.points.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
      ctx.stroke();
    } else if (it.kind === "box") {
      const [x1, y1, x2, y2] = it.box;
      ctx.lineWidth = line + (it.bold ? dpr : 0);
      ctx.strokeStyle = it.color;
      ctx.setLineDash(it.dashed ? [8 * dpr, 6 * dpr] : []);
      ctx.strokeRect(X(x1), Y(y1), (x2 - x1) * k, (y2 - y1) * k);
    } else if (names) {
      const [x1, y1, , y2] = it.box;
      labels.add(X(x1), Y(y1), Y(y2), it.text, it.color, it.required);
    }
  }
  ctx.setLineDash([]);
}

/** Label chips placed where they don't cover one already drawn: above the box, else inside
 *  its top, else below it. Optional labels that don't fit anywhere are dropped. */
class Labels {
  private placed: [number, number, number, number][] = [];
  private px: number;
  private pad: number;

  constructor(
    private ctx: CanvasRenderingContext2D,
    dpr: number,
    cssW: number,
    private left: number,
    private top: number,
    private width: number,
    private height: number,
  ) {
    this.px = Math.round(Math.min(14, Math.max(11, cssW / 70)) * dpr);
    this.pad = Math.round(this.px * 0.35);
    ctx.font = FONT.replace("{px}", String(this.px));
    ctx.textBaseline = "middle";
  }

  add(x: number, boxTop: number, boxBottom: number, text: string, color: string, required: boolean) {
    const { ctx, pad } = this;
    const cw = ctx.measureText(text).width + 2 * pad;
    const ch = this.px + 2 * pad;
    const cx = Math.min(Math.max(this.left, x), Math.max(this.left, this.left + this.width - cw));
    let spot: [number, number, number, number] | null = null;
    for (const y of [boxTop - ch, boxTop, boxBottom]) {
      const cy = Math.min(Math.max(this.top, y), Math.max(this.top, this.top + this.height - ch));
      const r: [number, number, number, number] = [cx, cy, cx + cw, cy + ch];
      spot = r;
      if (!this.placed.some((p) => r[0] < p[2] && p[0] < r[2] && r[1] < p[3] && p[1] < r[3])) break;
      if (y === boxBottom && !required) return; // crowded: keep the box, drop the label
    }
    const [l, t] = spot!;
    this.placed.push(spot!);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(l, t, cw, ch, Math.round(pad * 0.8));
    ctx.fill();
    ctx.fillStyle = ink(color);
    ctx.fillText(text, l + pad, t + ch / 2 + 0.5);
  }
}

/** Black or white text, whichever reads better on the chip color. */
function ink(hex: string) {
  const n = parseInt(hex.slice(1), 16);
  const lum = 0.299 * (n >> 16) + 0.587 * ((n >> 8) & 255) + 0.114 * (n & 255);
  return lum > 140 ? "#000" : "#fff";
}
