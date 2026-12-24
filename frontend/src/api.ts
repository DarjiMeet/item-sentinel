export type ProductImage = {
  id: string;
  product_id: string;
  /** camera: taught from the live view (same camera, distance and lighting as monitoring). */
  status: "processing" | "ok" | "manual" | "camera" | "needs_crop";
  status_reason: string | null;
  crop_path: string | null;
  box: number[] | null;
};

export type Product = {
  id: string;
  name: string;
  category: string;
  embedding_version: string | null;
  /** Detector labels learned by teaching, e.g. ["book"] for a remote the detector calls a book. */
  labels?: string[] | null;
  images: ProductImage[];
};

export type Health = {
  ok: boolean;
  camera_available: boolean;
  frozen: boolean;
  shifted: boolean;
  ended: boolean;
  capture_fps: number;
  inference_fps: number;
  frame_age_s: number;
  dropped_frames: number;
  inference_latency_ms: number;
  reconnects: number;
  device: string;
  notes: string[];
};

export type InstanceView = {
  instance_id: string;
  product_id: string;
  lifecycle: string;
  visibility: string;
  monitored?: boolean;
  measured: boolean;
  last_measured_t: number | null;
  uncertainty_px: number;
  tracker_id: number | null;
  tracker_history: number[];
  incident: { reason: string; opened_at: number; event_id: string | null; nearby_person: string | null } | null;
};

export type TrackView = {
  tracker_id: number;
  box: number[];
  category: string;
  product_id: string | null;
  ambiguous: string | null;
  in_area: boolean;
  last_match: {
    status: "accepted" | "unknown" | "ambiguous" | "low_quality";
    product_id: string | null;
    similarity: number;
    /** The closest product, accepted or not. */
    candidate_id?: string | null;
    /** Turned down only because the detector's label doesn't fit that product. */
    wrong_label?: boolean;
  } | null;
};

/** Images that count as usable references. */
export const isUsable = (i: ProductImage) => i.status === "ok" || i.status === "manual" || i.status === "camera";

export type Snapshot = {
  session_id: string;
  phase: string;
  t: number;
  armed: boolean;
  suspended: boolean;
  instances: InstanceView[];
  tracks: TrackView[];
  health: Health;
};

export type TimelineEntry = { t: number; what: string };

export type EventRecord = {
  id: string;
  session_id: string;
  instance_id: string;
  product_id: string;
  product_name?: string;
  type: "POSSIBLE_REMOVAL" | "MOVED_WITHIN_AREA" | "VISIBILITY_LOST" | "NEEDS_REVIEW";
  status: "open" | "returned" | "closed";
  created_at: string;
  /** When the alert was raised (stream seconds). */
  t_stream: number;
  /** When it happened: the item last seen in place, or first moved. */
  t_incident: number | null;
  reasons: string[];
  timeline: TimelineEntry[];
  nearby_person: string | null;
  clip_status: string;
  /** Where in the clip t_incident is (seconds). */
  clip_moment_s: number | null;
  review: "reviewed" | "false_alert" | null;
  review_note: string | null;
};

/** What to draw over the live video for one processed frame, in that frame's pixels
 *  (sent on the ingest socket to the browser streaming the camera). */
export type Overlay = {
  t: number;
  width: number;
  height: number;
  /** The monitored area. */
  region: number[][];
  /** In drawing order; labels in priority order (required ones always shown). */
  items: (
    | { kind: "path"; points: number[][]; color: string }
    | { kind: "box"; box: number[]; color: string; bold: boolean; dashed: boolean }
    | { kind: "label"; box: number[]; text: string; color: string; required: boolean }
  )[];
};

/** suggestions: everyday object words; open_vocabulary: whether any description can be detected. */
export type Meta = { suggestions: string[]; open_vocabulary: boolean; note: string };

/** Session source for a camera on this device, streamed to the backend by the browser. */
export const BROWSER_SOURCE = "browser";

/** The part of the view a session works on (the marked region plus a margin), in pixels of
 *  the full view `frame`. Detection, previews and clips all use this zoomed frame. */
export type Zoom = { box: [number, number, number, number]; frame: [number, number] };

/** Space kept around the marked region, as a fraction of its size, so people approaching are seen. */
export const ZOOM_MARGIN = 0.15;

export function zoomAround(polygon: number[][], frame: [number, number]): Zoom {
  const xs = polygon.map((p) => p[0]);
  const ys = polygon.map((p) => p[1]);
  const [x1, x2, y1, y2] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const mx = (x2 - x1) * ZOOM_MARGIN;
  const my = (y2 - y1) * ZOOM_MARGIN;
  return {
    box: [Math.max(0, x1 - mx), Math.max(0, y1 - my), Math.min(frame[0], x2 + mx), Math.min(frame[1], y2 + my)].map(Math.round) as Zoom["box"],
    frame,
  };
}

/** "Water bottle #2" when a product has several copies in view (mirrors the backend). */
export function instanceLabel(name: string, instanceId: string, copies: number) {
  const n = instanceId.split("-inst-").pop()?.replace(/^0+/, "");
  return copies > 1 && n && /^\d+$/.test(n) ? `${name} #${n}` : name;
}

export type SessionInfo = { id: string; source: string; status: string; zoom?: Zoom | null };

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    let detail = r.statusText;
    try {
      detail = (await r.json()).detail ?? detail;
    } catch {
      /* not JSON */
    }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return r.json();
}

const json = (body: unknown): RequestInit => ({
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  meta: () => req<Meta>("/api/meta"),
  products: () => req<Product[]>("/api/products"),
  createProduct: (form: FormData) => req<Product>("/api/products", { method: "POST", body: form }),
  addImages: (pid: string, form: FormData) => req<Product>(`/api/products/${pid}/images`, { method: "POST", body: form }),
  deleteProduct: (pid: string) => req(`/api/products/${pid}`, { method: "DELETE" }),
  deleteImage: (pid: string, img: string) => req<Product>(`/api/products/${pid}/images/${img}`, { method: "DELETE" }),
  setCrop: (pid: string, img: string, box: number[]) =>
    req<Product>(`/api/products/${pid}/images/${img}/crop`, { method: "PUT", ...json({ box }) }),
  imageUrl: (pid: string, img: string, kind: "original" | "crop") => `/api/products/${pid}/images/${img}/${kind}`,

  videos: () => req<{ name: string; path: string }[]>("/api/videos"),
  uploadVideo: (form: FormData) => req<{ name: string; path: string }>("/api/videos", { method: "POST", body: form }),
  snapshotUrl: (source: string) => `/api/sources/snapshot?source=${encodeURIComponent(source)}&_=${Date.now()}`,

  active: () => req<{ session_id: string | null; phase: string | null }>("/api/sessions/active"),
  session: (sid: string) => req<SessionInfo>(`/api/sessions/${sid}`),
  createSession: (source: string, polygon: number[][] | null, zoom: Zoom | null = null) =>
    req<SessionInfo>("/api/sessions", { method: "POST", ...json({ source, polygon, zoom, realtime: true }) }),
  arm: (sid: string) => req(`/api/sessions/${sid}/arm`, { method: "POST" }),
  stop: (sid: string) => req(`/api/sessions/${sid}/stop`, { method: "POST" }),
  sessionEvents: (sid: string) => req<EventRecord[]>(`/api/sessions/${sid}/events`),
  teach: (sid: string, trackerId: number, productId: string) =>
    req<Product>(`/api/sessions/${sid}/teach`, { method: "POST", ...json({ tracker_id: trackerId, product_id: productId }) }),
  /** Adds a new catalog product with this live view as its first reference. */
  teachNew: (sid: string, trackerId: number, name: string, category: string) =>
    req<Product>(`/api/sessions/${sid}/teach`, {
      method: "POST",
      ...json({ tracker_id: trackerId, new_product: { name, category } }),
    }),
  trackCropUrl: (sid: string, trackerId: number, t: number) => `/api/sessions/${sid}/tracks/${trackerId}/crop?t=${t}`,
  /** names=false: without labels (product names and the like); boxes and the region stay. */
  previewUrl: (sid: string, names = true) => `/api/sessions/${sid}/preview${names ? "" : "?names=false"}`,

  events: () => req<EventRecord[]>("/api/events"),
  event: (eid: string) => req<EventRecord>(`/api/events/${encodeURIComponent(eid)}`),
  review: (eid: string, review: EventRecord["review"], note?: string) =>
    req<EventRecord>(`/api/events/${encodeURIComponent(eid)}`, { method: "PATCH", ...json({ review, note }) }),
  clipUrl: (eid: string) => `/api/events/${encodeURIComponent(eid)}/clip`,
  thumbUrl: (eid: string) => `/api/events/${encodeURIComponent(eid)}/thumbnail`,
};

export const socketUrl = (path: string) => `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${path}`;

export function sessionSocket(sid: string, onMessage: (m: any) => void): () => void {
  let ws: WebSocket | null = null;
  let closed = false;
  let retry: number | undefined;
  const connect = () => {
    ws = new WebSocket(socketUrl(`/api/sessions/${sid}/updates`));
    ws.onmessage = (e) => onMessage(JSON.parse(e.data));
    ws.onclose = () => {
      if (!closed) retry = window.setTimeout(connect, 1500);
    };
  };
  connect();
  return () => {
    closed = true;
    window.clearTimeout(retry);
    ws?.close();
  };
}

export const EVENT_LABELS: Record<EventRecord["type"], string> = {
  POSSIBLE_REMOVAL: "Possible removal",
  MOVED_WITHIN_AREA: "Moved within area",
  VISIBILITY_LOST: "Unresolved / visibility lost",
  NEEDS_REVIEW: "Needs review",
};

export const LIFECYCLE_LABELS: Record<string, string> = {
  NOT_SEEN: "Not seen",
  CANDIDATE: "Confirming",
  PRESENT: "Present",
  MOVING: "Moving",
  PENDING_VERIFICATION: "Hidden – verifying",
  POSSIBLE_REMOVAL: "Possible removal",
  RETURNED: "Returned",
  UNRESOLVED: "Unresolved",
};
