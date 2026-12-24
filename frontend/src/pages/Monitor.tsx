import { useEffect, useMemo, useRef, useState, type RefObject } from "react";
import {
  api,
  BROWSER_SOURCE,
  isUsable,
  instanceLabel,
  zoomAround,
  EVENT_LABELS,
  LIFECYCLE_LABELS,
  sessionSocket,
  type EventRecord,
  type Product,
  type SessionInfo,
  type Snapshot,
  type TrackView,
  type Zoom,
} from "../api";
import {
  autoQuality,
  cameraSupported,
  captureStill,
  ownsSession,
  setStreamingSession,
  useBrowserCamera,
  useFrameUploader,
  type BrowserCamera,
  type StreamQuality,
  type UploadState,
} from "../camera";
import { LiveView } from "../components/LiveView";
import { RegionPicker } from "../components/RegionPicker";
import { enableAlerts, raiseAlert } from "../alerts";
import {
  Callout,
  EmptyState,
  EVENT_ICONS,
  EVENT_TONES,
  Icon,
  LIFECYCLE_TONES,
  PageHeader,
  Pill,
  ReviewPill,
  type IconName,
  type Tone,
} from "../components/ui";

type Props = { onOpenEvent: (id: string) => void; onGoToProducts: () => void };

export default function Monitor({ onOpenEvent, onGoToProducts }: Props) {
  const [session, setSession] = useState<SessionInfo | null>(null);
  const [loading, setLoading] = useState(true);
  const [wantsCamera, setWantsCamera] = useState(false);
  const [finished, setFinished] = useState(false);

  useEffect(() => {
    api
      .active()
      .then((a) => (a.session_id ? api.session(a.session_id).then(setSession) : undefined))
      .finally(() => setLoading(false));
  }, []);

  // The browser camera stays open from setup into the live session it streams.
  const streams = !!session && session.source === BROWSER_SOURCE && ownsSession(session.id) && !finished;
  const camera = useBrowserCamera(session ? streams : wantsCamera);

  if (loading)
    return (
      <div className="loading">
        <span className="spinner" /> Loading…
      </div>
    );
  return session ? (
    <LiveSession
      session={session}
      camera={camera}
      streams={streams}
      onOpenEvent={onOpenEvent}
      onFinished={() => setFinished(true)}
      onEnded={() => {
        setStreamingSession(null);
        setWantsCamera(false);
        setFinished(false);
        setSession(null);
      }}
    />
  ) : (
    <Setup
      camera={camera}
      onWantsCamera={setWantsCamera}
      onStarted={(s) => {
        setFinished(false);
        setSession(s);
      }}
      onGoToProducts={onGoToProducts}
    />
  );
}

type SourceKind = "webcam" | "rtsp" | "video";

const SOURCES: { kind: SourceKind; label: string; hint: string; icon: IconName }[] = [
  { kind: "video", label: "Recorded video", hint: "Replay an uploaded file", icon: "film" },
  { kind: "webcam", label: "Webcam", hint: "A camera on this device", icon: "webcam" },
  { kind: "rtsp", label: "RTSP stream", hint: "Network IP camera", icon: "radio" },
];

function CameraPreview({ camera, videoRef }: { camera: BrowserCamera; videoRef: RefObject<HTMLVideoElement> }) {
  useEffect(() => {
    if (videoRef.current) videoRef.current.srcObject = camera.stream;
  }, [camera.stream]);
  return (
    <div className="cam-preview">
      <video ref={videoRef} autoPlay muted playsInline />
      {!camera.stream && (
        <div className="cam-empty">
          {camera.opening ? <span className="spinner" /> : <Icon name="webcam" size={26} />}
          <span>{camera.opening ? "Opening camera…" : "No camera open"}</span>
        </div>
      )}
      {camera.stream && camera.resolution && <span className="overlay-chip mono cam-res">{camera.resolution}</span>}
    </div>
  );
}

function StepHead(p: { n: number; title: string; desc: string; done?: boolean; optional?: boolean }) {
  return (
    <header className="step-head">
      <span className={`step-num ${p.done ? "done" : ""}`}>{p.done ? <Icon name="check" size={14} /> : p.n}</span>
      <div>
        <h3>
          {p.title}
          {p.optional && <span className="optional">Optional</span>}
        </h3>
        <p>{p.desc}</p>
      </div>
    </header>
  );
}

function Setup(props: {
  camera: BrowserCamera;
  onWantsCamera: (on: boolean) => void;
  onStarted: (s: SessionInfo) => void;
  onGoToProducts: () => void;
}) {
  const { camera, onGoToProducts } = props;
  const [kind, setKind] = useState<SourceKind>("video");
  const previewRef = useRef<HTMLVideoElement>(null);
  const [rtsp, setRtsp] = useState("");
  const [videos, setVideos] = useState<{ name: string; path: string }[]>([]);
  const [video, setVideo] = useState("");
  const [snapshot, setSnapshot] = useState<string | null>(null);
  const [snapSize, setSnapSize] = useState<[number, number] | null>(null);
  const [polygon, setPolygon] = useState<[number, number][]>([]);
  const [zoomOn, setZoomOn] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [products, setProducts] = useState<Product[]>([]);

  const loadVideos = () =>
    api.videos().then((v) => {
      setVideos(v);
      if (!video && v.length) setVideo(v[v.length - 1].path);
    });
  useEffect(() => {
    loadVideos();
    api.products().then(setProducts);
  }, []);

  useEffect(() => props.onWantsCamera(kind === "webcam"), [kind]);

  const source = kind === "webcam" ? (camera.stream ? BROWSER_SOURCE : "") : kind === "rtsp" ? rtsp : video;
  const usable = products.filter((p) => p.images.some(isUsable));
  const hasRegion = polygon.length >= 3;
  const zoom = hasRegion && zoomOn && snapSize ? zoomAround(polygon, snapSize) : null;

  const upload = async (f: File) => {
    const form = new FormData();
    form.append("file", f);
    setUploading(true);
    setError(null);
    try {
      const v = await api.uploadVideo(form);
      await loadVideos();
      setVideo(v.path);
    } catch (e) {
      setError(String(e));
    } finally {
      setUploading(false);
    }
  };

  const start = async () => {
    enableAlerts();
    setError(null);
    setBusy(true);
    try {
      // The region was drawn on the snapshot; the camera may have reopened at another resolution since.
      const [kx, ky] =
        kind === "webcam" && snapSize && camera.size ? [camera.size[0] / snapSize[0], camera.size[1] / snapSize[1]] : [1, 1];
      const region = hasRegion ? polygon.map(([x, y]) => [x * kx, y * ky]) : null;
      const z: Zoom | null = zoom && region ? zoomAround(region, [snapSize![0] * kx, snapSize![1] * ky].map(Math.round) as [number, number]) : null;
      const s = await api.createSession(source, region, z);
      if (s.source === BROWSER_SOURCE) setStreamingSession(s.id);
      props.onStarted(s);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const sourceDetail =
    kind === "video"
      ? videos.find((v) => v.path === video)?.name ?? "No video selected"
      : kind === "webcam"
        ? camera.stream
          ? camera.label || "Camera"
          : "No camera open"
        : rtsp || "No URL entered";

  return (
    <>
      <PageHeader title="Start monitoring" subtitle="Pick a video source, optionally outline the table, then start a session." />
      <div className="setup-grid">
        <div className="stack">
          <section className="card step">
            <StepHead n={1} done={!!source} title="Video source" desc="Where the frames come from." />
            <div className="step-body">
              <div className="choice-grid" role="radiogroup" aria-label="Video source">
                {SOURCES.map((s) => (
                  <button
                    key={s.kind}
                    type="button"
                    role="radio"
                    aria-checked={kind === s.kind}
                    className={`choice ${kind === s.kind ? "selected" : ""}`}
                    onClick={() => setKind(s.kind)}
                  >
                    <span className="choice-icon">
                      <Icon name={s.icon} />
                    </span>
                    <span className="choice-label">{s.label}</span>
                    <span className="choice-hint">{s.hint}</span>
                  </button>
                ))}
              </div>

              {kind === "video" && (
                <div className="field-row">
                  <label className="field grow">
                    <span className="field-label">Video file</span>
                    <select value={video} onChange={(e) => setVideo(e.target.value)} disabled={!videos.length}>
                      {videos.length === 0 && <option value="">No videos uploaded yet</option>}
                      {videos.map((v) => (
                        <option key={v.path} value={v.path}>
                          {v.name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className={`btn ${uploading ? "is-busy" : ""}`}>
                    {uploading ? <span className="spinner sm" /> : <Icon name="upload" size={16} />}
                    {uploading ? "Uploading…" : "Upload video"}
                    <input
                      type="file"
                      accept="video/*"
                      hidden
                      disabled={uploading}
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        e.target.value = "";
                        if (f) upload(f);
                      }}
                    />
                  </label>
                </div>
              )}
              {kind === "webcam" && (
                <>
                  <div className="field-row">
                    <label className="field grow">
                      <span className="field-label">Camera on this device</span>
                      <select
                        value={camera.deviceId}
                        onChange={(e) => camera.select(e.target.value)}
                        disabled={!camera.devices.length}
                      >
                        {camera.devices.length === 0 && (
                          <option value="">{camera.opening ? "Looking for cameras…" : "No cameras found"}</option>
                        )}
                        {camera.devices.map((d) => (
                          <option key={d.deviceId} value={d.deviceId}>
                            {d.label}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="field">
                      <span className="field-label">Stream quality</span>
                      <select value={camera.quality} onChange={(e) => camera.setQuality(e.target.value as StreamQuality)}>
                        <option value="auto">Auto ({autoQuality()}p on this PC)</option>
                        <option value="720">720p · smoothest</option>
                        <option value="1080">1080p · most detail</option>
                      </select>
                    </label>
                  </div>
                  {camera.error && (
                    <div className="field-gap">
                      <Callout tone="warn">
                        {camera.error}{" "}
                        {cameraSupported() && (
                          <button className="link" onClick={camera.retry}>
                            Retry
                          </button>
                        )}
                      </Callout>
                    </div>
                  )}
                  <CameraPreview camera={camera} videoRef={previewRef} />
                  <p className="field-hint below">
                    The browser streams this camera to the backend for processing, so keep this tab open while monitoring.
                  </p>
                </>
              )}
              {kind === "rtsp" && (
                <label className="field">
                  <span className="field-label">Stream URL</span>
                  <input value={rtsp} onChange={(e) => setRtsp(e.target.value)} placeholder="rtsp://user:pass@192.168.1.20:554/stream" />
                </label>
              )}
            </div>
          </section>

          <section className="card step">
            <StepHead
              n={2}
              done={hasRegion}
              optional
              title="Table region"
              desc="Click points around the table on a snapshot. Without a region, the whole camera view (minus a thin border) is monitored."
            />
            <div className="step-body">
              <div className="toolbar">
                <button
                  className="btn"
                  disabled={!source}
                  onClick={() => {
                    const v = previewRef.current;
                    const still = kind === "webcam" ? v && captureStill(v) : api.snapshotUrl(source);
                    if (!still) return;
                    setPolygon([]);
                    setSnapSize(kind === "webcam" && v ? [v.videoWidth, v.videoHeight] : null);
                    setSnapshot(still);
                  }}
                >
                  <Icon name="camera" size={16} />
                  {snapshot ? "Retake snapshot" : "Grab snapshot"}
                </button>
                <button className="btn btn-ghost" disabled={!polygon.length} onClick={() => setPolygon([])}>
                  <Icon name="refresh" size={16} />
                  Clear region
                </button>
                <label className="check" title="Stream, show and detect on the region (plus a margin) only">
                  <input type="checkbox" checked={zoomOn} onChange={(e) => setZoomOn(e.target.checked)} />
                  Zoom to region
                </label>
                <span className="spacer" />
                {polygon.length === 0 ? (
                  <Pill>Whole view</Pill>
                ) : hasRegion ? (
                  <Pill tone="accent">{polygon.length}-point region</Pill>
                ) : (
                  <Pill tone="warn">{polygon.length} point{polygon.length > 1 ? "s" : ""} · need 3+</Pill>
                )}
              </div>
              {snapshot ? (
                <div className="canvas">
                  <RegionPicker
                    src={snapshot}
                    mode="polygon"
                    value={polygon}
                    onChange={(p) => setPolygon(p as [number, number][])}
                    onSize={(size) => kind !== "webcam" && setSnapSize(size)}
                    frame={zoom?.box}
                  />
                </div>
              ) : (
                <div className="canvas-empty">
                  <Icon name="region" size={26} />
                  <strong>No snapshot yet</strong>
                  <span>{source ? "Grab a snapshot from the selected source, then click around the table." : "Choose a video source first."}</span>
                </div>
              )}
            </div>
          </section>
        </div>

        <aside className="card summary">
          <h3 className="card-title">Session summary</h3>
          <dl className="summary-list">
            <div>
              <dt>Source</dt>
              <dd>
                <span>{SOURCES.find((s) => s.kind === kind)!.label}</span>
                <small className={source ? "" : "warn-text"}>{sourceDetail}</small>
              </dd>
            </div>
            <div>
              <dt>Monitored area</dt>
              <dd>
                <span>{hasRegion ? (zoom ? "Custom region, zoomed" : "Custom region") : "Whole view"}</span>
                <small>
                  {zoom
                    ? `${zoom.box[2] - zoom.box[0]}×${zoom.box[3] - zoom.box[1]} of ${zoom.frame[0]}×${zoom.frame[1]} streamed and analysed`
                    : hasRegion
                      ? `${polygon.length} points`
                      : "minus a thin border"}
                </small>
              </dd>
            </div>
            <div>
              <dt>Catalog</dt>
              <dd>
                <span>
                  {usable.length} of {products.length} ready
                </span>
                <small>with usable reference crops</small>
              </dd>
            </div>
          </dl>
          {products.length === 0 ? (
            <Callout tone="warn">
              No products yet, so every object will be shown as unknown.{" "}
              <button className="link" onClick={onGoToProducts}>
                Add products <Icon name="arrowRight" size={14} />
              </button>
            </Callout>
          ) : (
            usable.length < products.length && (
              <Callout tone="warn">
                {products.length - usable.length} product(s) have no usable reference crops and can't be recognized.
              </Callout>
            )
          )}
          <button className="btn btn-primary btn-lg btn-block" disabled={!source || busy} onClick={start}>
            {busy ? <span className="spinner sm" /> : <Icon name="play" size={16} />}
            Start monitoring
          </button>
          <p className="hint">
            Monitoring starts by itself after a short warm-up. Every copy of a product is watched on its own; products
            not discovered stay “Not seen” and never trigger a missing-item alert.
          </p>
          {error && <Callout tone="danger">{error}</Callout>}
        </aside>
      </div>
    </>
  );
}

const PHASE_STEPS = ["Learning the scene", "Monitoring"];

/** A yes/no preference remembered in this browser (default when storage is unavailable). */
function useStoredFlag(key: string, initial: boolean): [boolean, (value: boolean) => void] {
  const [value, setValue] = useState(() => {
    try {
      const v = localStorage.getItem(key);
      return v === null ? initial : v === "1";
    } catch {
      return initial;
    }
  });
  const set = (v: boolean) => {
    setValue(v);
    try {
      localStorage.setItem(key, v ? "1" : "0");
    } catch {
      /* not remembered */
    }
  };
  return [value, set];
}

function stepClass(i: number, phase: string) {
  if (i === 0) return phase === "starting" || phase === "warming_up" ? "current" : "done";
  return phase === "armed" ? "done" : phase === "needs_rebaseline" ? "bad" : phase === "ready" ? "current" : "";
}

/** Alerts worth a pop-up: a new event, or an existing one escalated to a removal. Events from
 *  before this page was opened only update the list. */
function isNewAlert(ev: EventRecord, known: Map<string, string>) {
  const before = known.get(ev.id);
  known.set(ev.id, ev.type);
  if (before === undefined) return Date.now() - Date.parse(ev.created_at) < 120_000;
  return before !== ev.type && ev.type === "POSSIBLE_REMOVAL";
}

function LiveSession(props: {
  session: SessionInfo;
  camera: BrowserCamera;
  streams: boolean;
  onOpenEvent: (id: string) => void;
  onFinished: () => void;
  onEnded: () => void;
}) {
  const sid = props.session.id;
  const upload = useFrameUploader(sid, props.camera.stream, props.streams, props.session.zoom ?? null);
  const [snap, setSnap] = useState<Snapshot | null>(null);
  const [phase, setPhase] = useState<string>("starting");
  const [events, setEvents] = useState<EventRecord[]>([]);
  const [products, setProducts] = useState<Product[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [alerting, setAlerting] = useState(false);
  const [showNames, setShowNames] = useStoredFlag("traceguard.showNames", true);

  useEffect(() => {
    const known = new Map<string, string>();
    let flash: number | undefined;
    api.products().then(setProducts);
    api.sessionEvents(sid).then((evs) => {
      evs.forEach((e) => known.set(e.id, e.type));
      setEvents(evs);
    });
    const stop = sessionSocket(sid, (m) => {
      if (m.type === "tick") {
        setSnap(m);
        setPhase(m.phase);
      } else if (m.type === "phase") setPhase(m.phase);
      else if (m.type === "event") {
        const ev = m.event as EventRecord;
        setEvents((evs) => [ev, ...evs.filter((e) => e.id !== ev.id)].sort((a, b) => b.t_stream - a.t_stream));
        if (isNewAlert(ev, known)) {
          raiseAlert(ev);
          if (ev.type !== "MOVED_WITHIN_AREA") {
            setAlerting(true);
            window.clearTimeout(flash);
            flash = window.setTimeout(() => setAlerting(false), 4000);
          }
        }
      }
    });
    return () => {
      stop();
      window.clearTimeout(flash);
    };
  }, [sid]);

  const names = useMemo(() => Object.fromEntries(products.map((p) => [p.id, p.name])), [products]);
  const finished = ["stopped", "ended", "failed"].includes(phase);
  useEffect(() => {
    if (finished) props.onFinished();
  }, [finished]);

  const rows = useMemo(() => {
    const insts = snap?.instances ?? [];
    const seen = new Set(insts.map((i) => i.product_id));
    const notSeen = products.filter((p) => !seen.has(p.id));
    return { insts, notSeen };
  }, [snap, products]);
  const unidentified = snap ? snap.tracks.filter((t) => !t.product_id && t.in_area) : [];

  const act = async (fn: () => Promise<unknown>) => {
    setError(null);
    try {
      await fn();
    } catch (e) {
      setError(String(e));
    }
  };

  return (
    <>
      <PageHeader
        title="Live monitoring"
        subtitle={
          <>
            Session <span className="mono">{sid}</span>
          </>
        }
        actions={
          !finished ? (
            <>
              <button className="btn" onClick={() => act(() => api.stop(sid))}>
                <Icon name="stop" size={16} />
                Stop
              </button>
            </>
          ) : (
            <button className="btn btn-primary" onClick={props.onEnded}>
              <Icon name="plus" size={16} />
              New session
            </button>
          )
        }
      />
      <div className="live">
        <section className="stack">
          <div className={`viewer ${alerting ? "alerting" : ""}`}>
            {!finished && props.streams && props.camera.stream ? (
              // This browser has the camera: show it directly, with the detections drawn over it.
              <LiveView stream={props.camera.stream} feed={upload.overlay} zoom={props.session.zoom} showNames={showNames} />
            ) : !finished ? (
              <img className="preview" src={api.previewUrl(sid, showNames)} alt="live preview" />
            ) : (
              <div className="viewer-empty">
                <Icon name="video" size={30} />
                <strong>Session {phaseLabel(phase).toLowerCase()}</strong>
                <span>Start a new session to keep monitoring.</span>
              </div>
            )}
            {!finished && (
              <div className="viewer-overlay">
                <span className="live-chip">
                  <i />
                  LIVE
                </span>
                <span className="overlay-group">
                  {snap && <span className="overlay-chip mono">t = {snap.t.toFixed(1)}s</span>}
                  <button
                    className="overlay-chip overlay-toggle"
                    aria-pressed={showNames}
                    onClick={() => setShowNames(!showNames)}
                    title={showNames ? "Hide product names on the video" : "Show product names on the video"}
                  >
                    <Icon name={showNames ? "eye" : "eyeOff"} size={14} />
                    Names
                  </button>
                </span>
              </div>
            )}
          </div>
          {snap && <HealthBar snap={snap} />}
          <div className="legend">
            <span>
              <i className="sw sw-solid" />
              Current detection
            </span>
            <span>
              <i className="sw sw-dashed" />
              Last seen — not a current measurement
            </span>
            <span>
              <i className="sw sw-unknown" />
              Unidentified object
            </span>
          </div>
        </section>

        <aside className="stack">
          <section className="card">
            <div className="card-head">
              <h3>Session</h3>
              <Pill tone={phaseTone(phase)} dot>
                {phaseLabel(phase)}
              </Pill>
            </div>
            {!finished && (
              <ol className="stepper">
                {PHASE_STEPS.map((label, i) => (
                  <li key={label} className={stepClass(i, phase)}>
                    <span className="stepper-bar" />
                    <span className="stepper-label">{label}</span>
                  </li>
                ))}
              </ol>
            )}
            {(phase === "starting" || phase === "warming_up") && (
              <p className="card-note">
                <span className="spinner sm" /> Finding and recognizing products; monitoring starts by itself in a few seconds.
              </p>
            )}
            {phase === "ready" && (
              // Only when automatic arming is turned off in the config.
              <Callout tone="accent" icon="shield">
                Automatic arming is off.{" "}
                <button className="link" onClick={() => act(() => api.arm(sid))}>
                  Start monitoring
                </button>{" "}
                with what is in place now.
              </Callout>
            )}
            {phase === "armed" && (
              <p className="card-note">
                <Icon name="shield" size={15} /> Watching every recognized product in the area, including ones put down later.
              </p>
            )}
            {phase === "needs_rebaseline" && (
              <Callout tone="warn">The camera moved. Alerts are paused for a few seconds while the new view is learned.</Callout>
            )}
            {props.session.source === BROWSER_SOURCE && !finished && (
              <BrowserStreamStatus camera={props.camera} streams={props.streams} upload={upload} />
            )}
            {error && <Callout tone="danger">{error}</Callout>}
          </section>

          <section className="card">
            <div className="card-head">
              <h3>Products</h3>
              <span className="count">{rows.insts.length + rows.notSeen.length}</span>
            </div>
            {rows.insts.length + rows.notSeen.length === 0 ? (
              <EmptyState icon="package" title="Nothing discovered yet" />
            ) : (
              <ul className="inst-list">
                {rows.insts.map((i) => {
                  const copies = rows.insts.filter((x) => x.product_id === i.product_id).length;
                  const name = instanceLabel(names[i.product_id] ?? i.product_id, i.instance_id, copies);
                  const sub = [
                    i.visibility !== "clear" && i.visibility.replace("_", " "),
                    snap?.armed && !i.monitored && "not in baseline",
                    i.measured
                      ? "visible now"
                      : i.last_measured_t != null && snap
                        ? `last seen ${(snap.t - i.last_measured_t).toFixed(1)}s ago`
                        : "",
                  ].filter(Boolean);
                  return (
                    <li key={i.instance_id} className="inst">
                      <span className="avatar">{name.charAt(0).toUpperCase()}</span>
                      <div className="inst-main">
                        <div className="inst-name">{name}</div>
                        <div className="inst-meta mono">
                          {i.instance_id} · tracker {i.tracker_history.join("→") || "–"}
                        </div>
                        {sub.length > 0 && <div className="inst-sub">{sub.join(" · ")}</div>}
                      </div>
                      <div className="inst-side">
                        <Pill tone={LIFECYCLE_TONES[i.lifecycle] ?? "neutral"} dot>
                          {LIFECYCLE_LABELS[i.lifecycle] ?? i.lifecycle}
                        </Pill>
                      </div>
                    </li>
                  );
                })}
                {rows.notSeen.map((p) => (
                  <li key={p.id} className="inst dim">
                    <span className="avatar">{p.name.charAt(0).toUpperCase()}</span>
                    <div className="inst-main">
                      <div className="inst-name">{p.name}</div>
                      <div className="inst-meta">not discovered in this session</div>
                    </div>
                    <div className="inst-side">
                      <Pill dot>Not seen</Pill>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </section>

          {!finished && snap && unidentified.length > 0 && (
            <UnidentifiedObjects sid={sid} t={snap.t} tracks={unidentified} products={products} onTaught={setProducts} />
          )}

          <section className="card">
            <div className="card-head">
              <h3>Alerts</h3>
              {events.length > 0 && <span className="count">{events.length}</span>}
            </div>
            {events.length === 0 ? (
              <EmptyState icon="shield" title="No alerts">
                Events appear here as soon as they're raised.
              </EmptyState>
            ) : (
              <ul className="alert-list">
                {events.map((e) => (
                  <li key={e.id}>
                    <button className="alert-item" onClick={() => props.onOpenEvent(e.id)}>
                      <span className={`tone-icon tone-${EVENT_TONES[e.type]}`}>
                        <Icon name={EVENT_ICONS[e.type]} size={16} />
                      </span>
                      <span className="alert-main">
                        <span className="alert-title">{EVENT_LABELS[e.type]}</span>
                        <span className="alert-sub">{e.product_name ?? names[e.product_id] ?? e.product_id}</span>
                        {(e.status === "returned" || e.review) && (
                          <span className="alert-tags">
                            {e.status === "returned" && <Pill tone="violet">Returned</Pill>}
                            <ReviewPill review={e.review} />
                          </span>
                        )}
                      </span>
                      <span className="alert-time mono">{e.t_stream.toFixed(1)}s</span>
                      <Icon name="chevronRight" size={16} className="chev" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </aside>
      </div>
    </>
  );
}

function matchNote(t: TrackView, products: Product[]): string {
  const m = t.last_match;
  if (t.ambiguous || m?.status === "ambiguous") return "Looks like more than one product";
  if (!m) return "Not compared yet";
  if (m.status === "low_quality") return "Too small, blurry or covered to compare";
  const name = products.find((p) => p.id === m.candidate_id)?.name;
  const pct = Math.round(m.similarity * 100);
  if (m.wrong_label && name)
    return `Looks like ${name} (${pct}% similar), but the detector calls it a ${t.category}. Teach it once to confirm.`;
  if (name && m.similarity > 0) return `Closest is ${name} at ${pct}% similar, not close enough`;
  return "No similar product";
}

/** The product an unidentified object most likely is, to preselect: the closest one, if it was
 *  turned down only for its label or came reasonably close. */
function likelyProduct(t: TrackView): string {
  const m = t.last_match;
  return m?.candidate_id && (m.wrong_label || m.similarity >= 0.45) ? m.candidate_id : "";
}

/** Objects in the area the catalog doesn't recognize, with a one-click way to teach what they are. */
// "This is…" choice that adds a new product to the catalog instead of picking one.
const NEW_PRODUCT = "__new__";

function UnidentifiedObjects(p: {
  sid: string;
  t: number;
  tracks: TrackView[];
  products: Product[];
  onTaught: (products: Product[]) => void;
}) {
  const [choice, setChoice] = useState<Record<number, string>>({});
  const [drafts, setDrafts] = useState<Record<number, { name: string; category: string }>>({});
  const [busy, setBusy] = useState<number | null>(null);
  const [note, setNote] = useState<{ tone: Tone; text: string } | null>(null);
  // Refresh thumbnails about once a second, not on every tick.
  const thumbT = Math.floor(p.t);

  // With an empty catalog, the only answer is a new product.
  const selected = (t: TrackView) => choice[t.tracker_id] ?? (p.products.length ? likelyProduct(t) : NEW_PRODUCT);
  // A new product is described by what the detector saw until the user says otherwise.
  const draft = (t: TrackView) => drafts[t.tracker_id] ?? { name: "", category: t.category };
  const ready = (t: TrackView) => {
    const sel = selected(t);
    return sel === NEW_PRODUCT ? !!(draft(t).name.trim() && draft(t).category.trim()) : !!sel;
  };
  const edit = (t: TrackView, patch: Partial<{ name: string; category: string }>) =>
    setDrafts((d) => ({ ...d, [t.tracker_id]: { ...draft(t), ...patch } }));

  const teach = async (t: TrackView) => {
    if (!ready(t) || busy !== null) return;
    const sel = selected(t);
    setBusy(t.tracker_id);
    setNote(null);
    try {
      if (sel === NEW_PRODUCT) {
        const created = await api.teachNew(p.sid, t.tracker_id, draft(t).name, draft(t).category);
        p.onTaught([...p.products, created]);
        setNote({ tone: "ok", text: `Added ${created.name} to the catalog. It should be recognized within a few seconds.` });
      } else {
        const updated = await api.teach(p.sid, t.tracker_id, sel);
        p.onTaught(p.products.map((x) => (x.id === updated.id ? updated : x)));
        setNote({ tone: "ok", text: `Added as a reference for ${updated.name}. It should be recognized within a few seconds.` });
      }
    } catch (e) {
      setNote({ tone: "danger", text: String(e) });
    } finally {
      setBusy(null);
    }
  };

  return (
    <section className="card">
      <div className="card-head">
        <h3>Unidentified objects</h3>
        <span className="count">{p.tracks.length}</span>
      </div>
      <p className="card-note teach-intro">
        Say what each one is: a catalog product, or a new one to add. The camera's view of it becomes a reference, used
        right away.
      </p>
      <ul className="teach-list">
        {p.tracks.slice(0, 8).map((t) => (
          <li key={t.tracker_id} className="teach-item">
            <img src={api.trackCropUrl(p.sid, t.tracker_id, thumbT)} alt="" />
            <div className="teach-main">
              <div className="teach-title">
                <Pill tone="warn">? {t.category}</Pill>
              </div>
              <span className="teach-note">{matchNote(t, p.products)}</span>
              <div className="teach-row">
                <select
                  value={selected(t)}
                  onChange={(e) => setChoice((c) => ({ ...c, [t.tracker_id]: e.target.value }))}
                >
                  <option value="">This is…</option>
                  {p.products.map((x) => (
                    <option key={x.id} value={x.id}>
                      {x.name}
                    </option>
                  ))}
                  <option value={NEW_PRODUCT}>+ New product</option>
                </select>
                <button className="btn btn-sm btn-primary" disabled={!ready(t) || busy !== null} onClick={() => teach(t)}>
                  {busy === t.tracker_id ? (
                    <span className="spinner sm" />
                  ) : (
                    <Icon name={selected(t) === NEW_PRODUCT ? "plus" : "check"} size={14} />
                  )}
                  {selected(t) === NEW_PRODUCT ? "Add" : "Teach"}
                </button>
              </div>
              {selected(t) === NEW_PRODUCT && (
                <div className="teach-new" onKeyDown={(e) => e.key === "Enter" && teach(t)}>
                  <input
                    placeholder="Name, e.g. Hand sanitizer"
                    aria-label="New product name"
                    value={draft(t).name}
                    onChange={(e) => edit(t, { name: e.target.value })}
                  />
                  <input
                    placeholder="What is it?"
                    aria-label="What it is (what the detector looks for)"
                    title="What the detector looks for, in plain words"
                    value={draft(t).category}
                    onChange={(e) => edit(t, { category: e.target.value })}
                  />
                </div>
              )}
            </div>
          </li>
        ))}
      </ul>
      {note && <Callout tone={note.tone}>{note.text}</Callout>}
    </section>
  );
}

function BrowserStreamStatus(p: { camera: BrowserCamera; streams: boolean; upload: UploadState }) {
  if (!p.streams)
    return (
      <p className="card-note">
        <Icon name="webcam" size={15} /> The camera streams from the browser that started this session.
      </p>
    );
  if (p.camera.error)
    return (
      <Callout tone="danger">
        {p.camera.error}{" "}
        {cameraSupported() && (
          <button className="link" onClick={p.camera.retry}>
            Retry
          </button>
        )}
      </Callout>
    );
  return (
    <div className="stream-status">
      {p.upload.status === "streaming" ? (
        <Pill tone="ok" dot>
          Streaming {p.upload.fps} fps
        </Pill>
      ) : p.upload.status === "busy" ? (
        <Pill tone="warn" dot>
          Another window is streaming
        </Pill>
      ) : (
        <Pill tone="info" dot>
          Connecting camera…
        </Pill>
      )}
      <span className="stream-cam">
        {p.camera.label}
        {p.camera.resolution && ` · ${p.camera.resolution}`}
        {p.upload.status === "streaming" && p.upload.rttMs > 0 && ` · ${p.upload.rttMs} ms round trip`}
      </span>
      <p className="field-hint">The camera streams from this tab. Switching dashboard pages is fine; closing the tab stops it.</p>
    </div>
  );
}

function phaseLabel(p: string) {
  return (
    {
      starting: "Starting",
      warming_up: "Warming up",
      ready: "Ready",
      armed: "Monitoring",
      needs_rebaseline: "Re-learning view",
      stopped: "Stopped",
      ended: "Video ended",
      failed: "Failed",
    } as Record<string, string>
  )[p] ?? p;
}

function phaseTone(p: string): Tone {
  return (
    ({ warming_up: "info", starting: "info", ready: "accent", armed: "ok", needs_rebaseline: "warn", failed: "danger" } as Record<
      string,
      Tone
    >)[p] ?? "neutral"
  );
}

function HealthBar({ snap }: { snap: Snapshot }) {
  const h = snap.health;
  const flags = [h.frozen && "Frozen", h.shifted && "Camera moved", snap.suspended && "Decisions suspended"].filter(Boolean) as string[];
  const metrics: [IconName, string, string][] = [
    ["cpu", "Device", h.device || "—"],
    ["video", "Capture", `${h.capture_fps} fps`],
    ["activity", "Inference", `${h.inference_fps} fps`],
    ["gauge", "Latency", `${h.inference_latency_ms} ms`],
    ["clock", "Frame age", `${h.frame_age_s}s`],
    ["layers", "Dropped", String(h.dropped_frames)],
  ];
  return (
    <div className="card health">
      <div className="health-status">
        {!h.camera_available ? (
          <Pill tone="danger" dot>
            Camera unavailable
          </Pill>
        ) : h.ok ? (
          <Pill tone="ok" dot>
            Camera healthy
          </Pill>
        ) : (
          <Pill tone="warn" dot>
            Degraded
          </Pill>
        )}
        {flags.map((f) => (
          <Pill key={f} tone="danger">
            {f}
          </Pill>
        ))}
        {h.notes.length > 0 && <span className="health-note">{h.notes[h.notes.length - 1]}</span>}
      </div>
      <div className="metrics">
        {metrics.map(([icon, label, value]) => (
          <div className="metric" key={label}>
            <span className="metric-label">
              <Icon name={icon} size={14} />
              {label}
            </span>
            <span className="metric-value">{value}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
