// Alerts as they are raised: a toast on whichever dashboard page is open, a sound, and a
// desktop notification when the dashboard isn't the window being looked at.
import { useEffect, useState } from "react";
import { EVENT_LABELS, type EventRecord } from "./api";
import { EVENT_ICONS, EVENT_TONES, Icon } from "./components/ui";

type Listener = (ev: EventRecord) => void;
const listeners = new Set<Listener>();

/** Moved-within-area is informational: shown, but quietly. */
const urgent = (ev: EventRecord) => ev.type !== "MOVED_WITHIN_AREA";

export function raiseAlert(ev: EventRecord) {
  listeners.forEach((fn) => fn(ev));
  if (urgent(ev)) chime(ev.type === "POSSIBLE_REMOVAL" ? 3 : 1);
  if (document.hidden && "Notification" in window && Notification.permission === "granted") {
    const n = new Notification(`${EVENT_LABELS[ev.type]}: ${ev.product_name ?? ev.product_id}`, {
      body: "Open TraceGuard to review the clip.",
      tag: ev.id,
    });
    n.onclick = () => {
      window.focus();
      n.close();
    };
  }
}

/** Call from a click (e.g. starting monitoring): browsers only allow sound and the
 *  notification prompt after the user has interacted with the page. */
export function enableAlerts() {
  audio()?.resume().catch(() => {});
  if ("Notification" in window && Notification.permission === "default") Notification.requestPermission().catch(() => {});
}

let ctx: AudioContext | null = null;
const audio = () => {
  try {
    ctx ??= new AudioContext();
  } catch {
    /* no audio */
  }
  return ctx;
};
document.addEventListener("pointerdown", () => audio()?.resume().catch(() => {}), { once: true });

function chime(beeps: number) {
  const a = audio();
  if (!a || a.state !== "running") return;
  for (let i = 0; i < beeps; i++) {
    const t = a.currentTime + i * 0.22;
    const osc = a.createOscillator();
    const gain = a.createGain();
    osc.type = "sine";
    osc.frequency.value = beeps > 1 ? 880 : 660;
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.exponentialRampToValueAtTime(0.25, t + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.18);
    osc.connect(gain).connect(a.destination);
    osc.start(t);
    osc.stop(t + 0.2);
  }
}

const TOAST_MS = 30_000;
const BASE_TITLE = document.title;

export function AlertToasts({ onOpen }: { onOpen: (id: string) => void }) {
  const [toasts, setToasts] = useState<{ ev: EventRecord; at: number }[]>([]);
  const dismiss = (id: string) => setToasts((ts) => ts.filter((t) => t.ev.id !== id));

  useEffect(() => {
    const fn: Listener = (ev) => setToasts((ts) => [{ ev, at: Date.now() }, ...ts.filter((t) => t.ev.id !== ev.id)].slice(0, 4));
    listeners.add(fn);
    return () => void listeners.delete(fn);
  }, []);

  useEffect(() => {
    if (!toasts.length) return;
    const next = Math.min(...toasts.map((t) => t.at + TOAST_MS)) - Date.now();
    const timer = window.setTimeout(() => setToasts((ts) => ts.filter((t) => Date.now() - t.at < TOAST_MS)), Math.max(0, next));
    return () => window.clearTimeout(timer);
  }, [toasts]);

  // Unseen alerts show in the tab title, so they are noticed from another tab too.
  useEffect(() => {
    const n = toasts.filter((t) => urgent(t.ev)).length;
    document.title = n ? `(${n}) Alert · ${BASE_TITLE}` : BASE_TITLE;
  }, [toasts]);

  return (
    <div className="toasts" role="region" aria-live="assertive" aria-label="Alerts">
      {toasts.map(({ ev }) => (
        <div key={ev.id} className={`toast tone-${EVENT_TONES[ev.type]}`}>
          <span className={`tone-icon tone-${EVENT_TONES[ev.type]}`}>
            <Icon name={EVENT_ICONS[ev.type]} size={18} />
          </span>
          <button
            className="toast-main"
            onClick={() => {
              dismiss(ev.id);
              onOpen(ev.id);
            }}
          >
            <span className="toast-title">{EVENT_LABELS[ev.type]}</span>
            <span className="toast-sub">{ev.product_name ?? ev.product_id}</span>
            <span className="toast-link">
              Review clip <Icon name="arrowRight" size={13} />
            </span>
          </button>
          <button className="icon-btn" onClick={() => dismiss(ev.id)} aria-label="Dismiss">
            <Icon name="x" size={16} />
          </button>
        </div>
      ))}
    </div>
  );
}
