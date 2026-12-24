import { useEffect, useState } from "react";
import { api, EVENT_LABELS, type EventRecord } from "../api";
import { Callout, EVENT_ICONS, EVENT_TONES, fmtWhen, Icon, Modal, Pill, STATUS_PILLS } from "../components/ui";

// The clip opens this long before the moment it happened.
const LEAD_S = 2;

export default function EventDetail({ eventId, onClose }: { eventId: string; onClose: () => void }) {
  const [ev, setEv] = useState<EventRecord | null>(null);
  const [note, setNote] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let timer: number | undefined;
    const load = () =>
      api.event(eventId).then((e) => {
        setEv(e);
        setNote((n) => n || e.review_note || "");
        if (e.clip_status === "processing") timer = window.setTimeout(load, 1500);
      });
    load().catch((e) => setError(String(e)));
    return () => window.clearTimeout(timer);
  }, [eventId]);

  const review = async (r: EventRecord["review"]) => {
    try {
      setEv(await api.review(eventId, r, note || undefined));
    } catch (e) {
      setError(String(e));
    }
  };

  if (!ev)
    return (
      <Modal wide onClose={onClose}>
        {error ? (
          <Callout tone="danger">{error}</Callout>
        ) : (
          <div className="loading">
            <span className="spinner" /> Loading event…
          </div>
        )}
      </Modal>
    );

  const [statusTone, statusLabel] = STATUS_PILLS[ev.status] ?? ["neutral", ev.status];

  return (
    <Modal wide onClose={onClose}>
      <header className="modal-head">
        <span className={`tone-icon lg tone-${EVENT_TONES[ev.type]}`}>
          <Icon name={EVENT_ICONS[ev.type]} size={20} />
        </span>
        <div className="modal-title">
          <h2>{EVENT_LABELS[ev.type]}</h2>
          <p>{ev.product_name ?? ev.product_id}</p>
        </div>
        <button className="icon-btn" onClick={onClose} aria-label="Close">
          <Icon name="x" />
        </button>
      </header>
      <div className="meta-row">
        <Pill tone={statusTone} dot>
          {statusLabel}
        </Pill>
        <span>
          <Icon name="clock" size={14} />
          {fmtWhen(ev.created_at)}
        </span>
        {ev.t_incident != null && <span className="mono">happened at t = {ev.t_incident.toFixed(1)}s</span>}
        <span className="mono">alert at t = {ev.t_stream.toFixed(1)}s</span>
        <span className="mono">{ev.instance_id}</span>
      </div>

      <div className="event-body">
        <div className="stack">
          {ev.clip_status === "ready" ? (
            <>
              <video
                src={api.clipUrl(ev.id)}
                controls
                autoPlay
                muted
                className="clip"
                poster={api.thumbUrl(ev.id)}
                // Open at the moment it happened, not at the start of the clip.
                onLoadedMetadata={(e) => {
                  if (ev.clip_moment_s != null) e.currentTarget.currentTime = Math.max(0, ev.clip_moment_s - LEAD_S);
                }}
              />
              {ev.clip_moment_s != null && (
                <p className="clip-note">
                  Starts {LEAD_S} s before {ev.type === "MOVED_WITHIN_AREA" ? "it started moving" : "it was last seen in place"}.
                  Scrub back for the run-up.
                </p>
              )}
            </>
          ) : (
            <div className="clip clip-empty">
              {ev.clip_status === "processing" ? (
                <>
                  <span className="spinner" />
                  <span>Clip processing — waiting for post-event footage…</span>
                </>
              ) : (
                <>
                  <Icon name="video" size={26} />
                  <span>Clip unavailable ({ev.clip_status})</span>
                </>
              )}
            </div>
          )}

          <section className="panel">
            <h4>Review</h4>
            <textarea placeholder="Add a note (optional)" value={note} onChange={(e) => setNote(e.target.value)} rows={2} />
            <div className="review-actions">
              <button className={`btn ${ev.review === "reviewed" ? "btn-ok" : ""}`} onClick={() => review("reviewed")}>
                <Icon name="check" size={16} />
                Reviewed
              </button>
              <button className={`btn ${ev.review === "false_alert" ? "btn-danger" : ""}`} onClick={() => review("false_alert")}>
                <Icon name="x" size={16} />
                False alert
              </button>
              {ev.review && (
                <button className="btn btn-ghost" onClick={() => review(null)}>
                  Clear
                </button>
              )}
            </div>
            {error && <Callout tone="danger">{error}</Callout>}
          </section>
        </div>

        <div className="stack">
          <section className="panel">
            <h4>Supporting evidence</h4>
            <ul className="evidence">
              {ev.reasons.map((r, i) => (
                <li key={i}>
                  <Icon name="check" size={14} />
                  <span>{r}</span>
                </li>
              ))}
            </ul>
          </section>

          <section className="panel">
            <h4>Nearby person</h4>
            <div className="person">
              <span className="avatar sm">
                <Icon name="user" size={14} />
              </span>
              {ev.nearby_person ? (
                <div>
                  <strong className="mono">{ev.nearby_person}</strong>
                  <p>Anonymous tracker ID. Proximity is context, not proof of pickup.</p>
                </div>
              ) : (
                <p>None associated.</p>
              )}
            </div>
          </section>

          <section className="panel">
            <h4>Timeline</h4>
            <ol className="timeline">
              {ev.timeline.map((t, i) => (
                <li key={i}>
                  <span className="tl-time mono">{t.t.toFixed(1)}s</span>
                  <span>{t.what}</span>
                </li>
              ))}
            </ol>
          </section>
        </div>
      </div>
    </Modal>
  );
}
