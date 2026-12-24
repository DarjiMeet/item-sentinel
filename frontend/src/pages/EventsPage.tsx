import { useEffect, useState } from "react";
import { api, EVENT_LABELS, type EventRecord } from "../api";
import { EmptyState, EVENT_ICONS, EVENT_TONES, fmtWhen, Icon, PageHeader, Pill, ReviewPill, STATUS_PILLS } from "../components/ui";

type Filter = "all" | EventRecord["type"];

export default function EventsPage({ onOpenEvent }: { onOpenEvent: (id: string) => void }) {
  const [events, setEvents] = useState<EventRecord[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [filter, setFilter] = useState<Filter>("all");
  useEffect(() => {
    api.events().then(setEvents).finally(() => setLoaded(true));
  }, []);

  const filters: Filter[] = ["all", ...(Object.keys(EVENT_LABELS) as EventRecord["type"][])];
  const count = (f: Filter) => (f === "all" ? events.length : events.filter((e) => e.type === f).length);
  const shown = filter === "all" ? events : events.filter((e) => e.type === filter);

  return (
    <>
      <PageHeader title="Event history" subtitle="Every alert across sessions. Open one to see its evidence, timeline and clip." />
      <div className="card table-card">
        <div className="table-toolbar">
          <div className="segmented" role="tablist">
            {filters.map((f) => (
              <button key={f} role="tab" aria-selected={filter === f} className={filter === f ? "active" : ""} onClick={() => setFilter(f)}>
                {f === "all" ? "All" : EVENT_LABELS[f]}
                <span className="seg-count">{count(f)}</span>
              </button>
            ))}
          </div>
        </div>
        {!loaded ? (
          <div className="loading">
            <span className="spinner" /> Loading…
          </div>
        ) : shown.length === 0 ? (
          <EmptyState icon="bell" title={events.length ? "No events of this type" : "No events recorded yet"}>
            {events.length ? "Try another filter." : "Alerts raised during monitoring sessions will be listed here."}
          </EmptyState>
        ) : (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Event</th>
                  <th>Product</th>
                  <th>When</th>
                  <th>Status</th>
                  <th>Review</th>
                  <th>Clip</th>
                  <th aria-label="Open" />
                </tr>
              </thead>
              <tbody>
                {shown.map((e) => {
                  const [statusTone, statusLabel] = STATUS_PILLS[e.status] ?? ["neutral", e.status];
                  return (
                    <tr
                      key={e.id}
                      tabIndex={0}
                      onClick={() => onOpenEvent(e.id)}
                      onKeyDown={(k) => k.key === "Enter" && onOpenEvent(e.id)}
                    >
                      <td>
                        <span className="event-cell">
                          <span className={`tone-icon sm tone-${EVENT_TONES[e.type]}`}>
                            <Icon name={EVENT_ICONS[e.type]} size={14} />
                          </span>
                          <strong>{EVENT_LABELS[e.type]}</strong>
                        </span>
                      </td>
                      <td>
                        <div>{e.product_name ?? e.product_id}</div>
                        <div className="mono tiny muted">{e.instance_id}</div>
                      </td>
                      <td className="nowrap">
                        <div>{fmtWhen(e.created_at)}</div>
                        <div className="mono tiny muted">t = {e.t_stream.toFixed(1)}s</div>
                      </td>
                      <td>
                        <Pill tone={statusTone}>{statusLabel}</Pill>
                      </td>
                      <td>{e.review ? <ReviewPill review={e.review} /> : <span className="muted">—</span>}</td>
                      <td>
                        {e.clip_status === "ready" ? (
                          <Pill tone="ok">
                            <Icon name="video" size={12} /> Ready
                          </Pill>
                        ) : e.clip_status === "processing" ? (
                          <Pill tone="info">Processing</Pill>
                        ) : (
                          <Pill>{e.clip_status}</Pill>
                        )}
                      </td>
                      <td className="chev-cell">
                        <Icon name="chevronRight" size={16} />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}
