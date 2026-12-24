import { useEffect, useState } from "react";
import Monitor from "./pages/Monitor";
import Products from "./pages/Products";
import EventsPage from "./pages/EventsPage";
import EventDetail from "./pages/EventDetail";
import { Icon, type IconName } from "./components/ui";
import { AlertToasts } from "./alerts";

type Tab = "monitor" | "products" | "events";

const NAV: { id: Tab; label: string; icon: IconName }[] = [
  { id: "monitor", label: "Monitor", icon: "video" },
  { id: "products", label: "Products", icon: "package" },
  { id: "events", label: "Event history", icon: "bell" },
];

const tabFromHash = (): Tab => NAV.find((n) => `#${n.id}` === location.hash)?.id ?? "monitor";

export default function App() {
  const [tab, setTabState] = useState<Tab>(tabFromHash);
  const [openEvent, setOpenEvent] = useState<string | null>(null);

  useEffect(() => {
    const onHash = () => setTabState(tabFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const setTab = (t: Tab) => {
    location.hash = t;
    setTabState(t);
  };

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark">
            <Icon name="logo" size={20} />
          </span>
          <div>
            <div className="brand-name">TraceGuard</div>
            <div className="brand-sub">Object monitor</div>
          </div>
        </div>
        <nav className="nav">
          {NAV.map((n) => (
            <button
              key={n.id}
              className={`nav-item ${tab === n.id ? "active" : ""}`}
              aria-current={tab === n.id ? "page" : undefined}
              onClick={() => setTab(n.id)}
            >
              <Icon name={n.icon} />
              {n.label}
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          <Icon name="info" size={16} />
          <p>Reports observed movement and uncertainty — not intent. No people are identified.</p>
        </div>
      </aside>
      <main className="main">
        {/* Kept mounted on other pages: a browser-camera session streams from it. */}
        <div hidden={tab !== "monitor"}>
          <Monitor onOpenEvent={setOpenEvent} onGoToProducts={() => setTab("products")} />
        </div>
        {tab === "products" && <Products />}
        {tab === "events" && <EventsPage onOpenEvent={setOpenEvent} />}
      </main>
      <AlertToasts onOpen={setOpenEvent} />
      {openEvent && <EventDetail eventId={openEvent} onClose={() => setOpenEvent(null)} />}
    </div>
  );
}
