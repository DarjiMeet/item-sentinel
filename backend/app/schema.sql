CREATE TABLE IF NOT EXISTS products (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    created_at TEXT NOT NULL,
    embedding_version TEXT,
    labels_json TEXT               -- detector labels learned by teaching, e.g. ["book"] for a remote
);

CREATE TABLE IF NOT EXISTS product_images (
    id TEXT PRIMARY KEY,
    product_id TEXT NOT NULL REFERENCES products(id) ON DELETE CASCADE,
    original_path TEXT NOT NULL,
    crop_path TEXT,
    box_json TEXT,
    status TEXT NOT NULL,          -- processing | ok | manual | needs_crop
    status_reason TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    polygon_json TEXT,
    zoom_json TEXT,                -- {"box": [x1, y1, x2, y2], "frame": [w, h]}: the zoomed part of the view
    status TEXT NOT NULL,          -- starting | warming_up | ready | armed | needs_rebaseline | stopped | ended | failed | interrupted
    created_at TEXT NOT NULL,
    armed_at TEXT,
    ended_at TEXT,
    thresholds_json TEXT,
    embedding_version TEXT,
    health_json TEXT
);

CREATE TABLE IF NOT EXISTS instances (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    id TEXT NOT NULL,
    product_id TEXT NOT NULL,
    lifecycle TEXT NOT NULL,
    visibility TEXT NOT NULL,
    tracker_history_json TEXT,
    updated_t REAL,
    PRIMARY KEY (session_id, id)
);

CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,           -- session:instance:incident (dedup key)
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    instance_id TEXT NOT NULL,
    product_id TEXT NOT NULL,
    type TEXT NOT NULL,
    status TEXT NOT NULL,          -- open | returned | closed
    created_at TEXT NOT NULL,
    t_stream REAL NOT NULL,        -- when the alert was raised
    t_incident REAL,               -- when it happened: item last seen in place, or first moved
    reasons_json TEXT NOT NULL,
    timeline_json TEXT NOT NULL,
    nearby_person TEXT,
    clip_status TEXT NOT NULL,     -- processing | ready | no_footage | skipped_budget | failed
    clip_path TEXT,
    clip_moment_s REAL,            -- where in the clip t_incident is
    thumb_path TEXT,
    review TEXT,                   -- reviewed | false_alert
    review_note TEXT,
    reviewed_at TEXT
);

CREATE INDEX IF NOT EXISTS events_session ON events(session_id, t_stream);
