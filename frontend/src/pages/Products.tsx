import { useEffect, useState } from "react";
import { api, isUsable, type Product, type ProductImage } from "../api";
import { RegionPicker } from "../components/RegionPicker";
import { Callout, EmptyState, Icon, Modal, PageHeader, Pill } from "../components/ui";

const RECOMMENDED_REFS = 5;
// Products created before the open-vocabulary detector could be "other": matched against any object.
const LEGACY_OTHER = "other";

export default function Products() {
  const [products, setProducts] = useState<Product[]>([]);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [openVocabulary, setOpenVocabulary] = useState(true);
  const [name, setName] = useState("");
  const [category, setCategory] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [previews, setPreviews] = useState<string[]>([]);
  const [dragging, setDragging] = useState(false);
  const [inputKey, setInputKey] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [cropping, setCropping] = useState<{ pid: string; img: ProductImage } | null>(null);

  const load = () => api.products().then(setProducts);
  useEffect(() => {
    load();
    api.meta().then((m) => {
      setSuggestions(m.suggestions);
      setOpenVocabulary(m.open_vocabulary);
    });
  }, []);

  // Enrollment runs in the background; refresh while any image is processing.
  useEffect(() => {
    if (!products.some((p) => p.images.some((i) => i.status === "processing"))) return;
    const t = window.setTimeout(load, 1500);
    return () => window.clearTimeout(t);
  }, [products]);

  useEffect(() => {
    const urls = files.map((f) => URL.createObjectURL(f));
    setPreviews(urls);
    return () => urls.forEach((u) => URL.revokeObjectURL(u));
  }, [files]);

  const pick = (fl: FileList | null) => setFiles(Array.from(fl ?? []).filter((f) => f.type.startsWith("image/")));

  const create = async () => {
    if (!name.trim() || !category.trim() || !files.length) return;
    const form = new FormData();
    form.append("name", name);
    form.append("category", category);
    files.forEach((f) => form.append("files", f));
    setBusy(true);
    setError(null);
    try {
      await api.createProduct(form);
      setName("");
      setCategory("");
      setFiles([]);
      setInputKey((k) => k + 1);
      await load();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const addImages = async (pid: string, fl: FileList) => {
    const form = new FormData();
    Array.from(fl).forEach((f) => form.append("files", f));
    await api.addImages(pid, form);
    load();
  };

  const totalUsable = products.filter((p) => p.images.some(isUsable)).length;

  return (
    <>
      <PageHeader
        title="Products"
        subtitle="Reference photos used to recognize items on the table."
        actions={
          products.length > 0 && (
            <Pill tone={totalUsable === products.length ? "ok" : "warn"} dot>
              {totalUsable} of {products.length} recognizable
            </Pill>
          )
        }
      />
      <div className="products-grid">
        <aside className="card add-card">
          <h3 className="card-title">Add product</h3>
          <label className="field">
            <span className="field-label">Name</span>
            <input placeholder="e.g. Blue water bottle" value={name} onChange={(e) => setName(e.target.value)} />
          </label>
          <label className="field">
            <span className="field-label">What is it?</span>
            {openVocabulary ? (
              <>
                <input
                  list="object-suggestions"
                  placeholder="e.g. stapler, blue water bottle"
                  value={category}
                  maxLength={60}
                  onChange={(e) => setCategory(e.target.value)}
                />
                <datalist id="object-suggestions">
                  {suggestions.map((c) => (
                    <option key={c} value={c} />
                  ))}
                </datalist>
                <span className="field-hint">
                  A plain description the detector looks for. Use common words for the kind of object (“stapler”, not a
                  brand or model name); the photos tell this item apart from similar ones.
                </span>
              </>
            ) : (
              <>
                <select value={category} onChange={(e) => setCategory(e.target.value)}>
                  <option value="">Choose…</option>
                  {suggestions.map((c) => (
                    <option key={c}>{c}</option>
                  ))}
                </select>
                <span className="field-hint">This detector only knows these kinds of objects.</span>
              </>
            )}
          </label>
          <div className="field">
            <span className="field-label">Photos</span>
            <label
              className={`dropzone ${dragging ? "over" : ""} ${files.length ? "filled" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                pick(e.dataTransfer.files);
              }}
            >
              <input key={inputKey} type="file" accept="image/*" multiple hidden onChange={(e) => pick(e.target.files)} />
              <span className="dropzone-icon">
                <Icon name={files.length ? "image" : "upload"} size={20} />
              </span>
              <strong>{files.length ? `${files.length} photo${files.length > 1 ? "s" : ""} selected` : "Drop photos or click to browse"}</strong>
              <span>{files.length ? "Click to choose different photos" : "5–10 photos of one item"}</span>
            </label>
            {previews.length > 0 && (
              <div className="preview-strip">
                {previews.map((u) => (
                  <img key={u} src={u} alt="" />
                ))}
              </div>
            )}
          </div>
          <button className="btn btn-primary btn-block" disabled={busy || !name.trim() || !category.trim() || !files.length} onClick={create}>
            {busy ? <span className="spinner sm" /> : <Icon name="plus" size={16} />}
            Add product
          </button>
          {error && <Callout tone="danger">{error}</Callout>}
          <div className="tips">
            <strong>Photo tips</strong>
            <ul>
              <li>One item alone on a simple background.</li>
              <li>Front, back, sides, and roughly the camera's viewpoint.</li>
              <li>A few different lighting conditions.</li>
              <li>Items are cropped automatically. If that fails, you'll be asked to draw a box.</li>
            </ul>
          </div>
        </aside>

        <div className="stack">
          {products.length === 0 && (
            <div className="card">
              <EmptyState icon="package" title="No products yet">
                Add your first product with the form. Each one needs a few reference photos before it can be recognized.
              </EmptyState>
            </div>
          )}
          {products.map((p) => {
            const usable = p.images.filter(isUsable).length;
            const processing = p.images.some((i) => i.status === "processing");
            const pct = p.images.length ? (usable / p.images.length) * 100 : 0;
            const tone = usable === 0 ? "danger" : usable < RECOMMENDED_REFS ? "warn" : "ok";
            return (
              <article className="card product" key={p.id}>
                <header className="product-head">
                  <span className="avatar lg">{p.name.charAt(0).toUpperCase()}</span>
                  <div className="product-title">
                    <h3>{p.name}</h3>
                    <div className="product-meta">
                      <Pill>{p.category === LEGACY_OTHER ? "any object" : p.category}</Pill>
                      {(p.labels ?? []).map((l) => (
                        <Pill key={l} tone="accent">
                          also seen as {l}
                        </Pill>
                      ))}
                      <span className="mono">{p.id}</span>
                    </div>
                  </div>
                  <div className="product-actions">
                    <label className="btn btn-sm">
                      <Icon name="plus" size={15} />
                      Add photos
                      <input type="file" accept="image/*" multiple hidden onChange={(e) => e.target.files && addImages(p.id, e.target.files)} />
                    </label>
                    <button
                      className="icon-btn danger"
                      title="Delete product"
                      aria-label={`Delete ${p.name}`}
                      onClick={() => confirm(`Delete ${p.name}?`) && api.deleteProduct(p.id).then(load)}
                    >
                      <Icon name="trash" size={16} />
                    </button>
                  </div>
                </header>

                <div className="refs">
                  <div className="refs-label">
                    <span>Usable references</span>
                    <span>
                      <strong>{usable}</strong> / {p.images.length}
                      {usable < RECOMMENDED_REFS && !processing && <span className="muted"> · {RECOMMENDED_REFS}+ recommended</span>}
                    </span>
                  </div>
                  <div className="meter">
                    <span className={`tone-${tone}`} style={{ width: `${pct}%` }} />
                  </div>
                </div>

                {usable === 0 && !processing && (
                  <Callout tone="danger">No usable references yet, so this product can't be recognized.</Callout>
                )}

                <div className="thumbs">
                  {p.images.map((i) => (
                    <figure key={i.id} className={`thumb st-${i.status}`}>
                      <img src={api.imageUrl(p.id, i.id, i.crop_path ? "crop" : "original")} alt="" />
                      {i.status === "processing" && (
                        <div className="thumb-busy">
                          <span className="spinner" />
                        </div>
                      )}
                      <div className="thumb-actions">
                        {i.status !== "processing" && (
                          <button className="thumb-btn" title="Adjust crop" onClick={() => setCropping({ pid: p.id, img: i })}>
                            <Icon name="crop" size={14} />
                          </button>
                        )}
                        <button className="thumb-btn" title="Remove photo" onClick={() => api.deleteImage(p.id, i.id).then(load)}>
                          <Icon name="x" size={14} />
                        </button>
                      </div>
                      <figcaption>
                        {i.status === "processing" && <Pill tone="info">Processing</Pill>}
                        {i.status === "ok" && <Pill tone="ok">Auto-cropped</Pill>}
                        {i.status === "manual" && <Pill tone="ok">Manual crop</Pill>}
                        {i.status === "camera" && <Pill tone="accent">From camera</Pill>}
                        {i.status === "needs_crop" && (
                          <button className="pill tone-warn pill-btn" title={i.status_reason ?? ""} onClick={() => setCropping({ pid: p.id, img: i })}>
                            <Icon name="crop" size={12} /> Fix crop
                          </button>
                        )}
                      </figcaption>
                    </figure>
                  ))}
                </div>
              </article>
            );
          })}
        </div>
      </div>

      {cropping && (
        <CropDialog
          pid={cropping.pid}
          img={cropping.img}
          onClose={() => setCropping(null)}
          onSaved={() => {
            setCropping(null);
            load();
          }}
        />
      )}
    </>
  );
}

function CropDialog(props: { pid: string; img: ProductImage; onClose: () => void; onSaved: () => void }) {
  const initial = props.img.box ? [[props.img.box[0], props.img.box[1]], [props.img.box[2], props.img.box[3]]] : [];
  const [pts, setPts] = useState<[number, number][]>(initial as [number, number][]);
  const [error, setError] = useState<string | null>(null);
  const save = async () => {
    if (pts.length !== 2) return;
    const [[x1, y1], [x2, y2]] = pts;
    try {
      await api.setCrop(props.pid, props.img.id, [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)]);
      props.onSaved();
    } catch (e) {
      setError(String(e));
    }
  };
  return (
    <Modal onClose={props.onClose}>
      <header className="modal-head">
        <span className="tone-icon tone-accent">
          <Icon name="crop" size={18} />
        </span>
        <div className="modal-title">
          <h2>Crop product</h2>
          <p>Drag a box tightly around the product.</p>
        </div>
        <button className="icon-btn" onClick={props.onClose} aria-label="Close">
          <Icon name="x" />
        </button>
      </header>
      {props.img.status_reason && <Callout tone="warn">Automatic extraction: {props.img.status_reason}</Callout>}
      <div className="canvas">
        <RegionPicker src={api.imageUrl(props.pid, props.img.id, "original")} mode="rect" value={pts} onChange={(p) => setPts(p as [number, number][])} />
      </div>
      {error && <Callout tone="danger">{error}</Callout>}
      <footer className="modal-foot">
        <button className="btn btn-ghost" onClick={props.onClose}>
          Cancel
        </button>
        <button className="btn btn-primary" disabled={pts.length !== 2} onClick={save}>
          <Icon name="check" size={16} />
          Save crop
        </button>
      </footer>
    </Modal>
  );
}
