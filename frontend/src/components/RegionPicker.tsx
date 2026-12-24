import { useRef, useState, type MouseEvent } from "react";

type Point = [number, number];

/** Click points on an image to draw a polygon (or drag a rectangle in "rect" mode).
 *  Coordinates are reported in the image's natural pixel space. */
export function RegionPicker(props: {
  src: string;
  mode: "polygon" | "rect";
  value: Point[];
  onChange: (pts: Point[]) => void;
  /** Reports the image's natural size once loaded. */
  onSize?: (size: [number, number]) => void;
  /** A rectangle drawn dashed, e.g. the part of the view a session will zoom into. */
  frame?: [number, number, number, number] | null;
}) {
  const imgRef = useRef<HTMLImageElement>(null);
  const [natural, setNatural] = useState<[number, number] | null>(null);
  const [dragStart, setDragStart] = useState<Point | null>(null);

  const toImage = (e: MouseEvent): Point | null => {
    const img = imgRef.current;
    if (!img || !natural) return null;
    const r = img.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * natural[0];
    const y = ((e.clientY - r.top) / r.height) * natural[1];
    return [Math.round(Math.max(0, Math.min(natural[0], x))), Math.round(Math.max(0, Math.min(natural[1], y)))];
  };

  const onClick = (e: MouseEvent) => {
    if (props.mode !== "polygon") return;
    const p = toImage(e);
    if (p) props.onChange([...props.value, p]);
  };
  const onDown = (e: MouseEvent) => {
    if (props.mode !== "rect") return;
    const p = toImage(e);
    if (p) {
      setDragStart(p);
      props.onChange([p, p]);
    }
  };
  const onMove = (e: MouseEvent) => {
    if (props.mode !== "rect" || !dragStart) return;
    const p = toImage(e);
    if (p) props.onChange([dragStart, p]);
  };

  const pts = props.mode === "rect" && props.value.length === 2
    ? (() => {
        const [[x1, y1], [x2, y2]] = props.value;
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]] as Point[];
      })()
    : props.value;

  return (
    <div className="region-picker">
      <img
        ref={imgRef}
        src={props.src}
        draggable={false}
        onLoad={(e) => {
          const size: [number, number] = [e.currentTarget.naturalWidth, e.currentTarget.naturalHeight];
          setNatural(size);
          props.onSize?.(size);
        }}
        onClick={onClick}
        onMouseDown={onDown}
        onMouseMove={onMove}
        onMouseUp={() => setDragStart(null)}
        alt="snapshot"
      />
      {natural && pts.length > 0 && (
        <svg viewBox={`0 0 ${natural[0]} ${natural[1]}`} preserveAspectRatio="none">
          {props.frame && (
            <rect
              className="zoom-frame"
              x={props.frame[0]}
              y={props.frame[1]}
              width={props.frame[2] - props.frame[0]}
              height={props.frame[3] - props.frame[1]}
            />
          )}
          <polygon points={pts.map((p) => p.join(",")).join(" ")} />
          {pts.map((p, i) => (
            <circle key={i} cx={p[0]} cy={p[1]} r={Math.max(3, natural[0] / 200)} />
          ))}
        </svg>
      )}
    </div>
  );
}
