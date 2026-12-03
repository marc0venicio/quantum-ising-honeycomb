import type { ReactNode } from "react";

// Shared building blocks of the "Favo" design system.

// Brand mark: one hexagon of the honeycomb lattice with its two sub-redes,
// A (cobre) and B (turquesa), alternating on the vertices like the Néel state.
export function Mark({ size = 34 }: { size?: number }) {
  const v = [0, 1, 2, 3, 4, 5].map((i) => {
    const t = (Math.PI / 3) * i - Math.PI / 2;
    return [16 + 11.5 * Math.cos(t), 16 + 11.5 * Math.sin(t)] as const;
  });
  return (
    <svg className="mark" width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <polygon points={v.map((p) => p.join(",")).join(" ")} className="mark-bond" />
      {v.map(([x, y], i) => (
        <circle key={i} cx={x} cy={y} r={3.3} className={i % 2 ? "mark-b" : "mark-a"} />
      ))}
    </svg>
  );
}

// Decorative honeycomb lattice for the page header: bonds plus the two
// sub-redes (A on one set of vertices, B on the other), tiled by an SVG pattern.
// Tile 3a × √3a with a = 14; vertices on the tile edge are drawn twice so the
// clipped halves meet.
export function Lattice() {
  const y = 12.124, H = 24.249;
  const A: [number, number][] = [[0, y], [42, y], [21, 0], [21, H]];
  const B: [number, number][] = [[7, 0], [7, H], [28, y]];
  return (
    <svg className="lattice" aria-hidden="true">
      <defs>
        <pattern id="honeycomb" width="42" height={H} patternUnits="userSpaceOnUse" patternTransform="scale(1.6)">
          <path d={`M0 ${y} L7 0 H21 L28 ${y} L21 ${H} H7 Z M28 ${y} H42`} className="lattice-bond" />
          {A.map(([cx, cy], i) => <circle key={`a${i}`} cx={cx} cy={cy} r="2.1" className="lattice-a" />)}
          {B.map(([cx, cy], i) => <circle key={`b${i}`} cx={cx} cy={cy} r="2.1" className="lattice-b" />)}
        </pattern>
      </defs>
      <rect width="100%" height="100%" fill="url(#honeycomb)" />
    </svg>
  );
}

// Card that frames one figure: eyebrow, title, actions on the right.
export function Panel({
  index,
  title,
  actions,
  children,
}: {
  index: string;
  title: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="panel">
      <div className="panel-head">
        <div>
          <span className="eyebrow">Fig. {index}</span>
          <h3>{title}</h3>
        </div>
        {actions && <div className="panel-actions">{actions}</div>}
      </div>
      {children}
    </div>
  );
}

export function Status({ loading, children }: { loading?: boolean; children?: ReactNode }) {
  return (
    <p className="status" aria-live="polite">
      {loading && <span className="spinner" aria-hidden="true" />}
      {children}
    </p>
  );
}
