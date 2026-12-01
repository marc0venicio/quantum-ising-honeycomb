// Typed client of the qih HTTP API (see api/app/schemas.py).

export type Num = number | null;

export interface SaddlePoint {
  parameters: Record<string, number>;
  phase: "neel" | "paramagnetic";
  theta_A: number;
  theta_B: number;
  m_A: number;
  m_B: number;
  m_uniform: number;
  m_staggered: number;
  m_transverse: number;
  energy_per_site: number;
  converged: boolean;
  is_local_minimum: boolean;
  gap: Num;
  stable: boolean;
  omega_critical_h0: number;
}

export interface PhaseDiagram {
  J: number;
  z: number;
  Omega_c: Num[];
  h_c: Num[];
  maximum: { Omega: number; h: number };
  omega_critical_h0: number;
}

export interface TransverseScan {
  J: number;
  h: number;
  Omega: Num[];
  m_staggered: Num[];
  m_uniform: Num[];
  m_transverse: Num[];
  energy_per_site: Num[];
  m_staggered_analytic: Num[] | null;
  converged: boolean[];
}

export interface Dispersion {
  parameters: Record<string, number>;
  distance: number[];
  omega_minus: Num[];
  omega_plus: Num[];
  labels: string[];
  tick_positions: number[];
  stable: boolean;
  gap: Num;
  high_symmetry: Record<string, { omega_minus: Num; omega_plus: Num }>;
}

export interface Thermodynamics {
  parameters: Record<string, number>;
  T: number[];
  m_s: Num[];
  m: Num[];
  chi_s: Num[];
  chi: Num[];
  u: Num[];
  c_v: Num[];
  S: Num[];
  f: Num[];
  saddle: Record<string, number>;
  grid_size: number;
  notes: string[];
}

export class ApiError extends Error {}

async function post<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const r = await fetch(`/api/${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* keep status text */
    }
    throw new ApiError(msg);
  }
  return (await r.json()) as T;
}

export const api = {
  saddlePoint: (b: { J: number; h: number; Omega: number }, s?: AbortSignal) =>
    post<SaddlePoint>("saddle-point", b, s),
  phaseDiagram: (b: { J: number; points?: number }, s?: AbortSignal) =>
    post<PhaseDiagram>("phase-diagram", b, s),
  transverseScan: (b: { J: number; h: number; points?: number; omega_max?: number }, s?: AbortSignal) =>
    post<TransverseScan>("transverse-scan", b, s),
  dispersion: (b: { J: number; h: number; Omega: number; points_per_segment?: number }, s?: AbortSignal) =>
    post<Dispersion>("dispersion", b, s),
  thermodynamics: (
    b: { J: number; h: number; Omega: number; t_min: number; t_max: number; points: number; grid_size: number },
    s?: AbortSignal,
  ) => post<Thermodynamics>("thermodynamics", b, s),
};
