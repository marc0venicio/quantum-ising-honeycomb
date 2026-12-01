import { useState } from "react";
import { api, Num, Thermodynamics } from "../api";
import { fmt } from "../format";
import { COLORS, Plot } from "../Plot";
import { useApi } from "../useApi";

const QUANTITIES: { key: keyof Thermodynamics; label: string; axis: string; color: string }[] = [
  { key: "m_s", label: "Magnetização alternada", axis: "m<sub>s</sub>", color: COLORS.red },
  { key: "m", label: "Magnetização uniforme", axis: "m", color: COLORS.blue },
  { key: "chi_s", label: "Susceptibilidade alternada", axis: "χ<sub>s</sub>J", color: COLORS.red },
  { key: "chi", label: "Susceptibilidade uniforme", axis: "χJ", color: COLORS.blue },
  { key: "u", label: "Energia interna", axis: "u/J", color: COLORS.green },
  { key: "c_v", label: "Calor específico", axis: "c<sub>v</sub>/k<sub>B</sub>", color: COLORS.green },
];

export function ThermoPanel({ h, Omega }: { h: number; Omega: number }) {
  const [tMax, setTMax] = useState(4);
  const [points, setPoints] = useState(150);
  const [grid, setGrid] = useState(128);
  const [request, setRequest] = useState<string | null>(null);
  const req = { J: 1, h, Omega, t_min: 0.02, t_max: tMax, points, grid_size: grid };
  const key = JSON.stringify(req);
  const { data, error, loading } = useApi(request, (s) => api.thermodynamics(JSON.parse(request!), s), 0);
  const stale = data && request !== key;

  return (
    <>
      <form
        className="toolbar"
        onSubmit={(e) => {
          e.preventDefault();
          setRequest(key);
        }}
      >
        <label>
          <span>T<sub>máx</sub>/J</span>
          <input type="number" min={0.1} max={20} step={0.1} value={tMax} onChange={(e) => setTMax(+e.target.value)} />
        </label>
        <label>
          pontos
          <input type="number" min={10} max={300} step={10} value={points} onChange={(e) => setPoints(+e.target.value)} />
        </label>
        <label>
          grade N (N² pontos k)
          <input type="number" min={16} max={200} step={8} value={grid} onChange={(e) => setGrid(+e.target.value)} />
        </label>
        <button type="submit" disabled={loading}>{loading ? "Calculando…" : "Calcular curvas"}</button>
        {stale && !loading && <span className="muted">os parâmetros mudaram; recalcule</span>}
      </form>
      {error && <p className="error">{error}</p>}
      {!data && !loading && !error && (
        <p className="muted">
          Escolha h e Ω à esquerda e clique em <b>Calcular curvas</b>. O cálculo leva alguns segundos.
        </p>
      )}
      {data && (
        <>
          <p className="muted small">
            Curvas para h = {fmt(data.parameters.h, 3)}J, Ω = {fmt(data.parameters.Omega, 3)}J; ponto de sela com
            m<sub>s</sub> = {fmt(data.saddle.m_staggered)}, grade {data.grid_size}².
          </p>
          <div className={loading ? "grid3 loading" : "grid3"}>
            {QUANTITIES.map((q) => (
              <figure key={q.key} className="card">
                <figcaption>{q.label}</figcaption>
                <Plot
                  height={260}
                  data={[{
                    x: data.T, y: data[q.key] as Num[], type: "scatter", mode: "lines",
                    line: { color: q.color, width: 2.2 },
                    hovertemplate: `k<sub>B</sub>T/J = %{x:.3f}<br>${q.axis} = %{y:.5f}<extra></extra>`,
                  }]}
                  layout={{
                    margin: { l: 58, r: 10, t: 8, b: 44 },
                    showlegend: false,
                    xaxis: { title: { text: "k<sub>B</sub>T/J" } },
                    yaxis: { title: { text: q.axis } },
                  }}
                />
              </figure>
            ))}
          </div>
          <ul className="notes">
            <li>O ponto de sela é resolvido em T = 0 e mantido fixo; a temperatura entra apenas pela ocupação de Bose dos modos gaussianos.</li>
            <li>A energia de ponto zero fica fora de u, m, m_s, χ e χ_s; c_v não depende dela.</li>
            <li>Neste esquema não há temperatura de Néel: m_s diminui com T mas não se anula.</li>
          </ul>
        </>
      )}
    </>
  );
}
