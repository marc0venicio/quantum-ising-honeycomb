import { api } from "../api";
import { COLORS, Plot } from "../Plot";
import { Tex, tfmt } from "../Tex";
import { useApi } from "../useApi";

export function ScanPanel({ h, Omega }: { h: number; Omega: number }) {
  const { data, error, loading } = useApi(`scan:${h}`, (s) => api.transverseScan({ J: 1, h, points: h === 0 ? 241 : 81 }, s), 300);
  if (error) return <p className="error">{error}</p>;
  if (!data) return <p className="muted">{loading ? "Calculando (com h > 0 leva alguns segundos)…" : ""}</p>;
  const traces: any[] = [
    { x: data.Omega, y: data.m_staggered, name: "m<sub>s</sub> (alternada)", line: { color: COLORS.red, width: 2.5 } },
    { x: data.Omega, y: data.m_uniform, name: "m (uniforme)", line: { color: COLORS.blue, width: 2 } },
    { x: data.Omega, y: data.m_transverse, name: "mˣ (transversa)", line: { color: COLORS.green, width: 2 } },
  ].map((t) => ({ ...t, type: "scatter", mode: "lines", hovertemplate: "Ω/J = %{x:.3f}<br>%{y:.5f}<extra>%{fullData.name}</extra>" }));
  return (
    <>
      {loading && <p className="muted small">Recalculando para h = {h.toLocaleString("pt-BR")}J (com h &gt; 0 leva alguns segundos)…</p>}
      <div className={loading ? "plot loading" : "plot"}>
        <Plot
          height={420}
          data={traces}
          layout={{
            xaxis: { title: { text: "campo transverso Ω/J" } },
            yaxis: { title: { text: "magnetização" }, range: [-0.02, 1.05] },
            shapes: [{ type: "line", x0: Omega, x1: Omega, y0: 0, y1: 1, yref: "paper", line: { color: COLORS.grey, dash: "dot", width: 1 } }],
          }}
        />
      </div>
      <p className="caption">
        Magnetizações do ponto de sela em função de <Tex>{"\\Omega"}</Tex>, para <Tex>{`h = ${tfmt(h, 2)}J`}</Tex>. Em <Tex>h = 0</Tex>,
      </p>
      <Tex display>{"m_s = \\sqrt{1 - \\left(\\frac{\\Omega}{3J}\\right)^{2}}"}</Tex>
      <p className="caption">
        e a transição é contínua em <Tex>{"\\Omega_c = 3J"}</Tex>. A linha pontilhada marca o <Tex>{"\\Omega"}</Tex> escolhido.
      </p>
    </>
  );
}
