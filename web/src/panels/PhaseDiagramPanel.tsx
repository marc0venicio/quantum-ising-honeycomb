import { api } from "../api";
import { COLORS, Plot } from "../Plot";
import { Tex, tfmt } from "../Tex";
import { useApi } from "../useApi";

export function PhaseDiagramPanel({ h, Omega }: { h: number; Omega: number }) {
  const { data, error, loading } = useApi("pd", (s) => api.phaseDiagram({ J: 1, points: 801 }, s), 0);
  if (error) return <p className="error">{error}</p>;
  if (!data) return <p className="muted">{loading ? "Calculando…" : ""}</p>;
  const { maximum: mx, omega_critical_h0: oc } = data;
  return (
    <>
      <Plot
        height={460}
        data={[
          {
            x: data.h_c, y: data.Omega_c, type: "scatter", mode: "lines", name: "linha de instabilidade",
            line: { color: COLORS.red, width: 2.5 }, fill: "tozerox", fillcolor: "rgba(180,35,42,0.10)",
            hovertemplate: "h/J = %{x:.4f}<br>Ω/J = %{y:.4f}<extra></extra>",
          },
          {
            x: [mx.h], y: [mx.Omega], type: "scatter", mode: "markers", name: "máximo de h_c",
            marker: { color: COLORS.red, size: 8 },
            hovertemplate: "h_c máx = %{x:.4f}J<br>em Ω = %{y:.4f}J<extra></extra>",
          },
          {
            x: [h], y: [Omega], type: "scatter", mode: "markers", name: "ponto escolhido",
            marker: { color: COLORS.blue, size: 12, symbol: "x" }, cliponaxis: false,
            hovertemplate: "h/J = %{x:.3f}<br>Ω/J = %{y:.3f}<extra></extra>",
          },
        ]}
        layout={{
          xaxis: { title: { text: "campo longitudinal h/J" }, range: [0, Math.max(3.6, h * 1.1)] },
          yaxis: { title: { text: "campo transverso Ω/J" }, range: [0, Math.max(3.5, Omega * 1.1)] },
          showlegend: false,
          annotations: [
            { x: 0.95, y: 1.0, text: "AF<br>(Néel inclinado)", showarrow: false, font: { color: COLORS.red, size: 14 } },
            { x: 2.9, y: 2.9, text: "P<br>(uniforme)", showarrow: false, font: { size: 14 } },
          ],
        }}
      />
      <p className="caption">
        Linha de instabilidade da fase de Néel obtida do ponto de sela de duas sub-redes:
      </p>
      <Tex display>{"h_c = zJc\\,(1 + s^2), \\qquad \\Omega_c = zJs^3, \\qquad z = 3."}</Tex>
      <p className="caption">
        Em <Tex>h = 0</Tex> a transição está em <Tex>{`\\Omega_c = ${tfmt(oc, 0)}J`}</Tex>; a linha é reentrante, com máximo{" "}
        <Tex>{`h_c = ${tfmt(mx.h, 3)}J`}</Tex> em <Tex>{`\\Omega = ${tfmt(mx.Omega, 3)}J`}</Tex>. O × marca os campos escolhidos à esquerda.
      </p>
    </>
  );
}
