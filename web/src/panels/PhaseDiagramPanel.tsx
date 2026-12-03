import { api } from "../api";
import { CsvButton } from "../csv";
import { C, Plot } from "../Plot";
import { Tex, tfmt } from "../Tex";
import { Panel, Status } from "../ui";
import { useApi } from "../useApi";

export function PhaseDiagramPanel({ h, Omega }: { h: number; Omega: number }) {
  const { data, error, loading } = useApi("pd", (s) => api.phaseDiagram({ J: 1, points: 801 }, s), 0);
  const actions = (
    <CsvButton
      disabled={!data}
      filename="qih_diagrama-de-fases.csv"
      columns={() => [
        { header: "h_c_over_J", values: data!.h_c },
        { header: "Omega_c_over_J", values: data!.Omega_c },
      ]}
    />
  );
  return (
    <Panel index="1" title="Diagrama de fases no plano (h, Ω)" actions={actions}>
      {error && <p className="error">{error}</p>}
      {!data && !error && <Status loading={loading}>Calculando…</Status>}
      {data && (
        <>
          <Plot
            height={460}
            data={[
              {
                x: data.h_c, y: data.Omega_c, type: "scatter", mode: "lines", name: "linha de instabilidade",
                line: { color: C.a, width: 2 }, fill: "tozerox", fillcolor: C.fillA,
                hovertemplate: "h/J = %{x:.4f}<br>Ω/J = %{y:.4f}<extra></extra>",
              },
              {
                x: [data.maximum.h], y: [data.maximum.Omega], type: "scatter", mode: "markers", name: "máximo de h_c",
                marker: { color: C.a, size: 9, line: { color: "surface", width: 2 } },
                hovertemplate: "h_c máx = %{x:.4f}J<br>em Ω = %{y:.4f}J<extra></extra>",
              },
              {
                x: [h], y: [Omega], type: "scatter", mode: "markers", name: "ponto escolhido",
                marker: { color: C.b, size: 13, symbol: "x-thin", line: { color: C.b, width: 3 } }, cliponaxis: false,
                hovertemplate: "h/J = %{x:.3f}<br>Ω/J = %{y:.3f}<extra></extra>",
              },
            ]}
            layout={{
              xaxis: { title: { text: "campo longitudinal h/J" }, range: [0, Math.max(3.6, h * 1.1)] },
              yaxis: { title: { text: "campo transverso Ω/J" }, range: [0, Math.max(3.5, Omega * 1.1)] },
              showlegend: false,
              annotations: [
                { x: 0.95, y: 1.0, text: "<b>AF</b><br>Néel inclinado", showarrow: false, font: { size: 13 } },
                { x: 2.9, y: 2.9, text: "<b>P</b><br>uniforme", showarrow: false, font: { size: 13 } },
                {
                  x: data.maximum.h, y: data.maximum.Omega, text: "máximo de h<sub>c</sub>", showarrow: true, arrowhead: 0,
                  ax: -34, ay: -34, arrowcolor: C.neutral, font: { size: 11.5 },
                },
              ],
            }}
          />
          <p className="caption">
            Linha de instabilidade da fase de Néel obtida do ponto de sela de duas sub-redes:
          </p>
          <Tex display>{"h_c = zJc\\,(1 + s^2), \\qquad \\Omega_c = zJs^3, \\qquad z = 3."}</Tex>
          <p className="caption">
            Em <Tex>h = 0</Tex> a transição está em <Tex>{`\\Omega_c = ${tfmt(data.omega_critical_h0, 0)}J`}</Tex>; a linha é reentrante, com máximo{" "}
            <Tex>{`h_c = ${tfmt(data.maximum.h, 3)}J`}</Tex> em <Tex>{`\\Omega = ${tfmt(data.maximum.Omega, 3)}J`}</Tex>. O × marca os campos escolhidos no painel de parâmetros.
          </p>
        </>
      )}
    </Panel>
  );
}
