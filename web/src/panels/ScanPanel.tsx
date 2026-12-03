import { api } from "../api";
import { CsvButton, fnum, type Column } from "../csv";
import { C, Plot } from "../Plot";
import { Tex, tfmt } from "../Tex";
import { Panel, Status } from "../ui";
import { useApi } from "../useApi";

export function ScanPanel({ h, Omega }: { h: number; Omega: number }) {
  const { data, error, loading } = useApi(`scan:${h}`, (s) => api.transverseScan({ J: 1, h, points: h === 0 ? 241 : 81 }, s), 300);
  const traces: any[] = data
    ? [
        { x: data.Omega, y: data.m_staggered, name: "m<sub>s</sub> alternada", line: { color: C.a, width: 2.5 } },
        { x: data.Omega, y: data.m_uniform, name: "m uniforme", line: { color: C.b, width: 2 } },
        { x: data.Omega, y: data.m_transverse, name: "m<sup>x</sup> transversa", line: { color: C.c, width: 2 } },
      ].map((t) => ({ ...t, type: "scatter", mode: "lines", hovertemplate: "Ω/J = %{x:.3f}<br>%{y:.5f}<extra>%{fullData.name}</extra>" }))
    : [];
  const columns = (): Column[] => {
    const d = data!;
    const cols: Column[] = [
      { header: "Omega_over_J", values: d.Omega },
      { header: "m_staggered", values: d.m_staggered },
      { header: "m_uniform", values: d.m_uniform },
      { header: "m_transverse", values: d.m_transverse },
      { header: "energy_per_site_over_J", values: d.energy_per_site },
    ];
    if (d.m_staggered_analytic) cols.push({ header: "m_staggered_analytic", values: d.m_staggered_analytic });
    cols.push({ header: "converged", values: d.converged });
    return cols;
  };
  return (
    <Panel
      index="2"
      title="Magnetizações do ponto de sela em função de Ω"
      actions={<CsvButton disabled={!data} filename={`qih_magnetizacoes_h${fnum(data?.h ?? h)}.csv`} columns={columns} />}
    >
      {error && <p className="error">{error}</p>}
      {(loading || !data) && !error && (
        <Status loading={loading}>
          {data ? `Recalculando para h = ${h.toLocaleString("pt-BR")}J` : "Calculando"} (com h &gt; 0 leva alguns segundos)…
        </Status>
      )}
      {data && (
        <>
          <div className={loading ? "plot loading" : "plot"}>
            <Plot
              height={420}
              data={traces}
              layout={{
                xaxis: { title: { text: "campo transverso Ω/J" } },
                yaxis: { title: { text: "magnetização" }, range: [-0.02, 1.05] },
                legend: { orientation: "h", x: 1, xanchor: "right", y: 1.02, yanchor: "bottom" },
                margin: { l: 64, r: 16, t: 30, b: 52 },
                shapes: [{ type: "line", x0: Omega, x1: Omega, y0: 0, y1: 1, yref: "paper", line: { color: C.neutral, dash: "dot", width: 1.2 } }],
              }}
            />
          </div>
          <p className="caption">
            Magnetizações para <Tex>{`h = ${tfmt(data.h, 2)}J`}</Tex>. Em <Tex>h = 0</Tex>,
          </p>
          <Tex display>{"m_s = \\sqrt{1 - \\left(\\frac{\\Omega}{3J}\\right)^{2}}"}</Tex>
          <p className="caption">
            e a transição é contínua em <Tex>{"\\Omega_c = 3J"}</Tex>. A linha pontilhada marca o <Tex>{"\\Omega"}</Tex> escolhido.
          </p>
        </>
      )}
    </Panel>
  );
}
