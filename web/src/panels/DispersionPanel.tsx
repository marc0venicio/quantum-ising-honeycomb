import { api } from "../api";
import { fmt } from "../format";
import { COLORS, Plot } from "../Plot";
import { Tex } from "../Tex";
import { useApi } from "../useApi";

export function DispersionPanel({ h, Omega }: { h: number; Omega: number }) {
  const { data, error, loading } = useApi(
    `disp:${h}:${Omega}`,
    (s) => api.dispersion({ J: 1, h, Omega, points_per_segment: 150 }, s),
    200,
  );
  if (error) return <p className="error">{error}</p>;
  if (!data) return <p className="muted">{loading ? "Calculando…" : ""}</p>;
  const hover = "ω/J = %{y:.4f}<extra>%{fullData.name}</extra>";
  return (
    <>
      <div className={loading ? "plot loading" : "plot"}>
        <Plot
          height={420}
          data={[
            { x: data.distance, y: data.omega_plus, name: "ω₊", type: "scatter", mode: "lines", line: { color: COLORS.blue, width: 2.5 }, hovertemplate: hover },
            { x: data.distance, y: data.omega_minus, name: "ω₋", type: "scatter", mode: "lines", line: { color: COLORS.red, width: 2.5 }, hovertemplate: hover },
          ]}
          layout={{
            xaxis: { tickvals: data.tick_positions, ticktext: data.labels, showgrid: true, title: { text: "" } },
            yaxis: { title: { text: "energia de excitação ω/J" }, rangemode: "tozero" },
            legend: { orientation: "h", x: 1, xanchor: "right", y: 1.02, yanchor: "bottom" },
            margin: { l: 64, r: 16, t: 28, b: 40 },
          }}
        />
      </div>
      <table className="kv">
        <tbody>
          <tr><th>gap <Tex>{"\\Delta = \\min_{\\mathbf{k}}\\omega_-(\\mathbf{k})"}</Tex></th><td>{fmt(data.gap)} <Tex>J</Tex></td></tr>
          {Object.entries(data.high_symmetry).filter(([k]) => k !== "K′").map(([k, v]) => (
            <tr key={k}><th><Tex>{`\\omega_-,\\ \\omega_+ \\text{ em } ${k === "Γ" ? "\\Gamma" : k}`}</Tex></th><td>{fmt(v.omega_minus)}, {fmt(v.omega_plus)}</td></tr>
          ))}
          <tr><th>modos estáveis</th><td>{data.stable ? "sim" : "não"}</td></tr>
        </tbody>
      </table>
      <p className="caption">
        Ramos das flutuações gaussianas em torno do ponto de sela ao longo de <Tex>{"\\Gamma \\to K \\to M \\to \\Gamma"}</Tex>.
        Em <Tex>h = 0</Tex> o gap é <Tex>{"\\Delta = 2\\sqrt{9J^2 - \\Omega^2}"}</Tex> e os dois ramos se tocam em <Tex>K</Tex>, na
        energia <Tex>6J</Tex>.
      </p>
    </>
  );
}
