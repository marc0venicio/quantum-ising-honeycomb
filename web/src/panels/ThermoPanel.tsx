import { useState } from "react";
import { api, Num, Thermodynamics } from "../api";
import { CsvButton, fnum } from "../csv";
import { C, Plot } from "../Plot";
import { Tex, tfmt } from "../Tex";
import { Panel, Status } from "../ui";
import { useApi } from "../useApi";

const QUANTITIES: { key: keyof Thermodynamics; label: string; axis: string; color: string }[] = [
  { key: "m_s", label: "Magnetização alternada", axis: "m<sub>s</sub>", color: C.a },
  { key: "m", label: "Magnetização uniforme", axis: "m", color: C.b },
  { key: "chi_s", label: "Susceptibilidade alternada", axis: "χ<sub>s</sub>J", color: C.a },
  { key: "chi", label: "Susceptibilidade uniforme", axis: "χJ", color: C.b },
  { key: "u", label: "Energia interna", axis: "u/J", color: C.c },
  { key: "c_v", label: "Calor específico", axis: "c<sub>v</sub>/k<sub>B</sub>", color: C.c },
];

const EXPORT: [keyof Thermodynamics, string][] = [
  ["m_s", "m_staggered"],
  ["m", "m_uniform"],
  ["chi_s", "chi_staggered_times_J"],
  ["chi", "chi_uniform_times_J"],
  ["u", "u_over_J"],
  ["c_v", "c_v_over_kB"],
  ["S", "S_over_kB"],
  ["f", "f_over_J"],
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

  const csv = (
    <CsvButton
      disabled={!data}
      filename={data ? `qih_termodinamica_h${fnum(data.parameters.h)}_Omega${fnum(data.parameters.Omega)}_N${data.grid_size}.csv` : ""}
      columns={() =>
        data
          ? [
              { header: "kBT_over_J", values: data.T },
              ...EXPORT.map(([key, header]) => ({ header, values: data[key] as Num[] })),
            ]
          : []
      }
    />
  );

  return (
    <Panel index="A.1" title="Apêndice: termodinâmica das flutuações gaussianas" actions={csv}>
      <p className="appendix-note">
        Material complementar: a monografia trata só o estado fundamental, <Tex>T = 0</Tex>. Estas curvas estendem o mesmo cálculo gaussiano a
        temperatura finita e valem em baixa temperatura, abaixo da escala do gap.
      </p>
      <form
        className="toolbar"
        onSubmit={(e) => {
          e.preventDefault();
          setRequest(key);
        }}
      >
        <label>
          <span><Tex>{"T_{\\text{máx}}/J"}</Tex></span>
          <input type="number" min={0.1} max={20} step={0.1} value={tMax} onChange={(e) => setTMax(+e.target.value)} />
        </label>
        <label>
          pontos
          <input type="number" min={10} max={300} step={10} value={points} onChange={(e) => setPoints(+e.target.value)} />
        </label>
        <label>
          <span>grade <Tex>N</Tex> (<Tex>{"N^2"}</Tex> pontos <Tex>{"\\mathbf{k}"}</Tex>)</span>
          <input type="number" min={16} max={200} step={8} value={grid} onChange={(e) => setGrid(+e.target.value)} />
        </label>
        <button type="submit" className="btn-primary" disabled={loading}>
          {loading && <span className="spinner" aria-hidden="true" />}
          {loading ? "Calculando…" : "Calcular curvas"}
        </button>
        {stale && !loading && <span className="stale">os parâmetros mudaram — recalcule</span>}
      </form>
      {error && <p className="error">{error}</p>}
      {!data && !loading && !error && (
        <Status>
          Escolha <Tex>h</Tex> e <Tex>{"\\Omega"}</Tex> no painel de parâmetros e clique em <b>Calcular curvas</b>. O cálculo leva alguns segundos.
        </Status>
      )}
      {data && (
        <>
          <p className="muted small">
            Curvas para <Tex>{`h = ${tfmt(data.parameters.h, 3)}J,\\ \\Omega = ${tfmt(data.parameters.Omega, 3)}J`}</Tex>; ponto de sela com{" "}
            <Tex>{`m_s = ${tfmt(data.saddle.m_staggered)}`}</Tex>, grade <Tex>{`${data.grid_size}^2`}</Tex>.
          </p>
          <div className={loading ? "grid3 loading" : "grid3"}>
            {QUANTITIES.map((q) => (
              <figure key={q.key} className="card">
                <figcaption><span className={`dot s-${q.color}`} aria-hidden="true" />{q.label}</figcaption>
                <Plot
                  height={260}
                  data={[{
                    x: data.T, y: data[q.key] as Num[], type: "scatter", mode: "lines",
                    line: { color: q.color, width: 2 },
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
            <li>O ponto de sela é resolvido em <Tex>T = 0</Tex> e mantido fixo; a temperatura entra apenas pela ocupação de Bose <Tex>{"n_B(\\omega) = 1/(e^{\\omega/k_BT} - 1)"}</Tex> dos modos gaussianos.</li>
            <li>A energia de ponto zero fica fora de <Tex>{"u,\\ m,\\ m_s,\\ \\chi"}</Tex> e <Tex>{"\\chi_s"}</Tex>; <Tex>c_v</Tex> não depende dela.</li>
            <li>Neste esquema não há temperatura de Néel: <Tex>m_s</Tex> diminui com <Tex>T</Tex> mas não se anula.</li>
          </ul>
        </>
      )}
    </Panel>
  );
}
