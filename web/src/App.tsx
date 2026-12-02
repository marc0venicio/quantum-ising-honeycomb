import { useState, type ReactNode } from "react";
import { api } from "./api";
import { fmt } from "./format";
import { DispersionPanel } from "./panels/DispersionPanel";
import { PhaseDiagramPanel } from "./panels/PhaseDiagramPanel";
import { ScanPanel } from "./panels/ScanPanel";
import { ThermoPanel } from "./panels/ThermoPanel";
import { Tex } from "./Tex";
import { useApi } from "./useApi";

const TABS = [
  { id: "diagram", label: "Diagrama de fases" },
  { id: "scan", label: "Magnetizações × Ω" },
  { id: "dispersion", label: "Dispersão" },
  { id: "thermo", label: "Termodinâmica" },
] as const;
type Tab = (typeof TABS)[number]["id"];

function Field({ label, value, set, max }: { label: ReactNode; value: number; set: (v: number) => void; max: number }) {
  return (
    <div className="field">
      <label>
        <span>{label}</span>
        <input
          type="number" min={0} max={50} step={0.01} value={value}
          onChange={(e) => { const v = parseFloat(e.target.value); if (Number.isFinite(v) && v >= 0) set(v); }}
        />
      </label>
      <input type="range" min={0} max={max} step={0.01} value={Math.min(value, max)} onChange={(e) => set(+e.target.value)} aria-label="ajuste fino" />
    </div>
  );
}

export default function App() {
  const [h, setH] = useState(0);
  const [Omega, setOmega] = useState(1);
  const [tab, setTab] = useState<Tab>("diagram");
  const sp = useApi(`sp:${h}:${Omega}`, (s) => api.saddlePoint({ J: 1, h, Omega }, s), 150);
  const d = sp.data;

  return (
    <div className="app">
      <header>
        <h1>Ising quântico antiferromagnético na rede honeycomb</h1>
        <Tex display>{String.raw`\mathcal{H} = J\sum_{\langle i,j\rangle}\sigma^z_i\sigma^z_j \;-\; h\sum_i\sigma^z_i \;-\; \Omega\sum_i\sigma^x_i`}</Tex>
        <p>Integral de trajetória em estados coerentes de spin: ponto de sela + flutuações gaussianas</p>
      </header>

      <aside>
        <h2>Parâmetros</h2>
        <p className="muted small">Campos em unidades de <Tex>J</Tex> (<Tex>{"J = 1,\\ z = 3"}</Tex>).</p>
        <Field label={<><Tex>h/J</Tex> <small>longitudinal</small></>} value={h} set={setH} max={4} />
        <Field label={<><Tex>{"\\Omega/J"}</Tex> <small>transverso</small></>} value={Omega} set={setOmega} max={4} />

        <h2>Ponto de sela</h2>
        {sp.error && <p className="error">{sp.error}</p>}
        {d && (
          <div className={sp.loading ? "loading" : ""}>
            <p className={`phase ${d.phase}`}>{d.phase === "neel" ? "Fase AF (Néel inclinado)" : "Fase P (uniforme)"}</p>
            <table className="kv">
              <tbody>
                <tr><th><Tex>m_s</Tex></th><td>{fmt(d.m_staggered)}</td></tr>
                <tr><th><Tex>m</Tex></th><td>{fmt(d.m_uniform)}</td></tr>
                <tr><th><Tex>m^x</Tex></th><td>{fmt(d.m_transverse)}</td></tr>
                <tr><th><Tex>{"\\theta_A,\\ \\theta_B"}</Tex> (rad)</th><td>{fmt(d.theta_A, 3)}, {fmt(d.theta_B, 3)}</td></tr>
                <tr><th>energia por sítio <Tex>{"E_0/N"}</Tex></th><td>{fmt(d.energy_per_site)} <Tex>J</Tex></td></tr>
                <tr><th>gap <Tex>\Delta</Tex></th><td>{fmt(d.gap)} <Tex>J</Tex></td></tr>
                <tr><th>estável</th><td>{d.stable && d.is_local_minimum ? "sim" : "não"}</td></tr>
              </tbody>
            </table>
          </div>
        )}
      </aside>

      <main>
        <nav role="tablist">
          {TABS.map((t) => (
            <button key={t.id} role="tab" aria-selected={tab === t.id} className={tab === t.id ? "active" : ""} onClick={() => setTab(t.id)}>
              {t.label}
            </button>
          ))}
        </nav>
        <section>
          {tab === "diagram" && <PhaseDiagramPanel h={h} Omega={Omega} />}
          {tab === "scan" && <ScanPanel h={h} Omega={Omega} />}
          {tab === "dispersion" && <DispersionPanel h={h} Omega={Omega} />}
          {tab === "thermo" && <ThermoPanel h={h} Omega={Omega} />}
        </section>
      </main>

      <footer>
        Framework <code>qih</code> · cálculos executados no servidor via API · código aberto
      </footer>
    </div>
  );
}
