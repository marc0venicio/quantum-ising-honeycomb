import { lazy, Suspense, useState, type CSSProperties, type ReactNode } from "react";
import { api, type SaddlePoint } from "./api";
import { CsvButton, fnum, type Cell } from "./csv";
import { fmt } from "./format";
import { DispersionPanel } from "./panels/DispersionPanel";
import { PhaseDiagramPanel } from "./panels/PhaseDiagramPanel";
import { ScanPanel } from "./panels/ScanPanel";
import { ThermoPanel } from "./panels/ThermoPanel";
import { Tex } from "./Tex";
import { ThemeSwitch } from "./theme";
import { Lattice, Mark } from "./ui";
import { useApi } from "./useApi";

// three.js is only downloaded when the 3D tab is opened.
const Lattice3DPanel = lazy(() => import("./panels/Lattice3DPanel").then((m) => ({ default: m.Lattice3DPanel })));


// Tabs marked `appendix` are complementary material: they are not part of the
// results of the monograph.
const TABS = [
  { id: "diagram", label: "Diagrama de fases" },
  { id: "scan", label: "Magnetizações × Ω" },
  { id: "dispersion", label: "Dispersão" },
  { id: "lattice3d", label: "Animação 3D" },
  { id: "thermo", label: "Apêndice", title: "Material complementar: termodinâmica em temperatura finita", appendix: true },
] as const;
type Tab = (typeof TABS)[number]["id"];

function Field({ label, hint, value, set, max }: { label: ReactNode; hint: string; value: number; set: (v: number) => void; max: number }) {
  const pct = (Math.min(value, max) / max) * 100;
  return (
    <div className="field">
      <label>
        <span className="field-label">{label} <small>{hint}</small></span>
        <input
          type="number" min={0} max={50} step={0.01} value={value}
          onChange={(e) => { const v = parseFloat(e.target.value); if (Number.isFinite(v) && v >= 0) set(v); }}
        />
      </label>
      <input
        type="range" min={0} max={max} step={0.01} value={Math.min(value, max)}
        onChange={(e) => set(+e.target.value)} aria-label="ajuste fino"
        style={{ "--pct": `${pct}%` } as CSSProperties}
      />
      <div className="ticks" aria-hidden="true">
        {Array.from({ length: max + 1 }, (_, i) => <span key={i}>{i}</span>)}
      </div>
    </div>
  );
}

function saddleRows(d: SaddlePoint): [string, Cell][] {
  return [
    ...Object.entries(d.parameters).map(([k, v]) => [k, v] as [string, Cell]),
    ["phase", d.phase],
    ["theta_A_rad", d.theta_A],
    ["theta_B_rad", d.theta_B],
    ["m_A", d.m_A],
    ["m_B", d.m_B],
    ["m_uniform", d.m_uniform],
    ["m_staggered", d.m_staggered],
    ["m_transverse", d.m_transverse],
    ["energy_per_site_over_J", d.energy_per_site],
    ["gap_over_J", d.gap],
    ["converged", d.converged],
    ["is_local_minimum", d.is_local_minimum],
    ["stable", d.stable],
    ["omega_critical_h0_over_J", d.omega_critical_h0],
  ];
}

export default function App() {
  const [h, setH] = useState(0);
  const [Omega, setOmega] = useState(1);
  const [tab, setTab] = useState<Tab>("diagram");
  // While the 3D tab animates the fields, the saddle point is not requested
  // frame by frame: only the final fields are computed.
  const [animating, setAnimating] = useState(false);
  const sp = useApi(animating ? null : `sp:${h}:${Omega}`, (s) => api.saddlePoint({ J: 1, h, Omega }, s), 150);
  const d = sp.data;

  return (
    <div className="shell">
      <div className="topbar">
        <div className="brand">
          <Mark />
          <span className="brand-name">qih</span>
          <span className="brand-sub">laboratório interativo</span>
        </div>
        <ThemeSwitch />
      </div>

      <header className="hero">
        <Lattice />
        <p className="eyebrow">Integral de trajetória em estados coerentes de spin · ponto de sela + flutuações gaussianas</p>
        <h1>Ising quântico antiferromagnético <em>na rede honeycomb</em></h1>
        <div className="formula">
          <Tex display>{String.raw`\mathcal{H} = J\sum_{\langle i,j\rangle}\sigma^z_i\sigma^z_j \;-\; h\sum_i\sigma^z_i \;-\; \Omega\sum_i\sigma^x_i`}</Tex>
        </div>
      </header>

      <div className="app">
        <aside>
          <section className="console">
            <h2><span className="num">01</span>Parâmetros</h2>
            <p className="muted small">Campos em unidades de <Tex>J</Tex>, com <Tex>{"J = 1"}</Tex> e <Tex>{"z = 3"}</Tex>.</p>
            <Field label={<Tex>h/J</Tex>} hint="longitudinal" value={h} set={setH} max={4} />
            <Field label={<Tex>{"\\Omega/J"}</Tex>} hint="transverso" value={Omega} set={setOmega} max={4} />
          </section>

          <section className="console">
            <div className="console-head">
              <h2><span className="num">02</span>Ponto de sela</h2>
              <CsvButton
                disabled={!d}
                filename={`qih_ponto-de-sela_h${fnum(d?.parameters.h ?? h)}_Omega${fnum(d?.parameters.Omega ?? Omega)}.csv`}
                columns={() => {
                  const rows = saddleRows(d!);
                  return [
                    { header: "quantity", values: rows.map((r) => r[0]) },
                    { header: "value", values: rows.map((r) => r[1]) },
                  ];
                }}
              />
            </div>
            {sp.error && <p className="error">{sp.error}</p>}
            {d && (
              <div className={sp.loading ? "loading" : ""}>
                <div className={`phase ${d.phase}`}>
                  <span className="hex" aria-hidden="true">{d.phase === "neel" ? "AF" : "P"}</span>
                  <span>
                    <b>{d.phase === "neel" ? "Fase antiferromagnética" : "Fase paramagnética"}</b>
                    <small>{d.phase === "neel" ? "Néel inclinado, duas sub-redes" : "uniforme, sub-redes iguais"}</small>
                  </span>
                </div>
                <table className="kv">
                  <tbody>
                    <tr><th><Tex>m_s</Tex> <small>alternada</small></th><td>{fmt(d.m_staggered)}</td></tr>
                    <tr><th><Tex>m</Tex> <small>uniforme</small></th><td>{fmt(d.m_uniform)}</td></tr>
                    <tr><th><Tex>m^x</Tex> <small>transversa</small></th><td>{fmt(d.m_transverse)}</td></tr>
                    <tr><th><Tex>{"\\theta_A,\\ \\theta_B"}</Tex> <small>rad</small></th><td>{fmt(d.theta_A, 3)}, {fmt(d.theta_B, 3)}</td></tr>
                    <tr><th><Tex>{"E_0/N"}</Tex> <small>energia por sítio</small></th><td>{fmt(d.energy_per_site)} <Tex>J</Tex></td></tr>
                    <tr><th><Tex>\Delta</Tex> <small>gap</small></th><td>{fmt(d.gap)} <Tex>J</Tex></td></tr>
                    <tr>
                      <th>estável</th>
                      <td><span className={`pill ${d.stable && d.is_local_minimum ? "yes" : "no"}`}>{d.stable && d.is_local_minimum ? "sim" : "não"}</span></td>
                    </tr>
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </aside>

        <main>
          <nav role="tablist" aria-label="Resultados">
            {TABS.map((t, i) => (
              <button key={t.id} role="tab" aria-selected={tab === t.id} title={"title" in t ? t.title : undefined} className={[tab === t.id && "active", "appendix" in t && "appendix"].filter(Boolean).join(" ")} onClick={() => setTab(t.id)}>
                <span className="num">{"appendix" in t ? "A" : String(i + 1).padStart(2, "0")}</span>
                {t.label}
              </button>
            ))}
          </nav>
          <section role="tabpanel">
            {tab === "diagram" && <PhaseDiagramPanel h={h} Omega={Omega} />}
            {tab === "scan" && <ScanPanel h={h} Omega={Omega} />}
            {tab === "dispersion" && <DispersionPanel h={h} Omega={Omega} />}
            {tab === "thermo" && <ThermoPanel h={h} Omega={Omega} />}
            {tab === "lattice3d" && (
              <Suspense fallback={<p className="status"><span className="spinner" aria-hidden="true" />Carregando a cena 3D…</p>}>
                <Lattice3DPanel h={h} Omega={Omega} setH={setH} setOmega={setOmega} saddle={d} onAnimating={setAnimating} />
              </Suspense>
            )}
          </section>
        </main>
      </div>

      <footer>
        <Mark size={18} />
        Framework <code>qih</code> · cálculos executados no servidor via API · dados exportáveis em CSV · código aberto
      </footer>
    </div>
  );
}
