import { useEffect, useRef, useState, type ReactNode } from "react";
import type { SaddlePoint } from "../api";
import { fmt } from "../format";
import { saddleAngles, type Angles } from "../lattice3d/saddle";
import { LatticeScene } from "../lattice3d/scene";
import { Tex } from "../Tex";
import { INK, useTheme } from "../theme";
import { Panel } from "../ui";

// Saddle-point angles (θ_A, θ_B) for the current fields: the API's, fetched by
// the sidebar once the fields settle, when they match; otherwise (during an
// animation, or while the request is in flight) the same two-sublattice
// minimum computed in the browser, which agrees with the API to ~1e-11 rad.
function anglesFor(h: number, Omega: number, saddle: SaddlePoint | null): Angles {
  if (saddle && saddle.parameters.h === h && saddle.parameters.Omega === Omega) return { A: saddle.theta_A, B: saddle.theta_B };
  return saddleAngles(h, Omega);
}

const STEPS: { title: string; h: number; Omega: number; body: ReactNode }[] = [
  {
    title: "Ising clássico",
    h: 0,
    Omega: 0,
    body: (
      <>
        Com <Tex>{"\\Omega = 0"}</Tex> só há <Tex>{"\\sigma^z"}</Tex>: é o Ising clássico. A rede honeycomb é bipartida (cada sítio{" "}
        <b className="ink-a">A</b> só tem vizinhos <b className="ink-b">B</b>, <Tex>z = 3</Tex>), então o estado de Néel satisfaz todas as
        ligações ao mesmo tempo: <b className="ink-a">A ↑</b>, <b className="ink-b">B ↓</b>, <Tex>{"m_s = 1"}</Tex> e energia{" "}
        <Tex>{"-3J/2"}</Tex> por sítio.
      </>
    ),
  },
  {
    title: "Liga o campo transverso",
    h: 0,
    Omega: 1.5,
    body: (
      <>
        O termo <Tex>{"-\\Omega\\sum_i\\sigma^x_i"}</Tex> não comuta com <Tex>{"\\sigma^z"}</Tex>: ele mistura <Tex>{"\\uparrow"}</Tex> e{" "}
        <Tex>{"\\downarrow"}</Tex>. No ponto de sela cada spin é um estado coerente que se inclina em direção a <Tex>x</Tex>, com{" "}
        <Tex>{"\\sin\\theta = \\Omega/3J"}</Tex>. A ordem alternada <Tex>{"m_s = \\cos\\theta"}</Tex> diminui e aparece{" "}
        <Tex>{"m^x = \\sin\\theta"}</Tex>. As ligações (mais apagadas) perdem correlação de Ising.
      </>
    ),
  },
  {
    title: "Ponto crítico (Ω = 3J)",
    h: 0,
    Omega: 3,
    body: (
      <>
        Em <Tex>{"\\Omega_c = zJ = 3J"}</Tex> os spins das duas sub-redes ficam paralelos a <Tex>x</Tex>: <Tex>{"m_s \\to 0"}</Tex>{" "}
        continuamente e o gap <Tex>{"\\Delta = 2\\sqrt{9J^2 - \\Omega^2}"}</Tex> se fecha. Acima de <Tex>{"\\Omega_c"}</Tex> a fase é
        paramagnética: todos os spins seguem o campo.
      </>
    ),
  },
  {
    title: "Com campo longitudinal",
    h: 2,
    Omega: 1,
    body: (
      <>
        Com <Tex>{"h \\neq 0"}</Tex> as sub-redes deixam de ser equivalentes: <b className="ink-a">A</b>, paralela a <Tex>h</Tex>, inclina
        menos e <b className="ink-b">B</b>, contrária, inclina mais, de modo que surge uma magnetização uniforme <Tex>{"m \\neq 0"}</Tex>. A
        fronteira <Tex>{"h_c(\\Omega)"}</Tex> é a linha reentrante da Fig. 1.
      </>
    ),
  },
];

export function Lattice3DPanel({
  h, Omega, setH, setOmega, saddle, onAnimating,
}: {
  h: number; Omega: number; setH: (v: number) => void; setOmega: (v: number) => void;
  saddle: SaddlePoint | null; onAnimating: (on: boolean) => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  const scene = useRef<LatticeScene | null>(null);
  const { resolved } = useTheme();
  const [failed, setFailed] = useState(false);
  const [rotate, setRotate] = useState(() => !window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const [step, setStep] = useState<number | null>(null);
  const [sweeping, setSweeping] = useState(false);
  const anim = useRef(0);
  const th = anglesFor(h, Omega, saddle);

  useEffect(() => {
    try {
      scene.current = new LatticeScene(host.current!, INK[resolved]);
    } catch (e) {
      console.error("webgl", e);
      setFailed(true);
    }
    return () => {
      cancelAnimationFrame(anim.current);
      onAnimating(false);
      scene.current?.dispose();
      scene.current = null;
    };
    // built once; theme changes go through setTheme below
  }, []);

  useEffect(() => scene.current?.setTheme(INK[resolved]), [resolved]);
  useEffect(() => scene.current?.setAngles(th.A, th.B), [th.A, th.B]);
  useEffect(() => scene.current?.setFields(h, Omega), [h, Omega]);
  useEffect(() => scene.current?.setAutoRotate(rotate), [rotate]);

  const round = (x: number) => Math.round(x * 100) / 100;
  const stop = () => {
    cancelAnimationFrame(anim.current);
    onAnimating(false);
    setSweeping(false);
  };

  // Ease the global fields to a preset (the sidebar follows).
  const goTo = (hT: number, OT: number, ms = 1400) => {
    stop();
    const h0 = h, O0 = Omega, t0 = performance.now();
    onAnimating(true);
    const tick = (now: number) => {
      const u = Math.min((now - t0) / ms, 1);
      const e = u < 0.5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2;
      setH(round(h0 + (hT - h0) * e));
      setOmega(round(O0 + (OT - O0) * e));
      if (u < 1) anim.current = requestAnimationFrame(tick);
      else onAnimating(false);
    };
    anim.current = requestAnimationFrame(tick);
  };

  // Sweep Ω from 0 to 3.6J at the current h.
  const sweep = () => {
    if (sweeping) return stop();
    stop();
    setStep(null);
    setSweeping(true);
    onAnimating(true);
    const t0 = performance.now(), ms = 9000, top = 3.6;
    const tick = (now: number) => {
      const u = Math.min((now - t0) / ms, 1);
      setOmega(round(top * u));
      if (u < 1) anim.current = requestAnimationFrame(tick);
      else { setSweeping(false); onAnimating(false); }
    };
    anim.current = requestAnimationFrame(tick);
  };

  const mA = Math.cos(th.A), mB = Math.cos(th.B);
  const ms = (mA - mB) / 2;
  const deg = (x: number) => `${fmt((x * 180) / Math.PI, 1)}°`;
  const neel = Math.abs(ms) > 1e-6;

  const actions = (
    <>
      <button type="button" className="btn-ghost" onClick={sweep} aria-pressed={sweeping}>
        <svg viewBox="0 0 24 24" aria-hidden="true">{sweeping ? <path d="M8 5v14M16 5v14" /> : <path d="M7 5l12 7-12 7Z" />}</svg>
        {sweeping ? "Parar" : "Varrer Ω"}
      </button>
      <button type="button" className="btn-ghost" onClick={() => setRotate((r) => !r)} aria-pressed={rotate}>
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 12a8 8 0 1 1-2.3-5.6M20 4v4h-4" /></svg>
        {rotate ? "Parar giro" : "Girar"}
      </button>
      <button type="button" className="btn-ghost" onClick={() => scene.current?.resetCamera()} title="Voltar a câmera à posição inicial">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12h4M16 12h4M12 4v4M12 16v4" /><circle cx="12" cy="12" r="2.5" /></svg>
        Câmera
      </button>
    </>
  );

  return (
    <Panel index="5" title="O campo transverso na rede honeycomb" actions={actions}>
      <div className="stage">
        <div ref={host} className="stage-canvas" aria-label="Animação 3D: spins da rede honeycomb no ponto de sela" role="img" />
        {failed && <p className="error stage-msg">Este navegador não conseguiu iniciar o WebGL.</p>}
        <div className="hud">
          <div><span>Ω/J</span><b>{fmt(Omega, 2)}</b></div>
          <div><span>h/J</span><b>{fmt(h, 2)}</b></div>
          <div><span className="ink-a">θ<sub>A</sub></span><b>{deg(th.A)}</b></div>
          <div><span className="ink-b">θ<sub>B</sub></span><b>{deg(th.B)}</b></div>
          <div><span>m<sub>s</sub></span><b>{fmt(ms, 3)}</b></div>
          <div className={`hud-phase ${neel ? "neel" : "para"}`}>{neel ? "fase AF" : "fase P"}</div>
        </div>
        <ul className="legend3d">
          <li><span className="dot s-a" />spin da sub-rede A</li>
          <li><span className="dot s-b" />spin da sub-rede B</li>
          <li><span className="chev s-c" />campo transverso Ω (eixo x)</li>
          <li><span className="chev s-n" />campo longitudinal h (eixo z)</li>
        </ul>
        <p className="stage-hint">arraste para girar · role para aproximar</p>
      </div>

      <ol className="steps" aria-label="Passo a passo">
        {STEPS.map((s, i) => (
          <li key={s.title}>
            <button
              type="button"
              className={step === i ? "active" : ""}
              aria-pressed={step === i}
              onClick={() => { setStep(i); goTo(s.h, s.Omega); }}
            >
              <span className="num">{String(i + 1).padStart(2, "0")}</span>
              {s.title}
            </button>
          </li>
        ))}
      </ol>
      <div className="step-body">
        {step === null ? (
          <p>
            Cada seta é o spin médio de um sítio no ponto de sela, <Tex>{"(\\sin\\theta,\\,0,\\,\\cos\\theta)"}</Tex>, com o eixo{" "}
            <Tex>z</Tex> na vertical e o campo transverso ao longo de <Tex>x</Tex>. Escolha um passo acima, use <b>Varrer Ω</b> ou mexa nos
            campos do painel de parâmetros: as setas seguem os ângulos <Tex>{"\\theta_A"}</Tex> e <Tex>{"\\theta_B"}</Tex> calculados.
          </p>
        ) : (
          <p>{STEPS[step].body}</p>
        )}
        <p className="muted small">
          As setas são o ponto de sela, não um instantâneo quântico: as flutuações gaussianas em torno dele não estão desenhadas. A
          opacidade das ligações acompanha a correlação de Ising <Tex>{"-\\cos\\theta_A\\cos\\theta_B"}</Tex>; os eixos de spin são
          desenhados sobre a rede apenas por conveniência. Durante as animações os ângulos são recalculados no navegador pela mesma minimização
          de duas sub-redes da API (os dois concordam a menos de <Tex>{"10^{-10}"}</Tex> rad).
        </p>
      </div>
    </Panel>
  );
}
