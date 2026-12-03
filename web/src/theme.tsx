import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

// "Favo" design system: theme preference (claro / escuro / sistema), stored in
// localStorage and mirrored on <html data-theme>.  index.html sets the same
// attribute before the first paint, so there is no flash of the wrong theme.

export type Preference = "light" | "dark" | "system";
export type Resolved = "light" | "dark";

const KEY = "qih-theme";
const QUERY = "(prefers-color-scheme: dark)";

// Chart inks per theme.  Series slots are fixed: `a` = sub-rede A / grandeza
// alternada (cobre), `b` = sub-rede B / uniforme (turquesa), `c` = transversa
// (violeta).  Both triples pass the dataviz palette validator (lightness,
// chroma, CVD ΔE ≥ 11, contrast ≥ 3:1) on their own chart surface.
export const INK = {
  light: {
    a: "#c4501c", b: "#00909a", c: "#7048d0", neutral: "#7d776c",
    text: "#1d1b17", grid: "#e9e3d6", axis: "#9b9385", fillA: "rgba(196,80,28,0.10)", surface: "#fffdf8",
  },
  dark: {
    a: "#e8793a", b: "#20b2b8", c: "#9a7cf2", neutral: "#8b93a3",
    text: "#e6e9ef", grid: "#232b3a", axis: "#5c667a", fillA: "rgba(232,121,58,0.13)", surface: "#141a26",
  },
} as const;
export type Series = "a" | "b" | "c" | "neutral";

function readPreference(): Preference {
  try {
    const v = localStorage.getItem(KEY);
    if (v === "light" || v === "dark" || v === "system") return v;
  } catch {
    /* storage blocked */
  }
  return "system";
}

interface Ctx {
  preference: Preference;
  resolved: Resolved;
  setPreference: (p: Preference) => void;
}
const ThemeContext = createContext<Ctx>({ preference: "system", resolved: "light", setPreference: () => {} });

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [preference, setPreference] = useState<Preference>(readPreference);
  const [systemDark, setSystemDark] = useState(() => window.matchMedia(QUERY).matches);

  useEffect(() => {
    const m = window.matchMedia(QUERY);
    const on = (e: MediaQueryListEvent) => setSystemDark(e.matches);
    m.addEventListener("change", on);
    return () => m.removeEventListener("change", on);
  }, []);

  const resolved: Resolved = preference === "system" ? (systemDark ? "dark" : "light") : preference;

  useEffect(() => {
    document.documentElement.dataset.theme = resolved;
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", resolved === "dark" ? "#0d121c" : "#f3eee3");
  }, [resolved]);

  useEffect(() => {
    try {
      localStorage.setItem(KEY, preference);
    } catch {
      /* storage blocked */
    }
  }, [preference]);

  return <ThemeContext.Provider value={{ preference, resolved, setPreference }}>{children}</ThemeContext.Provider>;
}

export const useTheme = () => useContext(ThemeContext);

const OPTIONS: { id: Preference; label: string; icon: ReactNode }[] = [
  {
    id: "light",
    label: "Tema claro",
    icon: (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <circle cx="12" cy="12" r="4.2" />
        <path d="M12 2.5v2.6M12 18.9v2.6M2.5 12h2.6M18.9 12h2.6M5.3 5.3l1.8 1.8M16.9 16.9l1.8 1.8M5.3 18.7l1.8-1.8M16.9 7.1l1.8-1.8" />
      </svg>
    ),
  },
  {
    id: "system",
    label: "Seguir o sistema",
    icon: (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M12 3.2 19.6 7.6v8.8L12 20.8 4.4 16.4V7.6Z" />
        <path d="M12 3.2v17.6" />
        <path d="M12 3.2 19.6 7.6v8.8L12 20.8Z" className="fill" />
      </svg>
    ),
  },
  {
    id: "dark",
    label: "Tema escuro",
    icon: (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M19.5 14.6A8 8 0 0 1 9.4 4.5a8 8 0 1 0 10.1 10.1Z" />
      </svg>
    ),
  },
];

export function ThemeSwitch() {
  const { preference, setPreference } = useTheme();
  return (
    <div className="theme-switch" role="radiogroup" aria-label="Tema">
      {OPTIONS.map((o) => (
        <button
          key={o.id}
          type="button"
          role="radio"
          aria-checked={preference === o.id}
          title={o.label}
          aria-label={o.label}
          onClick={() => setPreference(o.id)}
        >
          {o.icon}
        </button>
      ))}
    </div>
  );
}
