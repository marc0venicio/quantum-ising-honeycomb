import Plotly from "plotly.js-basic-dist-min";
import createPlotlyComponent from "react-plotly.js/factory";
import { useEffect, useState } from "react";

const PlotlyComponent = createPlotlyComponent(Plotly);

function useDark(): boolean {
  const q = "(prefers-color-scheme: dark)";
  const [dark, setDark] = useState(() => window.matchMedia(q).matches);
  useEffect(() => {
    const m = window.matchMedia(q);
    const on = (e: MediaQueryListEvent) => setDark(e.matches);
    m.addEventListener("change", on);
    return () => m.removeEventListener("change", on);
  }, []);
  return dark;
}

export const COLORS = {
  red: "#b4232a",
  blue: "#2b5fa8",
  green: "#2f7d4f",
  grey: "#7a7f87",
};

const COLORS_DARK: Record<string, string> = {
  "#b4232a": "#f0706f",
  "#2b5fa8": "#7aa7f0",
  "#2f7d4f": "#6fcf97",
  "#7a7f87": "#a3a8b0",
};

interface Props {
  data: any[];
  layout?: Record<string, any>;
  height?: number;
}

// Thin wrapper: shared typography, Brazilian decimal separator, light/dark
// theme, responsive width.  Colours in traces are remapped for dark mode.
export function Plot({ data, layout = {}, height = 380 }: Props) {
  const dark = useDark();
  const fg = dark ? "#d9dce1" : "#1f2328";
  const grid = dark ? "#33373d" : "#e6e8eb";
  const map = (c: unknown) => (dark && typeof c === "string" ? COLORS_DARK[c] ?? c : c);
  const themed = data.map((t) => {
    const out = { ...t };
    if (t.line) out.line = { ...t.line, color: map(t.line.color) };
    if (t.marker) out.marker = { ...t.marker, color: map(t.marker.color) };
    if (t.fillcolor && dark) out.fillcolor = "rgba(240,112,111,0.12)";
    return out;
  });
  const axis = (a: Record<string, any> = {}) => ({
    gridcolor: grid,
    zerolinecolor: grid,
    linecolor: fg,
    mirror: true,
    ticks: "outside",
    ...a,
  });
  return (
    <PlotlyComponent
      data={themed}
      layout={{
        height,
        autosize: true,
        margin: { l: 64, r: 16, t: layout.title ? 36 : 12, b: 52 },
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: { family: "Inter, system-ui, sans-serif", size: 13, color: fg },
        separators: ",.",
        legend: { orientation: "h", y: -0.22, x: 0 },
        ...layout,
        xaxis: axis(layout.xaxis),
        yaxis: axis(layout.yaxis),
        annotations: (layout.annotations ?? []).map((a: any) => ({ ...a, font: { ...(a.font ?? {}), color: map(a.font?.color) ?? fg } })),
        shapes: (layout.shapes ?? []).map((s: any) => ({ ...s, line: { ...(s.line ?? {}), color: map(s.line?.color) ?? fg } })),
      }}
      config={{ displaylogo: false, responsive: true, toImageButtonOptions: { format: "svg" } }}
      onError={(e: unknown) => console.error("plotly", e)}
      useResizeHandler
      style={{ width: "100%" }}
    />
  );
}
