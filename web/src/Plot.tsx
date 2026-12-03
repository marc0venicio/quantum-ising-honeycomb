import Plotly from "plotly.js-basic-dist-min";
import createPlotlyComponent from "react-plotly.js/factory";
import { INK, useTheme } from "./theme";

const PlotlyComponent = createPlotlyComponent(Plotly);

// Colours in traces, shapes and annotations are written as theme tokens
// ("a", "b", "c", "neutral", "fillA") and resolved here for the current theme.
export const C = { a: "a", b: "b", c: "c", neutral: "neutral", fillA: "fillA" } as const;

interface Props {
  data: any[];
  layout?: Record<string, any>;
  height?: number;
}

const FONT = '"IBM Plex Sans", system-ui, sans-serif';
const MONO = '"JetBrains Mono Variable", ui-monospace, monospace';

// Thin wrapper: shared typography, Brazilian decimal separator, light/dark
// theme, responsive width.
export function Plot({ data, layout = {}, height = 380 }: Props) {
  const { resolved } = useTheme();
  const ink = INK[resolved] as Record<string, string>;
  const map = (c: unknown) => (typeof c === "string" && Object.prototype.hasOwnProperty.call(ink, c) ? ink[c] : c);
  const themed = data.map((t) => {
    const out = { ...t };
    if (t.line) out.line = { ...t.line, color: map(t.line.color) };
    if (t.marker) out.marker = { ...t.marker, color: map(t.marker.color), ...(t.marker.line ? { line: { ...t.marker.line, color: t.marker.line.color === "surface" ? ink.surface : map(t.marker.line.color) } } : {}) };
    if (t.fillcolor) out.fillcolor = map(t.fillcolor);
    return out;
  });
  const axis = (a: Record<string, any> = {}) => ({
    gridcolor: ink.grid,
    zerolinecolor: ink.grid,
    linecolor: ink.axis,
    tickcolor: ink.axis,
    tickfont: { family: MONO, size: 11.5 },
    mirror: true,
    ticks: "outside",
    ticklen: 4,
    ...a,
    title: { standoff: 10, ...(a.title ?? {}), font: { size: 12.5, ...(a.title?.font ?? {}) } },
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
        font: { family: FONT, size: 13, color: ink.text },
        hoverlabel: { font: { family: MONO, size: 12 }, bordercolor: ink.axis },
        separators: ",.",
        legend: { orientation: "h", y: -0.22, x: 0 },
        ...layout,
        xaxis: axis(layout.xaxis),
        yaxis: axis(layout.yaxis),
        annotations: (layout.annotations ?? []).map((a: any) => ({ ...a, arrowcolor: map(a.arrowcolor), font: { ...(a.font ?? {}), color: map(a.font?.color) ?? ink.text } })),
        shapes: (layout.shapes ?? []).map((s: any) => ({ ...s, line: { ...(s.line ?? {}), color: map(s.line?.color) ?? ink.text } })),
      }}
      config={{ displaylogo: false, responsive: true, toImageButtonOptions: { format: "svg" }, modeBarButtonsToRemove: ["select2d", "lasso2d"] }}
      onError={(e: unknown) => console.error("plotly", e)}
      useResizeHandler
      style={{ width: "100%" }}
    />
  );
}
