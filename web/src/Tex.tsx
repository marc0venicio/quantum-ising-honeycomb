import katex from "katex";
import "katex/dist/katex.min.css";
import { useMemo } from "react";
import { fmt } from "./format";

// LaTeX rendered by KaTeX: inline by default, `display` for a centred block.
export function Tex({ children, display = false }: { children: string; display?: boolean }) {
  const html = useMemo(
    () => katex.renderToString(children, { displayMode: display, throwOnError: false, strict: "ignore" }),
    [children, display],
  );
  return display
    ? <div className="tex-display" dangerouslySetInnerHTML={{ __html: html }} />
    : <span dangerouslySetInnerHTML={{ __html: html }} />;
}

// `fmt` for use inside TeX: the Brazilian decimal comma without the extra space
// TeX puts after punctuation.
export const tfmt = (x: number | null | undefined, digits = 4) => fmt(x, digits).replace(",", "{,}").replace("—", "\\text{—}");
