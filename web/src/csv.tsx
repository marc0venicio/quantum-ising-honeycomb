// CSV export of what the panels plot.  Machine-friendly on purpose: comma as
// separator, point as decimal mark, full double precision, empty cell for a
// missing value (null/NaN), ASCII headers.  Pandas, NumPy, gnuplot and Origin
// read it as is; in a pt-BR spreadsheet use "Dados → Texto para colunas".

export type Cell = number | string | boolean | null | undefined;
export interface Column {
  header: string;
  values: readonly Cell[];
}

function cell(v: Cell): string {
  if (v === null || v === undefined) return "";
  if (typeof v === "number") return Number.isFinite(v) ? String(v) : "";
  if (typeof v === "boolean") return v ? "true" : "false";
  return /[",\n\r]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v;
}

export function toCsv(columns: readonly Column[]): string {
  const n = Math.max(0, ...columns.map((c) => c.values.length));
  const lines = [columns.map((c) => cell(c.header)).join(",")];
  for (let i = 0; i < n; i++) lines.push(columns.map((c) => cell(c.values[i])).join(","));
  return lines.join("\r\n") + "\r\n";
}

// Number for a file name: 1.5 -> "1.5", 0.123456 -> "0.1235".
export const fnum = (x: number) => String(+x.toFixed(4));

export function downloadCsv(filename: string, columns: readonly Column[]) {
  const blob = new Blob([toCsv(columns)], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function CsvButton({
  filename,
  columns,
  disabled,
  label = "CSV",
}: {
  filename: string;
  columns: () => readonly Column[];
  disabled?: boolean;
  label?: string;
}) {
  return (
    <button
      type="button"
      className="btn-ghost"
      disabled={disabled}
      onClick={() => downloadCsv(filename, columns())}
      title={`Exportar os dados em CSV (${filename})`}
    >
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M12 4v11M7.5 10.5 12 15l4.5-4.5M5 19.5h14" />
      </svg>
      {label}
    </button>
  );
}
