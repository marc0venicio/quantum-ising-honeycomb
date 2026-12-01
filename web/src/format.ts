const nf = (d: number) =>
  new Intl.NumberFormat("pt-BR", { minimumFractionDigits: d, maximumFractionDigits: d });

export function fmt(x: number | null | undefined, digits = 4): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  return nf(digits).format(Math.abs(x) < 0.5 * 10 ** -digits ? 0 : x);
}
