/** Small display formatters shared across screens. */


/** 0..1 probability -> integer percent ("<1%" for tiny non-zero values). */
export const pctInt = (v: number): string => {
  const p = v * 100;
  if (p > 0 && p < 1) return "<1%";
  return `${Math.round(p)}%`;
};

/** 0..1 shooting rate -> ".587" style, or an em dash. */
export const rate3 = (v: number | null | undefined): string =>
  v == null || Number.isNaN(v) ? "—" : v.toFixed(3).replace(/^0/, "");

export const num = (v: number | null | undefined, digits = 1): string =>
  v == null || Number.isNaN(v) ? "—" : v.toFixed(digits);

/** Inches -> 6'8". */
export const height = (inches: number | null | undefined): string => {
  if (!inches) return "—";
  const ft = Math.floor(inches / 12);
  return `${ft}'${Math.round(inches - ft * 12)}"`;
};

const CLASS_NAMES = ["", "Freshman", "Sophomore", "Junior", "Senior", "5º año", "6º año"];
export const classYear = (y: number): string => CLASS_NAMES[Math.round(y)] ?? `${y}º`;


/** US dollars in millions, e.g. 12.3 M$. */
export const usdM = (v: number | null | undefined): string =>
  v == null ? "—" : `${(v / 1e6).toFixed(1)} M$`;
