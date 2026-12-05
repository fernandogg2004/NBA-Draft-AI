import type { ReactNode } from "react";
import { Icon } from "./Icon";

/** Card: a white sheet on the paper canvas, hairline border, no shadow. */
export function Card({
  children,
  className = "",
  padded = true,
}: {
  children: ReactNode;
  className?: string;
  padded?: boolean;
}) {
  return (
    <div
      className={`rounded-lg border border-line bg-sheet ${padded ? "p-5" : ""} ${className}`}
    >
      {children}
    </div>
  );
}

/** Section heading inside a card: sentence case, quiet weight. */
export function SectionLabel({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <h2 className={`text-[15px] font-semibold text-ink ${className}`}>{children}</h2>;
}

/** Small bordered chip (archetype tags etc.). */
export function Chip({
  children,
  tone = "neutral",
  className = "",
}: {
  children: ReactNode;
  tone?: "neutral" | "muted" | "primary";
  className?: string;
}) {
  const tones = {
    neutral: "bg-sheet-alt border-transparent text-ink",
    muted: "border-line text-ink-3",
    primary: "border-transparent bg-[#FFF0E6] text-ball-deep",
  } as const;
  return (
    <span
      className={`inline-block rounded-full border px-2 py-0.5 text-[11.5px] font-medium ${tones[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

/** A labeled metric tile. */
export function MetricTile({
  label,
  value,
  sub,
  accent = false,
}: {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  accent?: boolean;
}) {
  return (
    <div className="border-l-2 border-line pl-4">
      <p className="text-[13px] text-ink-2">{label}</p>
      <div
        className={`mt-1 font-display text-[40px] font-extrabold leading-none ${
          accent ? "text-ball" : "text-ink"
        }`}
      >
        {value}
      </div>
      {sub && <div className="mt-1.5 text-[12.5px] leading-snug text-ink-2">{sub}</div>}
    </div>
  );
}

export function Loading({ label = "Cargando…" }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 p-8 text-on-surface-variant">
      <Icon name="progress_activity" className="animate-spin" size={20} />
      <span className="font-body-sm">{label}</span>
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <Card className="flex items-center justify-between border-error/40 bg-error-container/10">
      <div className="flex items-center gap-3">
        <Icon name="error" className="text-error" size={22} />
        <div>
          <p className="font-body-sm font-semibold text-on-surface">No se pudieron cargar los datos</p>
          <p className="font-body-sm text-[13px] text-on-surface-variant">{message}</p>
          <p className="mt-1 text-[12px] text-ink-3">
            Comprueba que la API está en marcha: uvicorn api.main:app --reload
          </p>
        </div>
      </div>
      {onRetry && (
        <button
          onClick={onRetry}
          className="rounded-md border border-outline-variant px-3 py-1.5 font-label-caps text-label-caps text-on-surface hover:bg-surface-variant"
        >
          Reintentar
        </button>
      )}
    </Card>
  );
}

/** Page heading: condensed display title, a short plain explanation, optional art on the right. */
export function PageHeader({
  title,
  subtitle,
  actions,
  art,
}: {
  title: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  art?: ReactNode;
}) {
  return (
    <div className="flex items-end justify-between gap-6">
      <div className="min-w-0 max-w-[720px]">
        <h1 className="font-display text-[40px] font-extrabold leading-[0.95] text-ink md:text-[52px]">
          {title}
        </h1>
        {subtitle && <p className="mt-3 text-[15px] leading-relaxed text-ink-2">{subtitle}</p>}
        {actions && <div className="mt-4 flex flex-wrap items-center gap-2">{actions}</div>}
      </div>
      {art && <div className="hidden h-[120px] w-[200px] shrink-0 md:block">{art}</div>}
    </div>
  );
}

/** Segmented control (small set of mutually exclusive options). */
export function Segmented<T extends string>({
  value,
  options,
  onChange,
}: {
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
}) {
  return (
    <div className="inline-flex rounded-full bg-sheet-alt p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          onClick={() => onChange(o.value)}
          aria-pressed={value === o.value}
          className={`rounded-full px-3 py-1 text-[13px] font-medium transition-colors ${
            value === o.value ? "bg-sheet text-ink shadow-[0_1px_2px_rgba(20,33,61,0.12)]" : "text-ink-2 hover:text-ink"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** Percentile cell (0-100) tinted by strength, used for skill columns. */
export function PctCell({ value }: { value: number | null | undefined }) {
  if (value == null) return <span className="text-on-surface-variant/50">—</span>;
  const tone =
    value >= 80
      ? "font-semibold text-ball-deep"
      : value >= 60
        ? "text-ink"
        : value >= 35
          ? "text-ink-2"
          : "text-ink-3";
  return <span className={`text-[12.5px] ${tone}`}>{Math.round(value)}</span>;
}

/** Rank change vs the snapshot ~a week ago (positive = moved up the board). */
export function TrendBadge({ delta, since }: { delta: number | null; since: string | null }) {
  if (!since) return <span className="text-on-surface-variant/40">—</span>;
  if (delta == null)
    return (
      <span className="text-[11.5px] font-medium text-court" title={`Nuevo desde ${since}`}>
        nuevo
      </span>
    );
  if (delta === 0) return <span className="font-data-tabular text-[12px] text-on-surface-variant">=</span>;
  const up = delta > 0;
  return (
    <span
      className={`text-[12.5px] font-medium ${up ? "text-[#2B8A3E]" : "text-[#C92A2A]"}`}
      title={`Puesto ${up ? "ganado" : "perdido"} desde ${since}`}
    >
      {up ? "▲" : "▼"}
      {Math.abs(delta)}
    </span>
  );
}
