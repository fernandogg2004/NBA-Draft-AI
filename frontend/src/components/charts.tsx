import {
  CartesianGrid,
  Line,
  LineChart,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export interface ShapItem {
  label: string;
  value: number;
  hint?: string;
}

/**
 * Horizontal SHAP contribution bars, diverging from a center axis: positive
 * contributions in orange (right), negative in blue (left). Thin (8px) per spec.
 */
export function ShapBars({ items, digits = 2 }: { items: ShapItem[]; digits?: number }) {
  const max = Math.max(1e-6, ...items.map((i) => Math.abs(i.value)));
  return (
    <div className="space-y-3">
      {items.map((it) => {
        const w = (Math.abs(it.value) / max) * 50; // half-width percent
        const positive = it.value >= 0;
        return (
          <div key={it.label} className="flex items-center gap-3">
            <span className="w-44 shrink-0 truncate font-body-sm text-[13px] text-on-surface-variant" title={it.hint}>
              {it.label}
            </span>
            <div className="relative h-2 flex-1">
              {/* center line */}
              <div className="absolute left-1/2 top-0 h-full w-px bg-outline-variant" />
              <div
                className="absolute top-0 h-full rounded-full"
                style={{
                  width: `${w}%`,
                  left: positive ? "50%" : `${50 - w}%`,
                  backgroundColor: positive ? "#ff6a2c" : "#4f8cff",
                  opacity: 0.9,
                }}
              />
            </div>
            <span
              className={`w-12 text-right font-data-tabular text-[12px] ${
                positive ? "text-brand-orange" : "text-brand-blue"
              }`}
            >
              {it.value >= 0 ? "+" : ""}
              {it.value.toFixed(digits)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export interface RadarSeries {
  name: string;
  color: string;
  values: Record<string, number>;
}

/**
 * Skill radar. Each series is a named profile over the same axes; current player
 * uses an orange stroke over a translucent blue fill per the design spec.
 */
export function SkillRadar({
  axes,
  series,
  height = 260,
}: {
  axes: string[];
  series: RadarSeries[];
  height?: number;
}) {
  // dataKeys are positional: player names contain dots ("Jr.") that recharts reads as paths.
  const data = axes.map((axis) => {
    const row: Record<string, number | string> = { axis };
    series.forEach((s, i) => (row[`s${i}`] = s.values[axis] ?? 0));
    return row;
  });
  return (
    <ResponsiveContainer width="100%" height={height}>
      <RadarChart data={data} outerRadius="72%">
        <PolarGrid stroke="#32353a" />
        <PolarAngleAxis
          dataKey="axis"
          tick={{ fill: "#a98a7f", fontSize: 11, fontFamily: "Inter" }}
        />
        <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
        {series.map((s, i) => (
          <Radar
            key={s.name}
            name={s.name}
            dataKey={`s${i}`}
            stroke={s.color}
            fill={s.color}
            fillOpacity={0.25}
            strokeWidth={2}
          />
        ))}
      </RadarChart>
    </ResponsiveContainer>
  );
}

/** Board rank over the season's snapshots (rank 1 at the top). */
export function RankHistory({
  points,
  height = 180,
}: {
  points: { date: string; rank: number; market_rank: number }[];
  height?: number;
}) {
  const data = points.map((p) => ({ ...p, label: p.date.slice(5) }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
        <CartesianGrid stroke="#32353a" strokeDasharray="3 3" />
        <XAxis dataKey="label" tick={{ fill: "#a98a7f", fontSize: 11 }} />
        <YAxis reversed allowDecimals={false} tick={{ fill: "#a98a7f", fontSize: 11 }} domain={[1, "auto"]} />
        <Tooltip
          contentStyle={{ background: "#1d2025", border: "1px solid #5a4139", fontSize: 12 }}
          labelStyle={{ color: "#e1e2e9" }}
        />
        <Line name="Talento" dataKey="rank" stroke="#ff6a2c" strokeWidth={2} dot={{ r: 3 }} />
        <Line name="Mercado" dataKey="market_rank" stroke="#4f8cff" strokeWidth={2} dot={{ r: 3 }} />
      </LineChart>
    </ResponsiveContainer>
  );
}
