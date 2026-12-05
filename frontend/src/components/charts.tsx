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
                  backgroundColor: positive ? "#E8590C" : "#1C7ED6",
                }}
              />
            </div>
            <span
              className={`w-12 text-right font-data-tabular text-[12px] ${
                positive ? "text-ball-deep" : "text-[#1864AB]"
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
        <PolarGrid stroke="#DDE2E9" />
        <PolarAngleAxis
          dataKey="axis"
          tick={{ fill: "#5B6579", fontSize: 12, fontFamily: "IBM Plex Sans" }}
        />
        <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
        {series.map((s, i) => (
          <Radar
            key={s.name}
            name={s.name}
            dataKey={`s${i}`}
            stroke={s.color}
            fill={s.color}
            fillOpacity={0.15}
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
        <CartesianGrid stroke="#E6E9EE" vertical={false} />
        <XAxis dataKey="label" tick={{ fill: "#5B6579", fontSize: 12 }} axisLine={{ stroke: "#DDE2E9" }} tickLine={false} />
        <YAxis reversed allowDecimals={false} tick={{ fill: "#5B6579", fontSize: 12 }} axisLine={false} tickLine={false} domain={[1, "auto"]} />
        <Tooltip
          contentStyle={{ background: "#FFFFFF", border: "1px solid #DDE2E9", borderRadius: 8, fontSize: 12, color: "#14213D" }}
          labelStyle={{ color: "#5B6579" }}
        />
        <Line name="Talento" dataKey="rank" stroke="#E8590C" strokeWidth={2} dot={{ r: 4, strokeWidth: 2, fill: "#fff" }} />
        <Line name="Mercado" dataKey="market_rank" stroke="#1C7ED6" strokeWidth={2} strokeDasharray="5 4" dot={{ r: 4, strokeWidth: 2, fill: "#fff" }} />
      </LineChart>
    </ResponsiveContainer>
  );
}
