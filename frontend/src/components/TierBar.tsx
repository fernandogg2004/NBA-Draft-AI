import { pctInt } from "../lib/format";
import type { TierSlice } from "../lib/tiers";

/**
 * Outcome-tier distribution as a thin stacked bar (the design's mini-bar / the
 * larger detail bar). Widths are the tier probabilities.
 */
export function TierBar({
  slices,
  height = 6,
  showLabels = false,
}: {
  slices: TierSlice[];
  height?: number;
  showLabels?: boolean;
}) {
  return (
    <div className="w-full">
      <div
        className="flex w-full overflow-hidden rounded-full bg-surface-container-highest"
        style={{ height }}
      >
        {slices.map((s) => (
          <div
            key={s.key}
            style={{ width: `${s.prob * 100}%`, backgroundColor: s.color, opacity: 0.85 }}
            title={`${s.label}: ${pctInt(s.prob)}`}
          />
        ))}
      </div>
      {showLabels && (
        <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1">
          {slices.map((s) => (
            <div key={s.key} className="flex items-center gap-1.5">
              <span
                className="inline-block h-1.5 w-1.5 rounded-full"
                style={{ backgroundColor: s.color }}
              />
              <span className="font-label-caps text-[10px] text-on-surface-variant">
                {s.label}
              </span>
              <span className="font-data-tabular text-[11px] text-on-surface">{pctInt(s.prob)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
