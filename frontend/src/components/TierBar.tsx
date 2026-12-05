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
        className="flex w-full gap-[2px] overflow-hidden rounded-full bg-sheet-alt"
        style={{ height }}
      >
        {slices.map((s) => (
          <div
            key={s.key}
            style={{ width: `${s.prob * 100}%`, backgroundColor: s.color }}
            title={`${s.label}: ${pctInt(s.prob)}`}
          />
        ))}
      </div>
      {showLabels && (
        <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1">
          {slices.map((s) => (
            <div key={s.key} className="flex items-center gap-1.5">
              <span
                className="inline-block h-2 w-2 rounded-full ring-1 ring-line"
                style={{ backgroundColor: s.color }}
              />
              <span className="text-[12px] text-ink-2">
                {s.label}
              </span>
              <span className="text-[12px] font-semibold text-ink">{pctInt(s.prob)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
