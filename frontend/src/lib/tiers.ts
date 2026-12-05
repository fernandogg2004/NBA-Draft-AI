import { TIER_KEYS, TIER_LABELS, type Prospect, type TierKey } from "./types";

/** Hex per tier (matches tailwind `tier.*`). */
export const TIER_COLOR: Record<TierKey, string> = {
  none: "#E6E9EE",
  fringe: "#FFD8A8",
  rotation: "#FFA94D",
  starter: "#E8590C",
  star: "#8F3A08",
};

export interface TierSlice {
  key: TierKey;
  label: string;
  prob: number;
  color: string;
}

/** Tier distribution of a prospect, best tier first (the "none" mass is shown last). */
export function tierSlices(p: Prospect, includeNone = true): TierSlice[] {
  return [...TIER_KEYS]
    .reverse()
    .filter((k) => includeNone || k !== "none")
    .map((k) => ({ key: k, label: TIER_LABELS[k], prob: p[`p_${k}` as `p_${TierKey}`], color: TIER_COLOR[k] }));
}

/** The single most likely NBA-level tier (ignoring "none") for compact labels. */
export function likelyRole(p: Prospect): string {
  if (p.p_star >= 0.15) return "Potencial estrella";
  if (p.p_starter_plus >= 0.35) return "Titular probable";
  if (p.p_rotation_plus >= 0.4) return "Jugador de rotación";
  if (p.p_rotation_plus >= 0.15) return "Apuesta de rotación";
  return "Proyecto";
}
