/**
 * Player illustrations, personalised from generic unDraw artwork (https://undraw.co, free
 * licence, no attribution required). No illustration depicts a real player: every prospect
 * gets the same generic athlete, dressed in his archetype's colour and wearing his board rank as
 * the jersey number; the full-body pose follows his profile (shooting vs. handling the ball).
 */
import { useMemo } from "react";
import avatarSvg from "../assets/illustrations/athlete-avatar.svg?raw";
import dribbleSvg from "../assets/illustrations/basketball-dribble.svg?raw";
import shotSvg from "../assets/illustrations/basketball-shot.svg?raw";
import { SKILL_KEYS, type SkillKey } from "../lib/types";

const UNDRAW_PRIMARY = /#6c63ff/gi;
const BALL = "#D9480F";

export const ARCHETYPE: Record<SkillKey, { label: string; color: string; tint: string }> = {
  scoring: { label: "Anotador", color: "#E8590C", tint: "#FFF0E6" },
  shooting: { label: "Tirador", color: "#1C7ED6", tint: "#E7F1FB" },
  playmaking: { label: "Creador", color: "#2B9348", tint: "#E8F4EB" },
  rebounding: { label: "Reboteador", color: "#7048E8", tint: "#EFEAFD" },
  rim_protection: { label: "Protector del aro", color: "#D6336C", tint: "#FBE9EF" },
  perimeter_defense: { label: "Defensor exterior", color: "#00A3A3", tint: "#E2F5F5" },
  size: { label: "Físico", color: "#C99700", tint: "#FBF4DE" },
};

type Skilled = { [K in `skill_${SkillKey}`]?: number | null };

/** Dominant skill = archetype (the profile's highest percentile). */
export function archetypeOf(p: Skilled): SkillKey {
  let best: SkillKey = "scoring";
  let top = -1;
  for (const k of SKILL_KEYS) {
    const v = p[`skill_${k}` as const] ?? -1;
    if (v > top) {
      top = v;
      best = k;
    }
  }
  return best;
}

function avatarMarkup(color: string, tint: string, number: number | null): string {
  // Crop to head and chest so the bust reads at table-row size.
  let s = avatarSvg
    .replace('viewBox="0 0 640 640"', 'viewBox="135 150 420 420"')
    .replace(UNDRAW_PRIMARY, color)
    .replace('fill="#f2f2f2"', `fill="${tint}"`);
  if (number != null) {
    // Jersey number on the chest, inside the circular crop.
    const label = String(number);
    const size = label.length > 2 ? 64 : 84;
    s = s.replace(
      "</svg>",
      `<text x="352" y="548" text-anchor="middle" font-family="Big Shoulders Display, sans-serif" font-weight="800" font-size="${size}" fill="#fff" opacity="0.95">${label}</text></svg>`,
    );
  }
  return s;
}

/** Circular bust with the jersey in archetype colour and the board rank as number. */
export function PlayerAvatar({
  player,
  number,
  size = 40,
  title,
}: {
  player: Skilled;
  number?: number | null;
  size?: number;
  title?: string;
}) {
  const arch = ARCHETYPE[archetypeOf(player)];
  const html = useMemo(
    () => avatarMarkup(arch.color, arch.tint, number ?? null),
    [arch.color, arch.tint, number],
  );
  return (
    <span
      className="player-art inline-block shrink-0 overflow-hidden rounded-full"
      style={{ width: size, height: size, backgroundColor: arch.tint }}
      role="img"
      aria-label={title ?? arch.label}
      title={title ?? arch.label}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}

/** Full-body pose: shooters, scorers and bigs at the rim; creators and defenders on the ball. */
export function PlayerPose({ player, className = "" }: { player: Skilled; className?: string }) {
  const key = archetypeOf(player);
  const arch = ARCHETYPE[key];
  const html = useMemo(() => {
    const handler = key === "playmaking" || key === "perimeter_defense";
    if (handler) {
      // The first primary-coloured element in this file is the ball.
      let n = 0;
      return dribbleSvg.replace(UNDRAW_PRIMARY, () => (n++ === 0 ? BALL : arch.color));
    }
    return shotSvg
      .replace(UNDRAW_PRIMARY, arch.color)
      .replace('cy="190.89746" r="36" fill="#3f3d56"', `cy="190.89746" r="36" fill="${BALL}"`);
  }, [key, arch.color]);
  return (
    <span
      className={`player-art block ${className}`}
      role="img"
      aria-label={`Ilustración genérica: ${arch.label.toLowerCase()}`}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}

/** Small colour chip naming the archetype (identity is never colour alone). */
export function ArchetypeTag({ player }: { player: Skilled }) {
  const arch = ARCHETYPE[archetypeOf(player)];
  return (
    <span className="inline-flex items-center gap-1.5 text-[12px] font-medium text-ink-2">
      <span className="inline-block h-2 w-2 rounded-full" style={{ backgroundColor: arch.color }} />
      {arch.label}
    </span>
  );
}
