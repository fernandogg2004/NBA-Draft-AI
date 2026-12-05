import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { SkillRadar } from "../components/charts";
import { TierBar } from "../components/TierBar";
import { PlayerAvatar } from "../components/PlayerArt";
import { Card, ErrorState, Loading, PageHeader, SectionLabel } from "../components/ui";
import { api } from "../lib/api";
import { classYear, height, num, pctInt, rate3 } from "../lib/format";
import { tierSlices } from "../lib/tiers";
import { SKILL_KEYS, SKILL_SHORT, type Prospect } from "../lib/types";
import { useAsync } from "../lib/useAsync";

const COLORS = ["#E8590C", "#1C7ED6"];

const ROWS: { label: string; value: (p: Prospect) => string; better?: (p: Prospect) => number }[] = [
  { label: "Ranking talento", value: (p) => `#${p.rank}${p.rank_lo != null ? ` (${p.rank_lo}–${p.rank_hi})` : ""}`, better: (p) => -p.rank },
  { label: "Valor proyectado", value: (p) => p.ev.toFixed(2), better: (p) => p.ev },
  { label: "P(rotación o más)", value: (p) => pctInt(p.p_rotation_plus), better: (p) => p.p_rotation_plus },
  { label: "P(titular o más)", value: (p) => pctInt(p.p_starter_plus), better: (p) => p.p_starter_plus },
  { label: "P(estrella)", value: (p) => pctInt(p.p_star), better: (p) => p.p_star },
  { label: "Mercado", value: (p) => `#${p.market_rank} (${pctInt(p.p_drafted)} drafteado)`, better: (p) => -p.market_rank },
  { label: "Universidad", value: (p) => `${p.team} (${p.conference ?? "—"})` },
  { label: "Año, posición y altura", value: (p) => `${classYear(p.class_year)}, ${p.pos_group}, ${height(p.height_in)}` },
  { label: "Recruit", value: (p) => (p.rec_rank && p.rec_rank < 700 ? `#${Math.round(p.rec_rank)}` : "—") },
  { label: "Partidos / minutos", value: (p) => `${p.gp ?? "—"} / ${num(p.mpg_now)}` },
  { label: "PTS / REB / AST", value: (p) => `${num(p.ppg)} / ${num(p.rpg)} / ${num(p.apg)}` },
  { label: "ROB / TAP", value: (p) => `${num(p.spg)} / ${num(p.bpg)}` },
  { label: "TS% / 3P% / TL%", value: (p) => `${rate3(p.ts)} / ${rate3(p.fg3_pct_now)} / ${rate3(p.ft_pct_now)}` },
];

function PlayerSearch({ onPick }: { onPick: (id: number) => void }) {
  const [q, setQ] = useState("");
  const res = useAsync(
    () => (q.length >= 2 ? api.prospects({ q, limit: 8 }) : Promise.resolve(null)),
    [q],
  );
  return (
    <div className="relative">
      <input
        value={q}
        onChange={(e) => setQ(e.target.value)}
        placeholder="Buscar jugador…"
        className="w-full rounded-md border border-line bg-sheet px-3 py-1.5 font-body-sm text-on-surface"
      />
      {res.data && res.data.rows.length > 0 && (
        <ul className="absolute z-10 mt-1 w-full rounded-md border border-outline-variant bg-surface-container">
          {res.data.rows.map((p) => (
            <li key={p.athlete_id}>
              <button
                onClick={() => {
                  onPick(p.athlete_id);
                  setQ("");
                }}
                className="w-full px-3 py-1.5 text-left text-[13px] text-ink hover:bg-paper"
              >
                {p.name} <span className="text-ink-2">{p.team}, #{p.rank}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function ComparePage() {
  const [params, setParams] = useSearchParams();
  const ids = [Number(params.get("a")) || 0, Number(params.get("b")) || 0];
  const set = (slot: 0 | 1, id: number) => {
    const next = [...ids];
    next[slot] = id;
    setParams({ a: String(next[0]), b: String(next[1]) });
  };
  const a = useAsync(() => (ids[0] ? api.prospect(ids[0]) : Promise.resolve(null)), [ids[0]]);
  const b = useAsync(() => (ids[1] ? api.prospect(ids[1]) : Promise.resolve(null)), [ids[1]]);
  const players = [a.data?.prospect, b.data?.prospect];
  const both = players[0] && players[1] ? (players as [Prospect, Prospect]) : null;

  return (
    <>
      <PageHeader
        title="Comparar jugadores"
        subtitle="Dos prospectos lado a lado. También puedes marcarlos en el tablero y pulsar «Comparar»."
      />
      <div className="grid gap-card-gap md:grid-cols-2">
        {([0, 1] as const).map((slot) => {
          const p = players[slot];
          const state = slot === 0 ? a : b;
          return (
            <Card key={slot}>
              <SectionLabel>Jugador {slot + 1}</SectionLabel>
              <div className="mt-2">
                <PlayerSearch onPick={(id) => set(slot, id)} />
              </div>
              {state.error && <p className="mt-2 text-[13px] text-error">{state.error}</p>}
              {p && (
                <div className="mt-4">
                  <div className="flex items-center gap-3">
                    <PlayerAvatar player={p} number={p.rank} size={52} />
                    <div className="min-w-0">
                      <Link
                        to={`/prospect/${p.athlete_id}`}
                        className="flex items-center gap-2 font-display text-[28px] font-extrabold leading-none text-ink hover:text-ball-deep"
                      >
                        <span className="inline-block h-3 w-3 shrink-0 rounded-full" style={{ backgroundColor: COLORS[slot] }} />
                        {p.name}
                      </Link>
                      <p className="mt-1 text-[13px] text-ink-2">
                        {p.team}, {classYear(p.class_year)}, {p.pos_group}
                      </p>
                    </div>
                  </div>
                  <div className="mt-3">
                    <TierBar slices={tierSlices(p)} height={10} showLabels />
                  </div>
                </div>
              )}
            </Card>
          );
        })}
      </div>

      {(a.loading || b.loading) && !both && ids.some(Boolean) && <Loading />}
      {(a.error || b.error) && !both && <ErrorState message={a.error ?? b.error ?? ""} />}
      {both && (
        <div className="grid gap-card-gap lg:grid-cols-5">
          <Card className="lg:col-span-2">
            <SectionLabel>Habilidades (percentil vs drafteados)</SectionLabel>
            <SkillRadar
              axes={SKILL_KEYS.map((k) => SKILL_SHORT[k])}
              series={both.map((p, i) => ({
                name: p.name,
                color: COLORS[i],
                values: Object.fromEntries(SKILL_KEYS.map((k) => [SKILL_SHORT[k], p[`skill_${k}` as const]])),
              }))}
              height={300}
            />
          </Card>
          <Card padded={false} className="overflow-x-auto lg:col-span-3">
            <table className="w-full text-left">
              <thead>
                <tr className="border-b border-outline-variant text-[12.5px] font-semibold text-ink-2">
                  <th className="px-3 py-3" />
                  {both.map((p, i) => (
                    <th key={p.athlete_id} className="px-3 py-3" style={{ color: COLORS[i] }}>
                      {p.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {ROWS.map((r) => {
                  const scores = r.better ? both.map(r.better) : null;
                  const best = scores && scores[0] !== scores[1] ? (scores[0] > scores[1] ? 0 : 1) : -1;
                  return (
                    <tr key={r.label} className="border-b border-outline-variant/40">
                      <td className="px-3 py-2 font-body-sm text-[13px] text-on-surface-variant">{r.label}</td>
                      {both.map((p, i) => (
                        <td
                          key={p.athlete_id}
                          className={`px-3 py-2 font-data-tabular text-[13px] ${i === best ? "font-bold text-on-surface" : "text-on-surface-variant"}`}
                        >
                          {r.value(p)}
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </Card>
        </div>
      )}
    </>
  );
}
