import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { TierBar } from "../components/TierBar";
import { PlayerAvatar } from "../components/PlayerArt";
import { SceneArt } from "../components/SceneArt";
import { Card, Chip, ErrorState, Loading, PageHeader, PctCell, SectionLabel } from "../components/ui";
import { api } from "../lib/api";
import { classYear, height, num, pctInt, usdM } from "../lib/format";
import { tierSlices } from "../lib/tiers";
import { SKILL_KEYS, SKILL_SHORT, type Need } from "../lib/types";
import { useAsync } from "../lib/useAsync";

function NeedBars({ needs }: { needs: Need[] }) {
  return (
    <div className="space-y-2.5">
      {needs.map((n) => {
        const urgent = n.need >= 0.66;
        return (
          <div key={n.skill}>
            <div className="mb-1 flex items-center justify-between">
              <span className="font-body-sm text-[13px] text-on-surface">{n.label}</span>
              <span className="font-data-tabular text-[12px] text-on-surface-variant">
                {n.rank}º de 30
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-surface-container-highest">
              <div
                className="h-full rounded-full"
                style={{
                  width: `${Math.max(4, n.need * 100)}%`,
                  backgroundColor: urgent ? "#E8590C" : "#1C7ED6",
                  opacity: 0.85,
                }}
              />
            </div>
          </div>
        );
      })}
      <p className="pt-1 font-body-sm text-[12px] text-on-surface-variant">
        Barra = necesidad (posición del equipo en esa habilidad entre los 30, por cobertura de su
        rotación actual). Naranja = carencia clara.
      </p>
    </div>
  );
}

export function TeamsPage() {
  const { abbr } = useParams();
  const navigate = useNavigate();
  const teams = useAsync(() => api.teams(), []);
  const current = abbr ?? teams.data?.[0]?.team_abbr;

  const [pick, setPick] = useState<number | "">("");
  const [fitWeight, setFitWeight] = useState(0.15);
  const [availableOnly, setAvailableOnly] = useState(true);
  const [finWeight, setFinWeight] = useState(0.25);
  useEffect(() => setPick(""), [current]);

  const team = useAsync(() => (current ? api.team(current) : Promise.resolve(null)), [current]);
  const board = useAsync(
    () =>
      current
        ? api.teamBoard(current, {
            pick: pick === "" ? undefined : pick,
            fit_weight: fitWeight,
            financial_weight: finWeight,
            available_only: availableOnly,
          })
        : Promise.resolve(null),
    [current, pick, fitWeight, finWeight, availableOnly],
  );

  if (teams.error) return <ErrorState message={teams.error} onRetry={teams.reload} />;
  if (!teams.data) return <Loading />;
  const t = team.data?.team;

  return (
    <>
      <PageHeader
        title="Fit por equipo"
        art={<SceneArt scene="tactics" />}
        subtitle="Elige un equipo: el sistema detecta qué le falta a su rotación actual y ordena a los universitarios combinando talento proyectado y encaje, entre los que probablemente sigan disponibles en su pick."
        actions={
          <select
            value={current}
            onChange={(e) => navigate(`/teams/${e.target.value}`)}
            className="rounded-md border border-line bg-sheet px-3 py-2 font-body-sm text-on-surface"
          >
            {teams.data.map((x) => (
              <option key={x.team_abbr} value={x.team_abbr}>
                Pick {x.projected_pick}: {x.team_name} ({x.wins}-{x.losses})
              </option>
            ))}
          </select>
        }
      />

      {team.error && <ErrorState message={team.error} onRetry={team.reload} />}
      {t && team.data && (
        <div className="grid gap-card-gap lg:grid-cols-3">
          <Card>
            <SectionLabel>{t.team_name}</SectionLabel>
            <p className="mt-2 font-display-num text-[32px] font-bold text-on-surface">
              {t.wins}-{t.losses}
            </p>
            <p className="font-body-sm text-[13px] text-on-surface-variant">
              Puesto por balance: <span className="text-brand-orange">#{t.projected_pick}</span>
              {"p_top4" in team.data.odds && team.data.odds.pick_dist.length > 0 && (
                <>
                  {" "}· en lotería: pick esperado {team.data.odds.expected_pick.toFixed(1)},{" "}
                  {pctInt(team.data.odds.p_first)} de ser #1 y {pctInt(team.data.odds.p_top4)} de
                  quedar top 4
                </>
              )}
            </p>
            <p className="mt-1 font-body-sm text-[13px] text-on-surface-variant">
              Picks propios:{" "}
              {team.data.picks.length
                ? team.data.picks
                    .map((p) => `#${p.pick}${p.via ? ` (vía ${p.via})` : ""}`)
                    .join(", ")
                : "ninguno (traspasados)"}
              <span className="block text-[11px] text-on-surface-variant/70">
                Traspasos de picks: config/pick_ownership.csv
              </span>
            </p>
            <div className="mt-3 rounded-md border border-outline-variant px-3 py-2">
              <p className="font-body-sm text-[13px] text-on-surface">
                {team.data.finances.mode_label}
              </p>
              <p className="font-body-sm text-[12px] text-on-surface-variant">
                {team.data.finances.cap_status
                  ? `Masa salarial ${usdM(team.data.finances.payroll_usd)}: ${team.data.finances.cap_status}`
                  : "Sin datos de salario (config/team_payroll.csv): clasificado solo por balance"}
                {board.data && `. Contrato del pick #${board.data.pick}: ${usdM(board.data.rookie_cost_usd)} en 4 años`}
              </p>
            </div>
            <div className="mt-5 space-y-4">
              <label className="block">
                <span className="text-[12.5px] font-semibold text-ink-2">
                  Pick a simular
                </span>
                <input
                  type="number"
                  min={1}
                  max={60}
                  placeholder={String(board.data?.pick ?? t.projected_pick)}
                  value={pick}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (e.target.value === "") setPick("");
                    else if (Number.isInteger(v) && v >= 1 && v <= 60) setPick(v);
                  }}
                  className="mt-1 w-full rounded-md border border-line bg-sheet px-3 py-1.5 font-data-tabular text-on-surface"
                />
              </label>
              <label className="block">
                <span className="flex justify-between text-[12.5px] font-semibold text-ink-2">
                  <span>Peso del fit</span>
                  <span className="text-on-surface">{fitWeight.toFixed(2)}</span>
                </span>
                <input
                  type="range"
                  min={0}
                  max={1.5}
                  step={0.05}
                  value={fitWeight}
                  onChange={(e) => setFitWeight(Number(e.target.value))}
                  className="mt-2 w-full accent-[#E8590C]"
                />
                <span className="font-body-sm text-[11px] text-on-surface-variant">
                  0 = mejor talento disponible; 1 = talento y fit pesan igual. En drafts pasados el
                  encaje no predijo mejor rendimiento: úsalo como desempate.
                </span>
              </label>
              <label className="block">
                <span className="flex justify-between text-[12.5px] font-semibold text-ink-2">
                  <span>Peso de la situación del equipo</span>
                  <span className="text-on-surface">{finWeight.toFixed(2)}</span>
                </span>
                <input
                  type="range"
                  min={0}
                  max={1.5}
                  step={0.05}
                  value={finWeight}
                  onChange={(e) => setFinWeight(Number(e.target.value))}
                  className="mt-2 w-full accent-[#E8590C]"
                />
                <span className="font-body-sm text-[11px] text-on-surface-variant">
                  Compitiendo → prima la fiabilidad; reconstruyendo → prima el techo
                </span>
              </label>
              <label className="flex items-center gap-2 font-body-sm text-[13px] text-on-surface">
                <input
                  type="checkbox"
                  checked={availableOnly}
                  onChange={(e) => setAvailableOnly(e.target.checked)}
                  className="accent-[#E8590C]"
                />
                Solo jugadores probablemente disponibles en ese pick
              </label>
            </div>
          </Card>
          <Card className="lg:col-span-2">
            <SectionLabel>Carencias de la rotación actual</SectionLabel>
            <div className="mt-4">
              <NeedBars needs={team.data.needs} />
            </div>
          </Card>
        </div>
      )}

      {board.error && <ErrorState message={board.error} onRetry={board.reload} />}
      {board.data && (
        <Card padded={false} className="overflow-x-auto">
          <div className="px-4 pt-4">
            <SectionLabel>
              Recomendaciones para el pick #{board.data.pick}
              {board.loading ? ", actualizando…" : ""}
            </SectionLabel>
          </div>
          <table className="mt-2 w-full min-w-[960px] text-left">
            <thead>
              <tr className="border-b border-outline-variant text-[12.5px] font-semibold text-ink-2">
                <th className="px-3 py-3 text-right">#</th>
                <th className="px-3 py-3">Jugador</th>
                <th className="px-3 py-3 text-right">Talento</th>
                <th className="w-40 px-3 py-3">Proyección</th>
                <th className="px-3 py-3 text-right">Fit</th>
                <th className="px-3 py-3">Cubre</th>
                <th className="px-3 py-3 text-right">Mercado</th>
                <th
                  className="px-3 py-3 text-right"
                  title="Valor esperado en $ de sus 4 primeros años (VORP esperado × $ por VORP). Orientativo: depende de supuestos ($/victoria, escala del eBPM)."
                >
                  Valor 4 años
                </th>
              </tr>
            </thead>
            <tbody>
              {board.data.rows.map((r) => (
                <tr key={r.athlete_id} className="border-b border-outline-variant/40 hover:bg-paper">
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px] text-on-surface-variant">
                    {r.team_rank}
                  </td>
                  <td className="px-3 py-2">
                    <div className="flex items-start gap-3">
                      <PlayerAvatar player={r} number={r.rank} size={36} />
                      <div className="min-w-0">
                        <Link to={`/prospect/${r.athlete_id}`} className="text-[14px] font-semibold text-ink hover:text-ball-deep">
                          {r.name}
                        </Link>
                        <p className="text-[12px] text-ink-2">
                          {r.team}, {classYear(r.class_year)}, {r.pos_group}, {height(r.height_in)}
                        </p>
                        <p className="mt-0.5 max-w-[420px] text-[12px] leading-snug text-ink-3">{r.reason}</p>
                      </div>
                    </div>
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px]">
                    <span className="text-brand-orange">{r.ev.toFixed(2)}</span>
                    <span className="ml-1 text-on-surface-variant">(#{r.rank})</span>
                  </td>
                  <td className="px-3 py-2">
                    <TierBar slices={tierSlices(r)} height={8} />
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px]">
                    {pctInt(r.fit)}
                  </td>
                  <td className="px-3 py-2">
                    <div className="flex flex-wrap gap-1">
                      {r.fills.map((f) => (
                        <Chip key={f} tone="primary">
                          {f}
                        </Chip>
                      ))}
                    </div>
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px]">
                    #{r.market_rank}
                    {!r.likely_available && (
                      <span className="ml-1 text-[11px] text-[#C92A2A]" title="El mercado probablemente lo elegiría antes de este pick">
                        antes
                      </span>
                    )}
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px] text-on-surface-variant">
                    {usdM(r.value_usd)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}

      {team.data && (
        <Card padded={false} className="overflow-x-auto">
          <div className="px-4 pt-4">
            <SectionLabel>Plantilla actual: habilidades en percentil NBA</SectionLabel>
          </div>
          <table className="mt-2 w-full min-w-[900px] text-left">
            <thead>
              <tr className="border-b border-outline-variant text-[12.5px] font-semibold text-ink-2">
                <th className="px-3 py-3">Jugador</th>
                <th className="px-3 py-3 text-right">Min</th>
                <th className="px-3 py-3 text-right" title="Estimación de box plus-minus de esta temporada">eBPM</th>
                {SKILL_KEYS.map((k) => (
                  <th key={k} className="px-2 py-3 text-right">
                    {SKILL_SHORT[k]}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {team.data.roster.map((pl) => (
                <tr key={pl.nba_id} className="border-b border-outline-variant/40">
                  <td className="px-3 py-2 font-body-sm text-[13px] text-on-surface">
                    {pl.name}
                    <span className="ml-2 text-[12px] text-on-surface-variant">
                      {pl.position}, {height(pl.height_in)}
                    </span>
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[12px] text-on-surface-variant">
                    {pl.minutes_now ? Math.round(pl.minutes_now) : "—"}
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[12px]">
                    {num(pl.ebpm_now)}
                  </td>
                  {SKILL_KEYS.map((k) => (
                    <td key={k} className="px-2 py-2 text-right">
                      <PctCell value={pl[`skill_${k}` as const]} />
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="px-4 py-3 font-body-sm text-[12px] text-on-surface-variant">
            Habilidades a partir de esta temporada + la anterior (peso 0,5). Jugadores con menos de
            150 minutos aparecen sin perfil y no cuentan para las carencias.
          </p>
        </Card>
      )}
    </>
  );
}
