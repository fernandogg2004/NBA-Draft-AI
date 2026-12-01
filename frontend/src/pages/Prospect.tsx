import { Link, useParams } from "react-router-dom";
import { RankHistory, ShapBars, SkillRadar } from "../components/charts";
import { TierBar } from "../components/TierBar";
import { Card, Chip, ErrorState, Loading, MetricTile, PageHeader, SectionLabel } from "../components/ui";
import { api } from "../lib/api";
import { classYear, height, num, pctInt, rate3 } from "../lib/format";
import { likelyRole, TIER_COLOR, tierSlices } from "../lib/tiers";
import { SKILL_KEYS, SKILL_SHORT, TIER_LABELS, type Driver, type Prospect } from "../lib/types";
import { useMyBoard } from "../lib/myboard";
import { useAsync } from "../lib/useAsync";

const DRAFT_BUCKETS: { key: keyof Prospect; label: string }[] = [
  { key: "d_lottery", label: "Lotería (1-14)" },
  { key: "d_late_first", label: "1ª ronda (15-30)" },
  { key: "d_second_round", label: "2ª ronda" },
  { key: "d_undrafted", label: "No drafteado este año" },
];

function driverValue(d: Driver): string {
  if (d.value == null) return "sin dato";
  if (d.feature === "rec_rank") return d.value >= 700 ? "sin ranking" : `#${Math.round(d.value)}`;
  if (d.feature === "height_in") return height(d.value);
  if (d.feature.startsWith("z_")) {
    const z = d.lower_is_better ? -d.value : d.value;
    return `${z >= 0 ? "+" : ""}${z.toFixed(1)} σ vs media`;
  }
  return num(d.value, 1);
}

export function ProspectPage() {
  const { id } = useParams();
  const { data, loading, error, reload } = useAsync(() => api.prospect(Number(id)), [id]);
  const myBoard = useMyBoard();
  if (error) return <ErrorState message={error} onRetry={reload} />;
  if (!data || loading) return <Loading />;
  const { prospect: p, drivers, comps, history } = data;
  const skills = Object.fromEntries(
    SKILL_KEYS.map((k) => [SKILL_SHORT[k], p[`skill_${k}` as const]]),
  );

  return (
    <>
      <PageHeader
        title={p.name}
        subtitle={
          <>
            {p.team} ({p.conference}) · {classYear(p.class_year)} · {p.position || p.pos_group} ·{" "}
            {height(p.height_in)}
            {p.weight_lb ? ` · ${Math.round(p.weight_lb)} lb` : ""}
            {p.rec_rank && p.rec_rank < 700 ? ` · Recruit #${Math.round(p.rec_rank)}` : ""}
          </>
        }
        actions={
          <>
          <button
            onClick={() =>
              myBoard.has(p.athlete_id)
                ? myBoard.remove(p.athlete_id)
                : myBoard.add({ athlete_id: p.athlete_id, name: p.name, team: p.team })
            }
            className="rounded-md border border-outline-variant px-3 py-1.5 font-label-caps text-label-caps text-on-surface hover:bg-surface-variant"
          >
            {myBoard.has(p.athlete_id) ? "✓ En mi tablero" : "Añadir a mi tablero"}
          </button>
          <Link
            to="/board"
            className="rounded-md border border-outline-variant px-3 py-1.5 font-label-caps text-label-caps text-on-surface hover:bg-surface-variant"
          >
            ← Tablero
          </Link>
          </>
        }
      />

      <div className="grid grid-cols-2 gap-card-gap lg:grid-cols-5">
        <MetricTile
          label="Ranking talento"
          value={`#${p.rank}`}
          accent
          sub={`${likelyRole(p)}${p.rank_lo != null ? ` · rango #${p.rank_lo}–#${p.rank_hi}` : ""}`}
        />
        <MetricTile
          label="Valor proyectado"
          value={p.ev.toFixed(2)}
          sub="VORP esperado en 4 temporadas NBA"
        />
        <MetricTile label="P(rotación o más)" value={pctInt(p.p_rotation_plus)} />
        <MetricTile label="P(titular o más)" value={pctInt(p.p_starter_plus)} />
        <MetricTile
          label="Mercado"
          value={`#${p.market_rank}`}
          sub={`${pctInt(p.p_drafted)} de ser drafteado este año`}
        />
      </div>

      <div className="grid gap-card-gap lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <SectionLabel>Qué jugador NBA puede llegar a ser</SectionLabel>
          <div className="mt-4">
            <TierBar slices={tierSlices(p)} height={14} showLabels />
          </div>
          <p className="mt-3 font-body-sm text-[12px] text-on-surface-variant">
            Probabilidad de cada nivel según su VORP en las 4 primeras temporadas NBA. "Sin NBA" =
            menos de 500 minutos en ese periodo. Calibrado con las promociones universitarias
            2006-2019.
          </p>
          <SectionLabel className="mt-6">Dónde lo elegiría el mercado</SectionLabel>
          <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-4">
            {DRAFT_BUCKETS.map((b) => (
              <div key={b.label} className="rounded-md border border-outline-variant px-3 py-2">
                <p className="font-body-sm text-[12px] text-on-surface-variant">{b.label}</p>
                <p className="font-data-tabular text-[18px] text-on-surface">
                  {pctInt(p[b.key] as number)}
                </p>
              </div>
            ))}
          </div>
        </Card>
        <Card>
          <SectionLabel>Perfil de habilidades (percentil vs drafteados)</SectionLabel>
          <SkillRadar
            axes={SKILL_KEYS.map((k) => SKILL_SHORT[k])}
            series={[{ name: p.name, color: "#ff6a2c", values: skills }]}
            height={250}
          />
        </Card>
      </div>

      <div className="grid gap-card-gap lg:grid-cols-2">
        <Card>
          <SectionLabel>Por qué el modelo lo valora así</SectionLabel>
          {drivers.length ? (
            <div className="mt-4">
              <ShapBars
                items={drivers.map((d) => ({
                  label: `${d.label} (${driverValue(d)})`,
                  value: d.contribution,
                  hint: d.feature,
                }))}
              />
              <p className="mt-3 font-body-sm text-[12px] text-on-surface-variant">
                Contribución de cada variable al valor proyectado (TreeSHAP de LightGBM llevado al
                valor esperado). Naranja sube, azul baja.
              </p>
            </div>
          ) : (
            <p className="mt-3 font-body-sm text-on-surface-variant">
              Explicación disponible solo para los 400 primeros del tablero.
            </p>
          )}
        </Card>
        <Card>
          <SectionLabel>Comparables históricos (temporada universitaria más parecida)</SectionLabel>
          {comps.length ? (
            <table className="mt-3 w-full text-left">
              <thead>
                <tr className="font-label-caps text-[10px] text-on-surface-variant">
                  <th className="py-2">Jugador</th>
                  <th className="py-2">Temporada</th>
                  <th className="py-2 text-right">Pick</th>
                  <th className="py-2">Resultado NBA</th>
                  <th className="py-2 text-right">Similitud</th>
                </tr>
              </thead>
              <tbody>
                {comps.map((c) => (
                  <tr key={c.comp_rank} className="border-t border-outline-variant/40">
                    <td className="py-2 font-body-sm text-on-surface">{c.name}</td>
                    <td className="py-2 font-body-sm text-[12px] text-on-surface-variant">
                      {c.season} · {c.team}
                    </td>
                    <td className="py-2 text-right font-data-tabular text-[13px]">
                      {c.pick ?? "—"}
                    </td>
                    <td className="py-2">
                      {c.resolved ? (
                        <span className="inline-flex items-center gap-1.5 font-body-sm text-[13px]">
                          <span
                            className="inline-block h-2 w-2 rounded-full"
                            style={{ backgroundColor: TIER_COLOR[c.tier] }}
                          />
                          {TIER_LABELS[c.tier]}
                        </span>
                      ) : (
                        <Chip tone="muted">en curso</Chip>
                      )}
                    </td>
                    <td className="py-2 text-right font-data-tabular text-[12px] text-on-surface-variant">
                      {pctInt(c.similarity)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="mt-3 font-body-sm text-on-surface-variant">Sin comparables calculados.</p>
          )}
        </Card>
      </div>

      <Card>
        <SectionLabel>Evolución en el tablero</SectionLabel>
        {history.length >= 2 ? (
          <RankHistory points={history} />
        ) : (
          <p className="mt-3 font-body-sm text-[13px] text-on-surface-variant">
            Aún no hay histórico: se guarda una foto del tablero en cada actualización y aquí verás
            cómo sube o baja (talento en naranja, mercado en azul).
          </p>
        )}
      </Card>

      <Card>
        <SectionLabel>Temporada {p.used_prev_season ? "actual (el modelo también usa la anterior)" : "actual"}</SectionLabel>
        <div className="mt-3 grid grid-cols-3 gap-3 md:grid-cols-6 lg:grid-cols-11">
          {[
            ["PJ", p.gp ?? "—"],
            ["MIN", num(p.mpg_now)],
            ["PTS", num(p.ppg)],
            ["REB", num(p.rpg)],
            ["AST", num(p.apg)],
            ["ROB", num(p.spg)],
            ["TAP", num(p.bpg)],
            ["TS%", rate3(p.ts)],
            ["3P%", rate3(p.fg3_pct_now)],
            ["3PA", p.fg3a_now ?? "—"],
            ["TL%", rate3(p.ft_pct_now)],
          ].map(([k, v]) => (
            <div key={k as string}>
              <p className="font-label-caps text-[10px] text-on-surface-variant">{k}</p>
              <p className="font-data-tabular text-[16px] text-on-surface">{v}</p>
            </div>
          ))}
        </div>
      </Card>
    </>
  );
}
