import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { PlayerAvatar } from "../components/PlayerArt";
import { TierBar } from "../components/TierBar";
import { useMeta } from "../components/AppLayout";
import {
  Card,
  Chip,
  ErrorState,
  Loading,
  PageHeader,
  Segmented,
  TrendBadge,
} from "../components/ui";
import { api, type BoardQuery } from "../lib/api";
import { downloadCsv } from "../lib/csv";
import { classYear, height, num, pctInt, rate3 } from "../lib/format";
import { tierSlices } from "../lib/tiers";
import { SKILL_KEYS, SKILL_SHORT, type Prospect } from "../lib/types";
import { useAsync } from "../lib/useAsync";

const PAGE = 50;

const BOARD_CSV: { header: string; value: (p: Prospect) => string | number | null }[] = [
  { header: "rank", value: (p) => p.rank },
  { header: "rank_lo", value: (p) => p.rank_lo },
  { header: "rank_hi", value: (p) => p.rank_hi },
  { header: "nombre", value: (p) => p.name },
  { header: "universidad", value: (p) => p.team },
  { header: "conferencia", value: (p) => p.conference },
  { header: "posicion", value: (p) => p.pos_group },
  { header: "año", value: (p) => p.class_year },
  { header: "altura_in", value: (p) => p.height_in },
  { header: "valor_ev", value: (p) => p.ev },
  { header: "p_rotacion_plus", value: (p) => p.p_rotation_plus },
  { header: "p_titular_plus", value: (p) => p.p_starter_plus },
  { header: "p_estrella", value: (p) => p.p_star },
  { header: "mercado_rank", value: (p) => p.market_rank },
  { header: "p_drafteado", value: (p) => p.p_drafted },
  { header: "pj", value: (p) => p.gp },
  { header: "ppg", value: (p) => p.ppg },
  { header: "rpg", value: (p) => p.rpg },
  { header: "apg", value: (p) => p.apg },
  { header: "ts", value: (p) => p.ts },
];

function topSkills(p: Prospect): string[] {
  return [...SKILL_KEYS]
    .map((k) => [k, p[`skill_${k}` as const]] as const)
    .filter(([, v]) => v >= 75)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3)
    .map(([k]) => SKILL_SHORT[k]);
}

function useDebounced<T>(value: T, ms = 300): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

export function Board() {
  const meta = useMeta();
  const [search, setSearch] = useState("");
  const [position, setPosition] = useState<"" | "G" | "F" | "C">("");
  const [conference, setConference] = useState("");
  const [maxClass, setMaxClass] = useState<"" | "1" | "2">("");
  const [sort, setSort] = useState<"ev" | "market">("ev");
  const [limit, setLimit] = useState(PAGE);
  const [picked, setPicked] = useState<number[]>([]);
  const navigate = useNavigate();
  const toggle = (id: number) =>
    setPicked((cur) =>
      cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id].slice(-2),
    );
  const q = useDebounced(search);

  useEffect(() => setLimit(PAGE), [q, position, conference, maxClass, sort]);

  const query: BoardQuery = {
    limit,
    q,
    position,
    conference,
    sort,
    max_class_year: maxClass ? Number(maxClass) : undefined,
  };
  const { data, loading, error, reload } = useAsync(
    () => api.prospects(query),
    [limit, q, position, conference, maxClass, sort],
  );

  return (
    <>
      <PageHeader
        title={meta ? `Tablero del draft ${meta.draft_year}` : "Tablero del draft"}
        subtitle="Jugadores universitarios de esta temporada ordenados por valor NBA proyectado (o por dónde los elegiría el mercado). Pulsa un jugador para ver el detalle."
      />

      <Card className="flex flex-wrap items-center gap-3">
        <input
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Buscar jugador o universidad…"
          className="w-full rounded-md border border-line bg-sheet px-3 py-1.5 font-body-sm text-body-sm sm:w-64 text-on-surface focus:border-primary focus:outline-none"
        />
        <Segmented
          value={position}
          onChange={setPosition}
          options={[
            { value: "", label: "Todos" },
            { value: "G", label: "Exteriores" },
            { value: "F", label: "Aleros" },
            { value: "C", label: "Pívots" },
          ]}
        />
        <select
          value={conference}
          onChange={(e) => setConference(e.target.value)}
          className="rounded-md border border-line bg-sheet px-2 py-1.5 font-body-sm text-[13px] text-on-surface"
        >
          <option value="">Todas las conferencias</option>
          {meta?.conferences.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        <select
          value={maxClass}
          onChange={(e) => setMaxClass(e.target.value as "" | "1" | "2")}
          className="rounded-md border border-line bg-sheet px-2 py-1.5 font-body-sm text-[13px] text-on-surface"
        >
          <option value="">Cualquier año</option>
          <option value="1">Solo freshmen</option>
          <option value="2">Freshmen y sophomores</option>
        </select>
        <div className="ml-auto flex flex-wrap items-center gap-2">
          <button
            disabled={picked.length !== 2}
            onClick={() => navigate(`/compare?a=${picked[0]}&b=${picked[1]}`)}
            className="rounded-full border border-line bg-sheet px-3.5 py-1.5 text-[13px] font-medium text-ink enabled:hover:border-ink-3 disabled:opacity-40"
            title="Marca dos jugadores en la primera columna"
          >
            Comparar ({picked.length}/2)
          </button>
          <button
            disabled={!data}
            onClick={() =>
              data &&
              downloadCsv(`tablero-${meta?.draft_year ?? ""}.csv`, data.rows, BOARD_CSV)
            }
            className="rounded-full border border-line bg-sheet px-3.5 py-1.5 text-[13px] font-medium text-ink hover:border-ink-3"
          >
            CSV
          </button>
          <span className="text-[12.5px] font-semibold text-ink-2">Ordenar</span>
          <Segmented
            value={sort}
            onChange={setSort}
            options={[
              { value: "ev", label: "Talento (modelo)" },
              { value: "market", label: "Mercado" },
            ]}
          />
        </div>
      </Card>

      {error && <ErrorState message={error} onRetry={reload} />}
      {!data && loading && <Loading />}
      {data && (
        <Card padded={false} className="overflow-x-auto">
          <table className="w-full min-w-[1100px] border-collapse text-left">
            <thead>
              <tr className="border-b border-outline-variant text-[12.5px] font-semibold text-ink-2">
                <th className="w-8 px-2 py-3" />
                <th className="px-3 py-3 text-right" title="Puesto y, debajo, el rango en que lo sitúan modelos reentrenados con otros datos (incertidumbre del modelo)">
                  #
                </th>
                <th className="px-2 py-3 text-right" title="Puestos ganados o perdidos en el ranking de talento desde la build de hace ~7 días">
                  Tend.
                </th>
                <th className="min-w-[260px] px-3 py-3">Jugador</th>
                <th className="px-3 py-3 text-right" title="Valor esperado: VORP en sus primeras 4 temporadas NBA, ponderado por la probabilidad de cada nivel">
                  Valor
                </th>
                <th className="w-48 px-3 py-3">Proyección NBA</th>
                <th className="px-3 py-3 text-right">Rotación+</th>
                <th className="px-3 py-3 text-right">Titular+</th>
                <th className="px-3 py-3 text-right" title="Orden en que el modelo de mercado cree que se elegiría, y probabilidad de ser drafteado este año">
                  Mercado
                </th>
                <th className="px-3 py-3 text-right">PJ</th>
                <th className="px-3 py-3 text-right">PTS/REB/AST</th>
                <th className="px-3 py-3 text-right">TS%</th>
                <th className="px-3 py-3">Destaca en</th>
              </tr>
            </thead>
            <tbody>
              {data.rows.map((p) => (
                <tr
                  key={p.athlete_id}
                  className="border-b border-outline-variant/40 hover:bg-paper"
                >
                  <td className="px-2 py-2">
                    <input
                      type="checkbox"
                      checked={picked.includes(p.athlete_id)}
                      onChange={() => toggle(p.athlete_id)}
                      className="accent-[#E8590C]"
                      aria-label={`Comparar ${p.name}`}
                    />
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px] text-on-surface-variant">
                    {sort === "ev" ? p.rank : p.market_rank}
                    {sort === "ev" && p.rank_lo != null && (
                      <span className="block whitespace-nowrap text-[11px] text-ink-3">
                        {p.rank_lo}–{p.rank_hi}
                      </span>
                    )}
                  </td>
                  <td className="px-2 py-2 text-right">
                    <TrendBadge delta={p.rank_delta} since={p.trend_since} />
                  </td>
                  <td className="px-3 py-2">
                    <div className="flex items-center gap-3">
                      <PlayerAvatar player={p} number={p.rank} size={38} />
                      <div className="min-w-0">
                        <Link
                          to={`/prospect/${p.athlete_id}`}
                          className="text-[14px] font-semibold text-ink hover:text-ball-deep"
                        >
                          {p.name}
                        </Link>
                        <p className="text-[12px] text-ink-2">
                          {p.team}, {classYear(p.class_year)}, {p.position || p.pos_group}, {height(p.height_in)}
                        </p>
                      </div>
                    </div>
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[14px] text-brand-orange">
                    {p.ev.toFixed(2)}
                  </td>
                  <td className="px-3 py-2">
                    <TierBar slices={tierSlices(p)} height={8} />
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px]">
                    {pctInt(p.p_rotation_plus)}
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px]">
                    {pctInt(p.p_starter_plus)}
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px]">
                    #{p.market_rank}
                    <span className="ml-1 text-on-surface-variant">({pctInt(p.p_drafted)})</span>
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px] text-on-surface-variant">
                    {p.gp ?? "—"}
                  </td>
                  <td className="whitespace-nowrap px-3 py-2 text-right font-data-tabular text-[13px]">
                    {num(p.ppg)} / {num(p.rpg)} / {num(p.apg)}
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px]">
                    {rate3(p.ts)}
                  </td>
                  <td className="px-3 py-2">
                    <div className="flex flex-wrap gap-1">
                      {topSkills(p).map((s) => (
                        <Chip key={s} tone="primary">
                          {s}
                        </Chip>
                      ))}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="flex items-center justify-between px-4 py-3">
            <span className="font-body-sm text-[12px] text-on-surface-variant">
              Mostrando {data.rows.length} de {data.total}
            </span>
            {data.rows.length < data.total && (
              <button
                onClick={() => setLimit((l) => l + PAGE)}
                className="rounded-full border border-line bg-sheet px-3.5 py-1.5 text-[13px] font-medium text-ink hover:border-ink-3"
              >
                {loading ? "Cargando…" : "Cargar más"}
              </button>
            )}
          </div>
        </Card>
      )}
    </>
  );
}
