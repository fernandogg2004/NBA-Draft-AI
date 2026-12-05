import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { PlayerAvatar } from "../components/PlayerArt";
import { SceneArt } from "../components/SceneArt";
import { Card, Chip, ErrorState, Loading, PageHeader, Segmented } from "../components/ui";
import { api } from "../lib/api";
import { downloadCsv } from "../lib/csv";
import { classYear, height, pctInt } from "../lib/format";
import type { MockStrategy } from "../lib/types";
import { useAsync } from "../lib/useAsync";

const STRATEGY_HELP: Record<MockStrategy, string> = {
  market:
    "Predicción: los equipos eligen como suele hacerlo la liga (modelo de mercado). En drafts pasados los equipos no eligieron según el encaje, así que su peso empieza en 0.",
  model: "Ideal: cada equipo elige al de más valor NBA proyectado según el modelo de talento, más su encaje.",
  blend: "Mezcla: media de mercado y talento, más el encaje.",
};

export function MockPage() {
  // Settings live in the URL so a mock (including a lottery draw) can be shared as a link.
  const [params, setParams] = useSearchParams();
  const [rounds, setRounds] = useState<"1" | "2">(params.get("rounds") === "2" ? "2" : "1");
  const [strategy, setStrategy] = useState<MockStrategy>(
    (["market", "model", "blend"].includes(params.get("strategy") ?? "")
      ? params.get("strategy")
      : "market") as MockStrategy,
  );
  const [fitWeight, setFitWeight] = useState(Number(params.get("fit") ?? 0) || 0);
  const [lottery, setLottery] = useState<"projected" | "random">(
    params.get("lottery") === "random" ? "random" : "projected",
  );
  const [seed, setSeed] = useState(
    () => Number(params.get("seed")) || Math.floor(Math.random() * 1_000_000),
  );
  const [myTeam, setMyTeam] = useState(params.get("team") ?? "");
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    const next: Record<string, string> = { strategy, rounds, fit: String(fitWeight), lottery };
    if (lottery === "random") next.seed = String(seed);
    if (myTeam) next.team = myTeam;
    setParams(next, { replace: true });
  }, [strategy, rounds, fitWeight, lottery, seed, myTeam, setParams]);
  const teams = useAsync(() => api.teams(), []);
  const mock = useAsync(
    () =>
      api.mock({
        rounds: Number(rounds),
        strategy,
        fit_weight: fitWeight,
        lottery,
        seed: lottery === "random" ? seed : undefined,
      }),
    [rounds, strategy, fitWeight, lottery, seed],
  );

  return (
    <>
      <PageHeader
        title="Mock draft"
        art={<SceneArt scene="gameDay" />}
        subtitle="Los 30 equipos eligen por orden entre los jugadores que quedan, cada uno según su perfil de carencias. El orden sale de la clasificación actual; puedes sortear la lotería."
      />

      <Card className="flex flex-wrap items-center gap-4">
        <Segmented
          value={strategy}
          onChange={setStrategy}
          options={[
            { value: "market", label: "Predicción" },
            { value: "model", label: "Ideal (talento)" },
            { value: "blend", label: "Mezcla" },
          ]}
        />
        <Segmented
          value={rounds}
          onChange={setRounds}
          options={[
            { value: "1", label: "1ª ronda" },
            { value: "2", label: "2 rondas" },
          ]}
        />
        <Segmented
          value={lottery}
          onChange={setLottery}
          options={[
            { value: "projected", label: "Orden por balance" },
            { value: "random", label: "Sortear lotería" },
          ]}
        />
        {lottery === "random" && (
          <button
            onClick={() => setSeed(Math.floor(Math.random() * 1_000_000))}
            className="rounded-full border border-line bg-sheet px-3.5 py-1.5 text-[13px] font-medium text-ink hover:border-ink-3"
          >
            Volver a sortear
          </button>
        )}
        <label className="flex items-center gap-2">
          <span className="text-[12.5px] font-semibold text-ink-2">
            Peso del fit {fitWeight.toFixed(2)}
          </span>
          <input
            type="range"
            min={0}
            max={1.5}
            step={0.05}
            value={fitWeight}
            onChange={(e) => setFitWeight(Number(e.target.value))}
            className="accent-[#E8590C]"
          />
        </label>
        <button
          onClick={() => {
            void navigator.clipboard.writeText(window.location.href);
            setCopied(true);
            setTimeout(() => setCopied(false), 1500);
          }}
          className="rounded-full border border-line bg-sheet px-3.5 py-1.5 text-[13px] font-medium text-ink hover:border-ink-3"
        >
          {copied ? "¡Copiado!" : "Copiar enlace"}
        </button>
        <button
          disabled={!mock.data}
          onClick={() =>
            mock.data &&
            downloadCsv("mock-draft.csv", mock.data.picks, [
              { header: "pick", value: (p) => p.pick },
              { header: "equipo", value: (p) => p.team },
              { header: "via", value: (p) => p.via },
              { header: "jugador", value: (p) => p.name },
              { header: "universidad", value: (p) => p.school },
              { header: "talento_rank", value: (p) => p.rank },
              { header: "mercado_rank", value: (p) => p.market_rank },
              { header: "fit", value: (p) => p.fit },
              { header: "cubre", value: (p) => p.fills.join(" / ") },
            ])
          }
          className="rounded-full border border-line bg-sheet px-3.5 py-1.5 text-[13px] font-medium text-ink hover:border-ink-3"
        >
          CSV
        </button>
        <select
          value={myTeam}
          onChange={(e) => setMyTeam(e.target.value)}
          className="ml-auto rounded-md border border-line bg-sheet px-2 py-1.5 font-body-sm text-[13px] text-on-surface"
        >
          <option value="">Resaltar equipo…</option>
          {teams.data?.map((t) => (
            <option key={t.team_abbr} value={t.team_abbr}>
              {t.team_name}
            </option>
          ))}
        </select>
        <p className="w-full font-body-sm text-[12px] text-on-surface-variant">
          {STRATEGY_HELP[strategy]}
          {mock.data?.lottery_top4 &&
            `. Lotería sorteada: ${mock.data.lottery_top4.map((t, i) => `#${i + 1} ${t}`).join(", ")}`}
        </p>
      </Card>

      {mock.error && <ErrorState message={mock.error} onRetry={mock.reload} />}
      {!mock.data && mock.loading && <Loading label="Simulando el draft…" />}
      {mock.data && (
        <Card padded={false} className="overflow-x-auto">
          <table className="w-full min-w-[960px] text-left">
            <thead>
              <tr className="border-b border-outline-variant text-[12.5px] font-semibold text-ink-2">
                <th className="px-3 py-3 text-right">Pick</th>
                <th className="px-3 py-3">Equipo</th>
                <th className="px-3 py-3">Jugador</th>
                <th className="px-3 py-3 text-right" title="Puesto en el ranking de talento del modelo">
                  Talento
                </th>
                <th className="px-3 py-3 text-right">Mercado</th>
                <th className="px-3 py-3 text-right">Rotación+</th>
                <th className="px-3 py-3 text-right">Fit</th>
                <th className="px-3 py-3">Cubre</th>
              </tr>
            </thead>
            <tbody>
              {mock.data.picks.map((p) => (
                <tr
                  key={p.pick}
                  className={`border-b border-outline-variant/40 ${
                    p.team === myTeam ? "bg-[#FFF0E6]" : "hover:bg-paper"
                  } ${p.pick === 31 ? "border-t-2 border-t-outline" : ""}`}
                >
                  <td className="px-3 py-2 text-right font-data-tabular text-[14px] text-brand-orange">
                    {p.pick}
                  </td>
                  <td className="px-3 py-2 font-body-sm text-[13px]">
                    <Link to={`/teams/${p.team}`} className="font-semibold text-on-surface hover:text-primary">
                      {p.team}
                    </Link>
                    {p.via && <span className="ml-1 text-[11px] text-on-surface-variant">vía {p.via}</span>}
                  </td>
                  <td className="px-3 py-2">
                    <div className="flex items-center gap-3">
                      <PlayerAvatar player={p} number={p.pick} size={36} />
                      <div className="min-w-0">
                        <Link to={`/prospect/${p.athlete_id}`} className="text-[14px] font-semibold text-ink hover:text-ball-deep">
                          {p.name}
                        </Link>
                        <p className="text-[12px] text-ink-2">
                          {p.school}, {classYear(p.class_year)}, {p.pos_group}, {height(p.height_in)}
                        </p>
                      </div>
                    </div>
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px]">#{p.rank}</td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px]">#{p.market_rank}</td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px]">
                    {pctInt(p.p_rotation_plus)}
                  </td>
                  <td className="px-3 py-2 text-right font-data-tabular text-[13px]">{pctInt(p.fit)}</td>
                  <td className="px-3 py-2">
                    <div className="flex flex-wrap gap-1">
                      {p.fills.map((f) => (
                        <Chip key={f} tone="primary">
                          {f}
                        </Chip>
                      ))}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
    </>
  );
}
