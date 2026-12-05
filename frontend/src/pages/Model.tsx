import { SceneArt } from "../components/SceneArt";
import { Card, ErrorState, Loading, MetricTile, PageHeader, SectionLabel } from "../components/ui";
import { api } from "../lib/api";
import { pctInt } from "../lib/format";
import { TIER_COLOR } from "../lib/tiers";
import { TIER_KEYS, TIER_LABELS } from "../lib/types";
import { useAsync } from "../lib/useAsync";

export function ModelPage() {
  const { data, error, reload } = useAsync(() => api.model(), []);
  if (error) return <ErrorState message={error} onRetry={reload} />;
  if (!data) return <Loading />;
  const t = data.talent;
  const m = data.market;
  const maxImp = Math.max(...data.importance.map((i) => i.share));
  const span = (s: number[]) => `${s[0]}–${s[s.length - 1]}`;

  return (
    <>
      <PageHeader
        title="Cómo funciona y cuánto acierta"
        art={<SceneArt scene="scores" />}
        subtitle="Dos modelos LightGBM entrenados sobre cada temporada universitaria de D-I desde 2006, evaluados en temporadas que nunca vieron."
      />

      <div className="grid gap-card-gap md:grid-cols-2 xl:grid-cols-4">
        <MetricTile
          label="Detecta futuros NBA (AUC)"
          value={t.auc_rotation_plus.toFixed(3)}
          accent
          sub={`¿Llegará a jugador de rotación? Temporadas ${span(t.test_seasons)}`}
        />
        <MetricTile
          label="Orden de los drafteados (Spearman)"
          value={t.spearman_drafted_model.toFixed(2)}
          sub={`vs ${t.spearman_drafted_draft_order.toFixed(2)} del orden real del draft (n=${t.n_test_drafted})`}
        />
        <MetricTile
          label="Top-30 que llegaron a rotación+"
          value={`${t.top30_hits_model}`}
          sub={`El draft real (1ª ronda universitaria): ${t.top30_hits_draft_first_round}`}
        />
        <MetricTile
          label="Mercado: predice drafteados (AUC)"
          value={m.auc_drafted.toFixed(3)}
          sub={`Spearman con el pick real ${m.spearman_pick.toFixed(2)} en ${span(m.test_seasons)}`}
        />
      </div>

      {data.early_season && (
        <Card>
          <SectionLabel>Y con los datos que hay a estas alturas de temporada</SectionLabel>
          <p className="mt-2 font-body-sm text-[14px] leading-relaxed text-on-surface-variant">
            Reconstruyendo el tablero que se habría publicado el mismo día ({data.early_season.as_of.split("-").reverse().join("/")})
            en las temporadas {span(data.early_season.test_seasons)}: AUC{" "}
            <b className="text-on-surface">{data.early_season.auc_rotation_plus.toFixed(3)}</b> y
            Spearman entre drafteados{" "}
            <b className="text-on-surface">{data.early_season.spearman_drafted_model.toFixed(2)}</b>{" "}
            (orden real del draft: {data.early_season.spearman_drafted_draft_order.toFixed(2)}). Con
            temporada completa: {t.spearman_drafted_model.toFixed(2)}. En los back-tests, a partir del
            1 de enero el tablero ya rinde como con la temporada completa.
          </p>
        </Card>
      )}

      <Card>
        <SectionLabel>¿Sirve el encaje con el equipo? (validación con drafts 2010–2019)</SectionLabel>
        <p className="mt-2 font-body-sm text-[14px] leading-relaxed text-on-surface-variant">
          Para 470 jugadores universitarios drafteados se calculó su encaje con las carencias reales
          del equipo que los eligió. Controlando por la posición del draft, ese encaje <b className="text-on-surface">no
          predijo</b> su rendimiento NBA (correlación −0,04; intervalo del 90 %: −0,11 a +0,03) ni sus
          minutos, y los equipos tampoco eligieron al que mejor encajaba (51 % de las veces, como una
          moneda). Lo que no se puede medir así es el beneficio colectivo de equilibrar la plantilla. Por
          eso el fit pesa poco por defecto (0,15) y en el mock de predicción empieza en 0.
        </p>
      </Card>

      {data.draft_review && (
        <Card>
          <SectionLabel>Revisión del draft {data.draft_review.draft_year}</SectionLabel>
          <p className="mt-2 font-body-sm text-[14px] leading-relaxed text-on-surface-variant">
            Tablero del {data.draft_review.board_date} frente al draft real (
            {data.draft_review.n_drafted_on_board} drafteados): Spearman con el pick del modelo de
            talento {data.draft_review.spearman_model_vs_pick.toFixed(2)} y del de mercado{" "}
            {data.draft_review.spearman_market_vs_pick.toFixed(2)}. De la lotería real, el top 14 del
            modelo acertó {data.draft_review.lottery_in_model_top14} y el del mercado{" "}
            {data.draft_review.lottery_in_market_top14}. El rendimiento NBA se sabrá en unos años.
          </p>
        </Card>
      )}

      <div className="grid gap-card-gap lg:grid-cols-2">
        <Card>
          <SectionLabel>Qué predice</SectionLabel>
          <div className="mt-3 space-y-3 font-body-sm text-[14px] leading-relaxed text-on-surface-variant">
            <p>
              <b className="text-on-surface">Talento:</b> para cada temporada universitaria, en qué
              tipo de jugador NBA se convirtió ese jugador. El resultado se mide con el VORP de sus
              4 primeras temporadas NBA (eBPM propio a partir del box score, escalado a la dispersión
              del BPM). El ranking usa el valor esperado: probabilidad de cada nivel × su valor
              medio.
            </p>
            <div className="flex flex-wrap gap-3">
              {TIER_KEYS.map((k) => (
                <span key={k} className="inline-flex items-center gap-1.5">
                  <span className="inline-block h-2 w-2 rounded-full" style={{ backgroundColor: TIER_COLOR[k] }} />
                  <span className="text-on-surface">{TIER_LABELS[k]}</span>
                  <span className="font-data-tabular text-[12px]">{data.tier_values[k].toFixed(1)}</span>
                </span>
              ))}
            </div>
            <p>
              <b className="text-on-surface">Mercado:</b> dónde cae el jugador en el draft que sigue
              a esa temporada (lotería / 1ª ronda / 2ª ronda / no drafteado). Sirve para estimar quién
              seguirá disponible en el pick de cada equipo.
            </p>
            <p>
              <b className="text-on-surface">Fit:</b> se miden 7 habilidades (percentiles de box
              score) de cada jugador NBA de la plantilla actual; las peores coberturas de la liga son
              las necesidades. El encaje de un universitario es su perfil ponderado por esas
              necesidades, y la recomendación final suma talento + peso × fit.
            </p>
          </div>
        </Card>
        <Card>
          <SectionLabel>Variables que más pesan en el modelo de talento</SectionLabel>
          <div className="mt-4 space-y-2">
            {data.importance.map((i) => (
              <div key={i.feature} className="flex items-center gap-3">
                <span className="w-48 shrink-0 truncate font-body-sm text-[13px] text-on-surface-variant">
                  {i.label}
                </span>
                <div className="h-2 flex-1 overflow-hidden rounded-full bg-surface-container-highest">
                  <div className="h-full rounded-full bg-brand-orange" style={{ width: `${(i.share / maxImp) * 100}%` }} />
                </div>
                <span className="w-10 text-right font-data-tabular text-[12px]">{pctInt(i.share)}</span>
              </div>
            ))}
          </div>
        </Card>
      </div>

      <div className="grid gap-card-gap lg:grid-cols-2">
        <Card>
          <SectionLabel>Datos</SectionLabel>
          <ul className="mt-3 space-y-1.5 font-body-sm text-[14px] text-on-surface-variant">
            <li>
              {data.data.college_player_seasons.toLocaleString("es-ES")} temporadas universitarias
              (CollegeBasketballData.com), {data.data.talent_training_rows.toLocaleString("es-ES")}{" "}
              con resultado NBA ya observable ({data.data.talent_training_seasons.join("–")}).
            </li>
            <li>
              {data.data.nba_players_linked.toLocaleString("es-ES")} jugadores NBA enlazados con su
              etapa universitaria (stats.nba.com).
            </li>
            <li>
              {data.data.prospects.toLocaleString("es-ES")} universitarios en el tablero y{" "}
              {data.data.nba_players} jugadores en plantillas NBA actuales.
            </li>
            <li>Validación estrictamente temporal: entrena en años antiguos, mide en años nuevos.</li>
          </ul>
        </Card>
        <Card>
          <SectionLabel>Límites conocidos</SectionLabel>
          <ul className="mt-3 list-disc space-y-1.5 pl-5 font-body-sm text-[14px] text-on-surface-variant">
            <li>Solo NCAA D-I: no cubre internacionales, G League ni Overtime Elite.</li>
            <li>
              Con pocas semanas de temporada las cifras son ruidosas; se suavizan con la temporada
              anterior y con la media de su posición, y se estabilizan hacia enero.
            </li>
            <li>
              Sin edad exacta (se aproxima con los años desde el instituto), medidas del Combine ni
              scouting: los equipos NBA sí los tienen.
            </li>
            <li>La defensa solo se ve a través de robos y tapones.</li>
            <li>El pick proyectado sale del balance actual: no simula la lotería ni los traspasos de picks.</li>
            <li>
              Fit financiero aproximado: cifras del convenio 2027-28 proyectadas y salarios por equipo
              introducidos a mano (config/team_payroll.csv).
            </li>
          </ul>
        </Card>
      </div>
    </>
  );
}
