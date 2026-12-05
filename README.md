# NBA Draft AI

[![CI](https://github.com/fernandogg2004/NBA-Draft-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/fernandogg2004/NBA-Draft-AI/actions/workflows/ci.yml)

Herramienta de apoyo para el draft de la NBA. Responde dos preguntas sobre los jugadores
universitarios **de la temporada en curso**:

1. **¿Quién va a ser bueno en la NBA?** Un modelo de talento proyecta en qué tipo de jugador NBA
   se convertirá cada universitario (sin NBA / marginal / rotación / titular / estrella).
2. **¿Quién le conviene a mi equipo?** Para cada uno de los 30 equipos, detecta qué le falta a su
   rotación actual y recomienda a los mejores universitarios **disponibles en su pick**,
   combinando talento, encaje y la situación del equipo (compitiendo o reconstruyendo).
3. **¿Cómo puede salir el draft?** Un **mock draft** completo (1 o 2 rondas) en el que cada equipo
   elige por orden, con la lotería sorteada o por balance y los picks traspasados.

El proyecto se actualiza solo de temporada en temporada: el año del draft se deduce de la fecha
(desde octubre se proyecta el draft del verano siguiente). Hoy proyecta el **draft de 2027** con la
temporada NCAA 2026-27 y las plantillas NBA 2026-27.

---

## Cómo funciona

```
CollegeBasketballData ─┐                         ┌─ modelo de TALENTO ──┐
  (stats, plantillas,   ├─ variables por temporada ┤                      ├─ tablero 2027
   ranking de recruits) │   universitaria          └─ modelo de MERCADO ──┘      │
stats.nba.com ──────────┴─ etiquetas: qué fue cada                               │
  (draft, temporadas,       jugador en la NBA          plantillas NBA actuales ──┴─ fit por equipo
   plantillas, clasif.)
```

**Unidad de análisis:** cada temporada universitaria de cada jugador de NCAA D-I desde 2006
(~89.000). Cada una lleva el resultado NBA que ese jugador tuvo después.

**Etiquetas.** Se enlaza a cada universitario con su ficha NBA (nombre + ventana temporal +
universidad para desempatar; 98% de los picks universitarios enlazados) y se mide su **VORP en
las 4 primeras temporadas NBA**. El VORP se calcula sobre un eBPM propio (box plus-minus estimado a
partir del box score, centrado por temporada y escalado a la dispersión del BPM real), porque el
BPM de Basketball-Reference no se puede obtener legalmente. Niveles: menos de 500 minutos = *sin NBA*,
VORP < 1 = *marginal*, < 4 = *rotación*, < 10 = *titular*, ≥ 10 = *estrella*. Los jugadores que no
llegan también cuentan, así que no hay sesgo de supervivencia.

**Variables** (solo lo que se sabe *durante* la temporada universitaria: sin pick, sin Combine):
producción por 40 minutos y porcentajes de tiro con *shrinkage* hacia la media de su posición,
normalizados por temporada (la era del triple movió todas las medias); uso, ratings, PORPAG, win
shares; minutos y titularidades; año universitario (sobrevive a transferencias); altura y peso;
ranking de reclutamiento y años desde el instituto (aproximación a la edad: no hay fechas de
nacimiento para universitarios actuales); y el **nivel del equipo ajustado por rival (SRS)** y la
media de su conferencia, calculados por mínimos cuadrados con los ~5.500 resultados de cada
temporada. En la temporada en curso se suman las estadísticas completas de la temporada anterior
y se aplica un *shrinkage* mayor (350 minutos ficticios), para que una racha de 8 partidos no
domine. Ambos valores están ajustados con
*back-tests* de principio de temporada (ver Resultados).

**Modelos.** Dos modelos **ordinales** de LightGBM con *extra trees* (un clasificador binario por
umbral, P(nivel ≥ k), con corrección isotónica si dos umbrales se cruzan):

- **Talento**: nivel NBA futuro. El tablero se ordena por el **valor esperado** = Σ P(nivel) × VORP
  medio del nivel.
- **Mercado**: dónde cae el jugador en el draft siguiente (lotería / 1ª ronda / 2ª ronda / no
  drafteado). Sustituye al consenso de mock drafts y sirve para estimar quién sigue disponible en
  cada pick.

Explicaciones por jugador: TreeSHAP de LightGBM trasladado al valor esperado. Comparables:
temporadas universitarias históricas más parecidas (estilo + producción) y en qué acabaron.

**Fit por equipo.** Siete habilidades en percentiles de box score (anotación, tiro exterior,
creación/pase, rebote, protección del aro, defensa exterior vía robos, físico). Los jugadores NBA
se miden contra jugadores NBA y los universitarios contra universitarios drafteados. La cobertura
de cada habilidad en un equipo es la media de sus dos mejores especialistas y la media ponderada
por minutos de su rotación. La **necesidad** es su puesto entre los 30 equipos. El fit de un
universitario es su perfil ponderado por esas necesidades, y la recomendación es
`z(talento) + peso × z(fit)` entre los jugadores que el modelo de mercado no espera que se vayan
antes del pick. El pick sale de la clasificación actual y se puede cambiar en la interfaz. Cada
recomendación lleva una frase que explica el porqué.

**¿Sirve el encaje? Validación con drafts 2010–2019.** Para 470 universitarios drafteados se
calculó su encaje con las carencias reales del equipo que los eligió. Controlando por la posición
del draft, el encaje **no predijo** su rendimiento NBA (correlación parcial −0,04; IC 90 % −0,11 a
+0,03) ni sus minutos, y los equipos tampoco eligieron al que mejor encajaba (51 % de las veces).
No mide el beneficio colectivo de equilibrar la plantilla, que estos datos no permiten medir. Por
eso el fit es un desempate: peso 0,15 por defecto en las recomendaciones y 0 en el mock de
predicción.

**Situación del equipo (fit financiero).** Con el pick fijado, el contrato de rookie cuesta lo
mismo elija a quien elija, así que lo que cambia la decisión es qué necesita el equipo: uno que
compite (buen balance o masa salarial por encima del impuesto) prima la **fiabilidad**
(P(rotación+)); uno que reconstruye prima el **techo** (P(titular+) y P(estrella)). Se suma como
`peso × z(preferencia)`. También se muestran el coste del contrato del pick y el valor esperado
en $ (orientativo). Cifras del convenio en `config/cba.toml` (2026-27 oficiales, 2027-28
proyectadas) y masa salarial y situación de cada equipo en `config/team_payroll.csv` (Spotrac).
Manda el balance: un equipo que pierde está reconstruyendo aunque pague mucho; la masa salarial
solo decide en los equipos intermedios.

**Orden del draft y mock.** Lotería con las probabilidades oficiales desde 2019 (cálculo exacto y
sorteo aleatorio), picks traspasados en `config/pick_ownership.csv` (tomados del orden completo
del draft 2027 de Tankathon; las protecciones se resuelven según la clasificación de ese día). En el mock, cada equipo elige entre los que quedan según una estrategia:
*predicción* (como suele elegir la liga, modelo de mercado), *ideal* (modelo de talento) o mezcla;
fit y situación del equipo se pueden añadir con sus deslizadores.

**Mi tablero.** Lista personal de prospectos con notas y orden propio, guardada en el navegador.

**Revisión post-draft.** Tras cada draft, la build compara la última foto del tablero anterior al
draft con los picks reales y lo muestra en la página del modelo.

**Incertidumbre del ranking.** El modelo de talento se reentrena 6 veces con el 70% de los
jugadores de entrenamiento. Cada prospecto muestra el rango de puestos (percentiles 10–90) que
obtiene: "#3 (1–10)". Mide el desacuerdo del modelo, no lo incierta que es una carrera (para eso
están las probabilidades por nivel).

**Histórico.** Cada build guarda una foto del tablero en `artifacts/history/`. El tablero muestra
cuántos puestos ha subido o bajado cada jugador en ~7 días y la ficha muestra su evolución.

## Resultados (evaluación temporal honesta)

Se entrena con temporadas antiguas, se ajusta en las dos siguientes y se mide en las tres más
recientes con resultado NBA ya observable (2017–2019), que el modelo nunca vio. Valores de la
última build:

| Métrica | Modelo | Referencia |
|---|---|---|
| AUC "llegará a jugador de rotación" (12.221 temporadas) | **0,961** | — |
| Spearman con el VORP real, entre los drafteados (n=148) | **0,36** | 0,30 el orden real del draft |
| Top-30 por temporada que llegaron a rotación+ | 29 | 36 la 1ª ronda real |
| AUC "será drafteado" (mercado, 2024–2026) | **0,984** | — |

**¿Y a principio de temporada?** CollegeBasketballData sirve estadísticas acumuladas hasta una
fecha, así que se puede reconstruir el tablero que se habría publicado el mismo día en temporadas
pasadas (`scripts/early_season_study.py`; el build lo recalcula para la fecha de hoy):

| Fecha del tablero (test 2017–2019) | AUC | Spearman drafteados |
|---|---|---|
| 1 de diciembre | 0,929 | 0,29 (orden real del draft: 0,30) |
| 1 de enero | 0,951 | 0,35 |
| 1 de febrero | 0,959 | 0,35 |
| temporada completa | 0,961 | 0,36 |

En diciembre el tablero vale lo mismo que el orden en que se acaba drafteando; desde enero rinde
como con la temporada entera.

**Cómo se mejoró el modelo (y qué no funcionó).** Cada cambio se decidió con validación cruzada
temporal en años de desarrollo (test 2010–16), sin tocar 2017–19 hasta el final; solo se adoptó lo
que mejoraba de forma consistente log-loss, AUC y ordenación:

- Adoptado: SRS en lugar del nivel bruto de equipo (log-loss 0,19 → 0,13, AUC 0,92 → 0,95),
  *extra trees*, más rondas de boosting, edad aproximada y suavizado de principio de temporada.
- Probado sin mejora: trayectoria respecto a la temporada anterior, 11 combinaciones de
  hiperparámetros, restricciones monótonas, poda de variables, papel en el equipo, nota compuesta
  de reclutamiento, filtros de minutos, ventanas de entrenamiento más cortas y mezcla con el
  modelo de mercado.
- Descartado por datos defectuosos: ritmo de juego y ratings ajustados que publica la API (solo
  desde 2014 y con escalas incoherentes).
- Lo que queda exige datos no gratuitos o inexistentes para universitarios: tracking, scouting,
  edad exacta, Combine durante la temporada.

Lectura: con solo información pública de la temporada, el modelo **ordena a los drafteados algo
mejor que el propio draft** en 2017–19; en los años de desarrollo quedó algo por debajo, así que
la ventaja no es estable. Pero los equipos aciertan más en la parte alta (entrevistas, medidas,
edad exacta, scouting en vídeo), así que el tablero es una segunda opinión, no un sustituto.
`artifacts/metrics.json` guarda las métricas de cada build.

## Uso

Requiere Python ≥ 3.11, Node 20+ y una clave gratuita de
[CollegeBasketballData](https://collegebasketballdata.com/key). stats.nba.com bloquea IPs de
centros de datos: la descarga debe hacerse desde una conexión doméstica.

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows  (source .venv/bin/activate en macOS/Linux)
pip install -e ".[build,dev]"
setx CBD_API_KEY "tu-clave"            # Windows  (export CBD_API_KEY=... en bash)

python -m nba_draft.build              # descarga (con caché) + entrena + genera artifacts/
cd frontend && npm install && npm run build && cd ..
uvicorn api.main:app                   # app completa en http://localhost:8000
```

- La primera build descarga ~20 temporadas (unos minutos). Después solo se refrescan los datos de la
  temporada en curso cuando tienen más de 12 horas: vuelve a ejecutar `python -m nba_draft.build`
  para actualizar el tablero.
- Edita `config/pick_ownership.csv` (picks traspasados) y `config/team_payroll.csv` (masa salarial)
  y reinicia la API: no hace falta reconstruir.
- `python -m nba_draft.build --offline` usa solo la caché. `--draft-year 2028` fuerza otro año
  (también vale la variable `NBA_DRAFT_SEASON`).
- Desarrollo del frontend con recarga en caliente: `uvicorn api.main:app --reload` y
  `cd frontend && npm run dev` (http://localhost:5173, redirige `/api` al puerto 8000).
  `VITE_API_BASE` cambia la URL de la API en producción.

### Web pública (Vercel) y actualización automática

La app está en **https://nba-draft-ai-nine.vercel.app** y se actualiza sola, sin depender de ningún
ordenador. El workflow `.github/workflows/refresh.yml` se ejecuta cada 8 horas (y en cada push a
`main`): reconstruye el tablero en GitHub Actions y lo despliega en Vercel.

- stats.nba.com bloquea las máquinas de la nube. Si falla, la build usa la copia NBA de
  `data_snapshot/nba/` (plantillas, clasificación y temporadas; ~0,7 MB) y la web muestra su fecha.
- **Clasificación siempre al día (opcional, gratis):** con una clave gratuita de
  [balldontlie](https://app.balldontlie.io) en el secreto `BALLDONTLIE_API_KEY`, la clasificación
  (que fija el orden del draft y la situación de cada equipo) se recalcula en cada build a partir
  de los resultados de los partidos. Las plantillas no están en su plan gratuito y siguen saliendo
  de la copia.
  Cada build hecha desde un ordenador personal (donde stats.nba.com sí responde) la refresca:
  haz commit de esa carpeta de vez en cuando para tener al día la parte NBA.
- La caché de datos de CBD y el histórico del tablero se conservan entre ejecuciones con
  `actions/cache`. Con la caché, cada ejecución gasta unas pocas llamadas a CBD (la primera,
  ~200), dentro del plan gratuito.
- Secretos del repositorio: `CBD_API_KEY`, `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID`
  y, opcional, `BALLDONTLIE_API_KEY`. Todo funciona con planes gratuitos.
- En Vercel solo se sirve la app (polars + FastAPI). Las librerías de entrenamiento están en el
  extra `[build]` y no se suben.

### API

| Ruta | Qué devuelve |
|---|---|
| `GET /api/meta` | temporada, fecha de los datos, conferencias, etiquetas |
| `GET /api/prospects` | tablero (`q`, `position`=G/F/C, `conference`, `max_class_year`, `sort`=ev/market/name, `limit`, `offset`) |
| `GET /api/prospects/{id}` | ficha: probabilidades, mercado, habilidades, explicación, comparables e histórico |
| `GET /api/teams` | 30 equipos con balance, pick proyectado y principales carencias |
| `GET /api/teams/{abbr}` | carencias detalladas y plantilla con habilidades |
| `GET /api/teams/{abbr}/board` | recomendaciones (`pick`, `fit_weight`, `financial_weight`, `available_only`) |
| `GET /api/mock` | mock draft (`rounds`, `strategy`=market/model/blend, `fit_weight`, `financial_weight`, `lottery`=projected/random, `seed`) |
| `GET /api/model` | métricas de evaluación e importancia de variables |

### Calidad

```bash
pytest            # incluye una build completa sobre datos sintéticos + todas las rutas HTTP
# test de humo en navegador (Playwright), como en la CI:
python scripts/demo_artifacts.py artifacts-demo
NBA_DRAFT_ARTIFACTS=artifacts-demo uvicorn api.main:app &
cd frontend && npm run build && npx playwright test
ruff check src tests api
mypy              # strict
```

## Estructura

```
src/nba_draft/
  settings.py   temporadas (derivadas de la fecha), rutas, umbrales
  ingest/       clientes con caché de CollegeBasketballData y stats.nba.com
  data/         parsers, eBPM/VORP, enlace universidad↔NBA, etiquetas, SRS de equipos
  features.py   variables por temporada universitaria
  models.py     modelos ordinales LightGBM (talento y mercado)
  evaluate.py   evaluación temporal
  skills.py     perfiles de 7 habilidades (universidad y NBA)
  fit.py        necesidades de cada equipo y recomendación talento + fit
  financial.py  convenio, coste de contratos de rookie y modo compitiendo/reconstruyendo
  draft_order.py lotería, propiedad de picks y orden del draft
  mock.py       mock draft completo
  history.py    fotos diarias del tablero y tendencias
  early.py      back-tests de principio de temporada
  uncertainty.py rangos de puesto (reentrenos con submuestras)
  ingest/bdl.py clasificación NBA desde balldontlie (plan gratuito)
  build.py      pipeline completo -> artifacts/
  service.py    consultas sobre los artifacts (lo usa la API)
api/main.py     FastAPI (también sirve el frontend compilado)
frontend/       React + Vite + Tailwind (Tablero, Jugador, Equipos, Mock draft, Comparar,
                Mi tablero, Modelo); e2e/ = test de humo en navegador
config/         convenio (cba.toml), picks traspasados y masa salarial (editables)
scripts/        back-test de principio de temporada y artefactos sintéticos para el e2e
tests/          pytest (datos sintéticos, sin red)
```

## Límites

- Solo NCAA D-I: no cubre internacionales, G League ni Overtime Elite. Revisado: los ~12
  internacionales por draft vienen de ligas muy distintas (Francia, NBL, ABA, ACB, G League) y no
  hay una fuente gratuita y con condiciones claras que las cubra; con tan pocos casos un modelo
  propio no sería fiable, así que no se proyectan en vez de inventarlos.
- Al inicio de temporada hay pocos partidos: en diciembre el tablero acierta como el orden real del
  draft y desde enero como con la temporada completa (medido con back-tests).
- Sin edad exacta (se aproxima con los años desde el instituto, solo para jugadores con ranking de
  reclutamiento), sin Combine y sin scouting.
- La defensa solo se ve a través de robos y tapones, y el eBPM es una aproximación transparente, no
  el BPM oficial.
- La lotería asume que los 14 peores balances no llegan a playoffs (no simula el play-in). Los
  picks traspasados, con sus protecciones, hay que mantenerlos a mano.
- Las cifras del convenio 2027-28 son proyecciones, no hay fuente gratuita de salarios, y el valor
  en $ es orientativo (reglas aproximadas de $/victoria).

## Pendiente

- Plantillas NBA actualizadas desde la nube (no hay fuente gratuita accesible desde servidores):
  hoy se refrescan con una build local y el commit de `data_snapshot/nba/`.
- Prospectos internacionales y de la G League (ver Límites).
- Edad exacta para todos los prospectos.

## Créditos

Las ilustraciones de `frontend/src/assets/illustrations/` son de [unDraw](https://undraw.co)
(licencia libre, sin atribución obligatoria), recoloreadas en la propia app. Ninguna representa a un
jugador real: todos los prospectos comparten el mismo atleta genérico, con la camiseta del color de
su perfil y su puesto en el tablero como dorsal.
