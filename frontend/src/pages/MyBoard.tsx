import { Link } from "react-router-dom";
import { SceneArt } from "../components/SceneArt";
import { Card, PageHeader } from "../components/ui";
import { downloadCsv } from "../lib/csv";
import { useMyBoard } from "../lib/myboard";

export function MyBoardPage() {
  const board = useMyBoard();
  return (
    <>
      <PageHeader
        title="Mi tablero"
        subtitle="Tu propio orden de prospectos, con notas. Se guarda en este navegador (no se comparte ni sale de tu equipo). Añade jugadores desde su ficha."
        actions={
          <button
            disabled={!board.entries.length}
            onClick={() =>
              downloadCsv("mi-tablero.csv", board.entries, [
                { header: "orden", value: (e) => board.entries.indexOf(e) + 1 },
                { header: "jugador", value: (e) => e.name },
                { header: "universidad", value: (e) => e.team },
                { header: "notas", value: (e) => e.note },
              ])
            }
            className="rounded-full border border-line bg-sheet px-3.5 py-1.5 text-[13px] font-medium text-ink enabled:hover:border-ink-3 disabled:opacity-40"
          >
            CSV
          </button>
        }
      />
      {board.entries.length === 0 ? (
        <Card className="flex flex-col items-center gap-4 py-10 text-center">
          <SceneArt scene="fans" className="h-40 w-64" />
          <p className="max-w-[48ch] text-[15px] text-ink-2">
            Aún no has añadido a nadie. Abre la ficha de un jugador desde el{" "}
            <Link to="/board" className="font-semibold text-ball-deep underline-offset-2 hover:underline">
              tablero
            </Link>{" "}
            y pulsa «Añadir a mi tablero».
          </p>
        </Card>
      ) : (
        <Card padded={false}>
          <ol>
            {board.entries.map((e, i) => (
              <li
                key={e.athlete_id}
                className="flex flex-wrap items-center gap-3 border-b border-outline-variant/40 px-4 py-3"
              >
                <span className="w-8 text-right font-display text-[24px] font-extrabold text-ball">{i + 1}</span>
                <div className="min-w-[160px] flex-1">
                  <Link to={`/prospect/${e.athlete_id}`} className="font-body-sm font-semibold text-on-surface hover:text-primary">
                    {e.name}
                  </Link>
                  <p className="font-body-sm text-[12px] text-on-surface-variant">{e.team}</p>
                </div>
                <input
                  value={e.note}
                  onChange={(ev) => board.setNote(e.athlete_id, ev.target.value)}
                  placeholder="Notas…"
                  className="min-w-[200px] flex-[2] rounded-md border border-line bg-sheet px-3 py-1.5 font-body-sm text-[13px] text-on-surface"
                />
                <div className="flex gap-1">
                  <button onClick={() => board.move(i, -1)} disabled={i === 0} className="rounded border border-outline-variant px-2 py-1 text-[12px] disabled:opacity-30" aria-label="Subir">
                    ▲
                  </button>
                  <button onClick={() => board.move(i, 1)} disabled={i === board.entries.length - 1} className="rounded border border-outline-variant px-2 py-1 text-[12px] disabled:opacity-30" aria-label="Bajar">
                    ▼
                  </button>
                  <button onClick={() => board.remove(e.athlete_id)} className="rounded border border-outline-variant px-2 py-1 text-[12px] text-[#C92A2A]" aria-label="Quitar">
                    ✕
                  </button>
                </div>
              </li>
            ))}
          </ol>
        </Card>
      )}
    </>
  );
}
