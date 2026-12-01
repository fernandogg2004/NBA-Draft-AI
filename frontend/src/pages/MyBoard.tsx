import { Link } from "react-router-dom";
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
            className="rounded-md border border-outline-variant px-3 py-1.5 font-label-caps text-label-caps text-on-surface enabled:hover:bg-surface-variant disabled:opacity-40"
          >
            CSV
          </button>
        }
      />
      {board.entries.length === 0 ? (
        <Card>
          <p className="font-body-sm text-on-surface-variant">
            Aún no has añadido a nadie. Abre la ficha de un jugador desde el{" "}
            <Link to="/board" className="text-primary">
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
                <span className="w-6 text-right font-data-tabular text-brand-orange">{i + 1}</span>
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
                  className="min-w-[200px] flex-[2] rounded-md border border-outline-variant bg-surface-container-high px-3 py-1.5 font-body-sm text-[13px] text-on-surface"
                />
                <div className="flex gap-1">
                  <button onClick={() => board.move(i, -1)} disabled={i === 0} className="rounded border border-outline-variant px-2 py-1 text-[12px] disabled:opacity-30" aria-label="Subir">
                    ▲
                  </button>
                  <button onClick={() => board.move(i, 1)} disabled={i === board.entries.length - 1} className="rounded border border-outline-variant px-2 py-1 text-[12px] disabled:opacity-30" aria-label="Bajar">
                    ▼
                  </button>
                  <button onClick={() => board.remove(e.athlete_id)} className="rounded border border-outline-variant px-2 py-1 text-[12px] text-red-400" aria-label="Quitar">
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
