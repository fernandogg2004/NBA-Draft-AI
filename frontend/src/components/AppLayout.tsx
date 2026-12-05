import { NavLink, Outlet, useOutletContext } from "react-router-dom";
import { api } from "../lib/api";
import type { Meta } from "../lib/types";
import { useAsync } from "../lib/useAsync";

const NAV = [
  { to: "/board", label: "Tablero" },
  { to: "/teams", label: "Equipos" },
  { to: "/mock", label: "Mock draft" },
  { to: "/compare", label: "Comparar" },
  { to: "/my-board", label: "Mi tablero" },
  { to: "/model", label: "Cómo funciona" },
];

export interface LayoutContext {
  meta: Meta | null;
}

export const useMeta = () => useOutletContext<LayoutContext>().meta;

const day = (iso: string) =>
  new Date(iso).toLocaleDateString("es-ES", { day: "numeric", month: "short" });

/** App shell: a light top bar (brand, sections, data freshness) over a paper canvas. */
export function AppLayout() {
  const { data: meta } = useAsync(() => api.meta(), []);
  return (
    <div className="flex h-screen flex-col overflow-hidden bg-paper text-ink">
      <header className="z-10 shrink-0 border-b border-line bg-sheet">
        <div className="mx-auto flex max-w-[1440px] items-center gap-6 px-4 md:px-container-padding">
          <NavLink to="/board" className="flex items-baseline gap-2 py-3">
            <span className="font-display text-[26px] font-extrabold leading-none tracking-tight text-ink">
              Draft room
            </span>
            {meta && (
              <span className="font-display text-[26px] font-extrabold leading-none text-ball">
                {meta.draft_year}
              </span>
            )}
          </NavLink>
          <nav className="flex flex-1 items-stretch gap-1 overflow-x-auto whitespace-nowrap [scrollbar-width:none]" aria-label="Secciones">
            {NAV.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                className={({ isActive }) =>
                  [
                    "flex items-center border-b-2 px-3 py-4 text-[14px] font-medium transition-colors",
                    isActive
                      ? "border-ball text-ink"
                      : "border-transparent text-ink-2 hover:text-ink",
                  ].join(" ")
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>
          {meta && (
            <p
              className="hidden text-right text-[12px] leading-tight text-ink-3 lg:block"
              title={`NCAA ${meta.college_season - 1}-${String(meta.college_season).slice(2)}, NBA ${meta.nba_season}`}
            >
              Datos del {day(meta.created_at)}
              {meta.nba_data_as_of && (
                <span className="block">Plantillas NBA del {day(meta.nba_data_as_of)}</span>
              )}
            </p>
          )}
        </div>
      </header>
      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto flex max-w-[1440px] flex-col gap-card-gap px-4 py-6 md:px-container-padding [&>*]:shrink-0">
          <Outlet context={{ meta } satisfies LayoutContext} />
        </div>
      </main>
    </div>
  );
}
