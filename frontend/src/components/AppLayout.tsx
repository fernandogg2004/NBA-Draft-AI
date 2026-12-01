import { NavLink, Outlet, useOutletContext } from "react-router-dom";
import { api } from "../lib/api";
import type { Meta } from "../lib/types";
import { useAsync } from "../lib/useAsync";
import { Icon } from "./Icon";

const NAV = [
  { to: "/board", icon: "leaderboard", label: "Tablero" },
  { to: "/teams", icon: "groups", label: "Equipos" },
  { to: "/mock", icon: "format_list_numbered", label: "Mock draft" },
  { to: "/compare", icon: "compare_arrows", label: "Comparar" },
  { to: "/my-board", icon: "bookmark", label: "Mi tablero" },
  { to: "/model", icon: "insights", label: "Modelo" },
];

export interface LayoutContext {
  meta: Meta | null;
}

export const useMeta = () => useOutletContext<LayoutContext>().meta;

/** App shell: sidebar navigation + a slim status ribbon with the data snapshot. */
export function AppLayout() {
  const { data: meta } = useAsync(() => api.meta(), []);
  const built = meta ? new Date(meta.created_at).toLocaleString("es-ES") : "";
  return (
    <div className="flex h-screen overflow-hidden bg-background text-on-background">
      <nav className="fixed left-0 top-0 z-20 hidden h-full w-[240px] flex-col border-r border-outline-variant bg-surface py-6 md:flex">
        <div className="mb-8 flex items-center gap-3 px-container-padding">
          <div className="flex h-10 w-10 items-center justify-center rounded-full border border-outline-variant bg-surface-container-highest">
            <Icon name="sports_basketball" className="text-brand-orange" size={24} />
          </div>
          <div>
            <p className="font-headline-sm text-headline-sm font-bold text-primary">NBA Draft AI</p>
            <p className="font-label-caps text-label-caps text-on-surface-variant">
              {meta ? `Draft ${meta.draft_year}` : "…"}
            </p>
          </div>
        </div>
        <ul className="flex-1 space-y-1 px-4">
          {NAV.map((item) => (
            <li key={item.to}>
              <NavLink
                to={item.to}
                className={({ isActive }) =>
                  [
                    "flex items-center gap-3 rounded-md px-4 py-3 font-label-caps text-label-caps transition-colors",
                    isActive
                      ? "border-r-2 border-primary bg-surface-variant/30 font-bold text-primary"
                      : "text-on-surface-variant hover:bg-surface-variant",
                  ].join(" ")
                }
              >
                <Icon name={item.icon} size={22} />
                <span>{item.label}</span>
              </NavLink>
            </li>
          ))}
        </ul>
        {meta && (
          <div className="mx-4 rounded-md border border-outline-variant bg-surface-container-lowest px-3 py-2">
            <p className="font-label-caps text-[10px] text-on-surface-variant">
              NCAA {meta.college_season - 1}-{String(meta.college_season).slice(2)} · NBA{" "}
              {meta.nba_season}
            </p>
            <p className="mt-1 font-body-sm text-[11px] text-on-surface-variant/80">
              Datos actualizados: {built}
            </p>
            {meta.nba_data_as_of && (
              <p className="font-body-sm text-[11px] text-on-surface-variant/80">
                Plantillas NBA: {new Date(meta.nba_data_as_of).toLocaleDateString("es-ES")}
              </p>
            )}
            {meta.standings_as_of && meta.standings_as_of !== meta.nba_data_as_of && (
              <p className="font-body-sm text-[11px] text-on-surface-variant/80">
                Clasificación NBA: {new Date(meta.standings_as_of).toLocaleDateString("es-ES")}
              </p>
            )}
          </div>
        )}
      </nav>

      <div className="flex h-full w-full flex-1 flex-col md:ml-[240px] md:w-[calc(100%-240px)]">
        {/* mobile nav */}
        <div className="flex items-center gap-4 overflow-x-auto whitespace-nowrap border-b border-outline-variant bg-surface px-gutter py-3 md:hidden">
          <Icon name="sports_basketball" className="text-brand-orange" size={22} />
          {NAV.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) =>
                `font-label-caps text-label-caps ${isActive ? "text-primary" : "text-on-surface-variant"}`
              }
            >
              {item.label}
            </NavLink>
          ))}
        </div>
        <div className="flex items-center gap-2 border-b border-outline-variant bg-surface-container-lowest px-container-padding py-1.5">
          <Icon name="info" size={14} className="text-brand-orange" />
          <p className="font-label-caps text-[10px] text-on-surface-variant">
            Proyecciones con la temporada universitaria en curso (pocas semanas de datos) · Solo
            NCAA D-I · Las habilidades son percentiles de box score: la defensa solo se ve vía robos y
            tapones
          </p>
        </div>
        <main className="relative flex flex-1 flex-col gap-card-gap overflow-y-auto bg-background p-4 md:p-container-padding [&>*]:shrink-0">
          <Outlet context={{ meta } satisfies LayoutContext} />
        </main>
      </div>
    </div>
  );
}
