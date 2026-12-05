/**
 * Scene illustrations for page headers and empty states (unDraw, recoloured to the palette).
 * Each scene is its own chunk, loaded only on the page that shows it.
 */
import { useEffect, useState } from "react";

const SCENES = {
  fans: () => import("../assets/illustrations/fans.svg?raw"),
  gameDay: () => import("../assets/illustrations/game-day.svg?raw"),
  scores: () => import("../assets/illustrations/sports-scores.svg?raw"),
  tactics: () => import("../assets/illustrations/tactics.svg?raw"),
};

export function SceneArt({
  scene,
  className = "",
  color = "#E8590C",
}: {
  scene: keyof typeof SCENES;
  className?: string;
  color?: string;
}) {
  const [html, setHtml] = useState("");
  useEffect(() => {
    let live = true;
    SCENES[scene]().then((m) => live && setHtml(m.default.replace(/#6c63ff/gi, color)));
    return () => {
      live = false;
    };
  }, [scene, color]);
  return (
    <span
      className={`player-art block ${className}`}
      aria-hidden="true"
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
