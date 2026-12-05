/**
 * "Draft room" design system: a light scouting-board look.
 *
 * Paper and ink: a cool paper ground, white sheets, deep navy ink. One accent, the ball orange.
 * Player identity comes from the archetype colours (validated categorical palette, also the
 * jersey colours of the player illustrations). Outcome tiers are an ORDERED scale, so they use a
 * single-hue sequential ramp (light = no NBA, dark = star).
 *
 * The older Material-style token names (surface-container, on-surface-variant, ...) are kept as
 * aliases of the new roles so every component speaks the same palette.
 */
const paper = "#F3F5F8";
const sheet = "#FFFFFF";
const sheetAlt = "#EEF1F5";
const line = "#DDE2E9";
const ink = "#14213D";
const ink2 = "#5B6579";
const ink3 = "#8A93A4";
const ball = "#E8590C";
const ballDeep = "#B8460A";
const court = "#1C7ED6";

/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        paper, sheet, "sheet-alt": sheetAlt, line, ink, "ink-2": ink2, "ink-3": ink3,
        ball, "ball-deep": ballDeep, court,
        // aliases used across the components
        background: paper,
        surface: sheet,
        "surface-container": sheet,
        "surface-container-low": sheet,
        "surface-container-lowest": paper,
        "surface-container-high": sheetAlt,
        "surface-container-highest": sheetAlt,
        "surface-variant": sheetAlt,
        "outline-variant": line,
        outline: ink3,
        "on-background": ink,
        "on-surface": ink,
        "on-surface-variant": ink2,
        primary: ballDeep,
        "primary-container": ball,
        "on-primary": "#FFFFFF",
        "brand-orange": ball,
        "brand-blue": court,
        "muted-pill": ink3,
        error: "#C92A2A",
        "error-container": "#FFE3E3",
        tier: {
          none: "#E6E9EE",
          fringe: "#FFD8A8",
          rotation: "#FFA94D",
          starter: "#E8590C",
          star: "#8F3A08",
        },
        arch: {
          scoring: "#E8590C",
          shooting: "#1C7ED6",
          playmaking: "#2B9348",
          rebounding: "#7048E8",
          rim_protection: "#D6336C",
          perimeter_defense: "#00A3A3",
          size: "#C99700",
        },
      },
      borderRadius: {
        DEFAULT: "6px",
        md: "8px",
        lg: "10px",
        xl: "14px",
        full: "9999px",
      },
      spacing: {
        gutter: "16px",
        "card-gap": "20px",
        "container-padding": "28px",
        unit: "4px",
      },
      fontFamily: {
        sans: ['"IBM Plex Sans"', "system-ui", "sans-serif"],
        display: ['"Big Shoulders Display"', '"IBM Plex Sans"', "sans-serif"],
        "display-num": ['"Big Shoulders Display"', "sans-serif"],
        "data-tabular": ['"IBM Plex Sans"', "sans-serif"],
        "body-sm": ['"IBM Plex Sans"', "sans-serif"],
        "body-lg": ['"IBM Plex Sans"', "sans-serif"],
        "headline-md": ['"Big Shoulders Display"', "sans-serif"],
        "headline-lg": ['"Big Shoulders Display"', "sans-serif"],
        "headline-sm": ['"IBM Plex Sans"', "sans-serif"],
        "label-caps": ['"IBM Plex Sans"', "sans-serif"],
      },
      fontSize: {
        "display-num": ["44px", { lineHeight: "1", fontWeight: "800" }],
        "body-sm": ["14px", { lineHeight: "1.5", fontWeight: "400" }],
        "body-lg": ["16px", { lineHeight: "1.6", fontWeight: "400" }],
        "data-tabular": ["14px", { lineHeight: "1.2", fontWeight: "500" }],
        "headline-sm": ["17px", { lineHeight: "1.3", fontWeight: "600" }],
        "headline-md": ["28px", { lineHeight: "1.1", fontWeight: "800" }],
        "headline-lg": ["44px", { lineHeight: "1", fontWeight: "800" }],
        "label-caps": ["12.5px", { lineHeight: "1.3", fontWeight: "600" }],
      },
    },
  },
  plugins: [],
};
