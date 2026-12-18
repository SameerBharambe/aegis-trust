/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        bg: "rgb(var(--bg) / <alpha-value>)",
        surface: "rgb(var(--surface) / <alpha-value>)",
        "surface-2": "rgb(var(--surface-2) / <alpha-value>)",
        "surface-3": "rgb(var(--surface-3) / <alpha-value>)",
        line: "rgb(var(--line) / <alpha-value>)",
        "line-strong": "rgb(var(--line-strong) / <alpha-value>)",
        ink: "rgb(var(--ink) / <alpha-value>)",
        muted: "rgb(var(--muted) / <alpha-value>)",
        faint: "rgb(var(--faint) / <alpha-value>)",
        code: "rgb(var(--code) / <alpha-value>)",
        emerald: "rgb(var(--emerald) / <alpha-value>)",
        amber: "rgb(var(--amber) / <alpha-value>)",
        cyan: "rgb(var(--cyan) / <alpha-value>)",
        violet: "rgb(var(--violet) / <alpha-value>)",
        rose: "rgb(var(--rose) / <alpha-value>)",
      },
      fontFamily: {
        sans: [
          "Inter",
          "Geist",
          "SF Pro Display",
          "SF Pro Text",
          "system-ui",
          "-apple-system",
          "BlinkMacSystemFont",
          "Segoe UI",
          "sans-serif",
        ],
        mono: [
          "JetBrains Mono",
          "Geist Mono",
          "SFMono-Regular",
          "ui-monospace",
          "Menlo",
          "Consolas",
          "monospace",
        ],
      },
      letterSpacing: {
        tightest: "-0.03em",
        ultra: "-0.03em",
      },
      boxShadow: {
        hairline: "0 1px 0 0 rgb(var(--ink) / 0.04) inset",
        lift: "0 18px 50px -24px rgb(0 0 0 / 0.55), 0 1px 0 0 rgb(var(--ink) / 0.04) inset",
        popover: "0 20px 50px -18px rgb(0 0 0 / 0.65)",
      },
      keyframes: {
        "fade-up": {
          "0%": { opacity: "0", transform: "translateY(10px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        "fade-in": {
          "0%": { opacity: "0" },
          "100%": { opacity: "1" },
        },
        "scan-line": {
          "0%": { transform: "translateX(-110%)" },
          "100%": { transform: "translateX(320%)" },
        },
        "pulse-dot": {
          "0%, 100%": { opacity: "1", transform: "scale(1)" },
          "50%": { opacity: "0.45", transform: "scale(0.82)" },
        },
        "boot-sweep": {
          "0%": { strokeDashoffset: "240", opacity: "0.2" },
          "45%": { opacity: "1" },
          "100%": { strokeDashoffset: "0", opacity: "1" },
        },
        "route-progress": {
          "0%": { transform: "scaleX(0)", opacity: "0.6" },
          "70%": { transform: "scaleX(0.82)", opacity: "1" },
          "100%": { transform: "scaleX(1)", opacity: "0" },
        },
        "bar-shimmer": {
          "0%": { transform: "translateX(-100%)" },
          "100%": { transform: "translateX(200%)" },
        },
      },
      animation: {
        "fade-up": "fade-up 0.55s cubic-bezier(0.22, 1, 0.36, 1) both",
        "fade-in": "fade-in 0.35s ease-out both",
        "scan-line": "scan-line 2.4s linear infinite",
        "pulse-dot": "pulse-dot 1.8s ease-in-out infinite",
        "boot-sweep": "boot-sweep 1.3s cubic-bezier(0.22, 1, 0.36, 1) both",
        "route-progress": "route-progress 0.6s ease-out both",
        "bar-shimmer": "bar-shimmer 1.8s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};
