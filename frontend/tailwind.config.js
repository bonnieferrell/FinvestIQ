/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: { 50: "#f5f7fa", 100: "#e4e8ef", 400: "#8792a2", 600: "#4b5563", 800: "#1f2937", 900: "#111827" },
        brand: { 500: "#2563eb", 600: "#1d4ed8", 700: "#1e40af" },
        gain: "#15803d",
        loss: "#b91c1c",
      },
      fontFamily: { sans: ["Inter", "system-ui", "sans-serif"], mono: ["JetBrains Mono", "monospace"] },
    },
  },
  plugins: [],
};
