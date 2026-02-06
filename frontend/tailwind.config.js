module.exports = {
  darkMode: ["class"],
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        border: "hsl(var(--border))",
        input: "hsl(var(--input))",
        ring: "hsl(var(--ring))",
        background: "hsl(var(--background))",
        foreground: "hsl(var(--foreground))",
        primary: {
          DEFAULT: "hsl(var(--primary))",
          foreground: "hsl(var(--primary-foreground))",
        },
        secondary: {
          DEFAULT: "hsl(var(--secondary))",
          foreground: "hsl(var(--secondary-foreground))",
        },
        tertiary: {
          DEFAULT: "hsl(var(--tertiary))",
          foreground: "hsl(var(--tertiary-foreground))",
        },
        neutral: {
          DEFAULT: "hsl(var(--neutral))",
          foreground: "hsl(var(--neutral-foreground))",
        },
        destructive: {
          DEFAULT: "hsl(var(--destructive))",
          foreground: "hsl(var(--destructive-foreground))",
        },
        muted: {
          DEFAULT: "hsl(var(--muted))",
          foreground: "hsl(var(--muted-foreground))",
        },
        accent: {
          DEFAULT: "hsl(var(--accent))",
          foreground: "hsl(var(--accent-foreground))",
        },
        popover: {
          DEFAULT: "hsl(var(--popover))",
          foreground: "hsl(var(--popover-foreground))",
        },
        card: {
          DEFAULT: "hsl(var(--card))",
          foreground: "hsl(var(--card-foreground))",
        },
        success: "hsl(var(--success))",
        warning: "hsl(var(--warning))",
        gray: {
          50: "hsl(210, 20%, 98%)",
          100: "hsl(220, 16%, 94%)",
          200: "hsl(220, 14%, 88%)",
          300: "hsl(220, 10%, 78%)",
          400: "hsl(220, 8%, 68%)",
          500: "hsl(222, 8%, 52%)",
          600: "hsl(225, 8%, 42%)",
          700: "hsl(228, 8%, 32%)",
          800: "hsl(230, 8%, 22%)",
          900: "hsl(233, 8%, 12%)",
        },
      },
      fontFamily: {
        sans: ["Inter", "sans-serif"],
        headline: ["Poppins", "sans-serif"],
        mono: ['"Roboto Mono"', "monospace"],
      },
      borderRadius: {
        lg: "1rem",
        md: "calc(1rem - 2px)",
        sm: "calc(1rem - 4px)",
      },
      spacing: {
        '4': '1rem',
        '8': '2rem',
        '12': '3rem',
        '16': '4rem',
        '24': '6rem',
        '32': '8rem',
        '48': '12rem',
        '64': '16rem',
      },
      backgroundImage: {
        'gradient-1': 'linear-gradient(135deg, hsl(210, 78%, 45%), hsl(165, 58%, 52%))',
        'gradient-2': 'linear-gradient(145deg, hsl(210, 68%, 58%), hsl(220, 45%, 40%))',
      },
    },
  },
  plugins: [require("tailwindcss-animate")],
}
