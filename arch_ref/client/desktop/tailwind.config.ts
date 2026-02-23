import type { Config } from 'tailwindcss';

export default {
  content: [
    './index.html',
    './src/**/*.{js,ts,jsx,tsx}',
    '../packages/ui/src/**/*.{js,ts,jsx,tsx}',
  ],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        background: '#05050A',
        surface: '#0A0F1C',
        primary: {
          DEFAULT: '#00F0FF',
          50: '#f0fdff',
          100: '#ccfbfd',
          200: '#99f6fa',
          300: '#5ceef6',
          400: '#22dff0',
          500: '#00F0FF',
          600: '#00a8cc',
          700: '#0685a3',
          800: '#0c6b83',
          900: '#0f586d',
        },
        secondary: {
          DEFAULT: '#BD00FF',
          500: '#BD00FF',
          600: '#9D00D6',
        },
        accent: {
          DEFAULT: '#FF0055',
          500: '#FF0055',
        },
        dark: {
          900: '#05050A',
          800: '#0A0F1C',
          700: '#141926',
          600: '#1E2433',
        }
      },
      fontFamily: {
        sans: ['"Inter"', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['"JetBrains Mono"', '"Fira Code"', 'monospace'],
      },
      animation: {
        'pulse-slow': 'pulse 4s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'glow': 'glow 2s ease-in-out infinite alternate',
        'grid-flow': 'gridFlow 20s linear infinite',
      },
      keyframes: {
        glow: {
          '0%': { boxShadow: '0 0 5px theme("colors.primary.500/20"), 0 0 10px theme("colors.primary.500/10")' },
          '100%': { boxShadow: '0 0 20px theme("colors.primary.500/40"), 0 0 40px theme("colors.primary.500/20")' },
        },
        gridFlow: {
          '0%': { backgroundPosition: '0 0' },
          '100%': { backgroundPosition: '40px 40px' },
        }
      },
      backgroundImage: {
        'gradient-radial': 'radial-gradient(var(--tw-gradient-stops))',
        'hero-glow': 'conic-gradient(from 180deg at 50% 50%, #00F0FF33 0deg, #BD00FF33 180deg, #00F0FF33 360deg)',
      }
    },
  },
  plugins: [],
} satisfies Config;
