import colors from 'tailwindcss/colors';

export default {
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
          ...colors.purple,
        },
        accent: '#FF0055',
        dark: {
          900: '#05050A',
          800: '#0A0F1C',
          700: '#141926',
          600: '#1E2433',
        },
        // Keep existing semantic colors but update values if needed
        success: colors.emerald,
        warning: colors.amber,
        danger: colors.red,
        info: colors.blue,
      },
      fontFamily: {
        sans: [
          'Inter',
          'ui-sans-serif',
          'system-ui',
          '-apple-system',
          'BlinkMacSystemFont',
          '"Segoe UI"',
          'sans-serif',
        ],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
      animation: {
        'pulse-slow': 'pulse 4s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        glow: 'glow 2s ease-in-out infinite alternate',
      },
      keyframes: {
        glow: {
          '0%': { boxShadow: '0 0 5px rgba(0, 240, 255, 0.2)' },
          '100%': { boxShadow: '0 0 20px rgba(0, 240, 255, 0.4)' },
        },
      },
      borderRadius: {
        xl: '0.75rem',
        '2xl': '1rem',
      },
      boxShadow: {
        card: '0 1px 2px rgba(15, 23, 42, 0.08), 0 1px 1px rgba(15, 23, 42, 0.04)',
        glow: '0 0 20px rgba(0, 240, 255, 0.5)',
      },
    },
  },
  plugins: [],
};
