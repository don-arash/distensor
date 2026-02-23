import uiKitPreset from '../../packages/ui-kit/tailwind.preset.js';

/** @type {import('tailwindcss').Config} */
export default {
  presets: [uiKitPreset],
  content: [
    './index.html',
    './src/**/*.{js,ts,jsx,tsx}',
    '../../packages/ui-kit/src/**/*.{js,ts,jsx,tsx}',
  ],
  theme: {
    extend: {},
  },
  plugins: [],
};
