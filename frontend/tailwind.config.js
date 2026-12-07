/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        navy: {
          50: '#f2f6fc',
          100: '#e3ebf7',
          200: '#c2d3ec',
          300: '#92b1dc',
          400: '#5c89c9',
          500: '#3969b2',
          600: '#2b5196',
          700: '#26417a',
          800: '#243764',
          900: '#0b1f3a',
          950: '#071426',
        },
        severity: {
          low: '#16a34a',
          moderate: '#f59e0b',
          high: '#ea580c',
          severe: '#dc2626',
        },
      },
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
        mono: ['ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
      boxShadow: {
        card: '0 1px 2px 0 rgb(15 23 42 / 0.04), 0 1px 3px 0 rgb(15 23 42 / 0.06)',
        lift: '0 10px 30px -12px rgb(11 31 58 / 0.25)',
      },
      keyframes: {
        'fade-in': { '0%': { opacity: 0, transform: 'translateY(6px)' }, '100%': { opacity: 1, transform: 'none' } },
        shimmer: { '100%': { transform: 'translateX(100%)' } },
      },
      animation: {
        'fade-in': 'fade-in .35s ease-out both',
      },
    },
  },
  plugins: [],
}
