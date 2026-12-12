import { defineConfig } from 'vite'

export default defineConfig({
  devtools: { apply: 'serve' },

  define: {
    CESIUM_BASE_URL: JSON.stringify('/cesium/'),
  },

  server: {
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
})