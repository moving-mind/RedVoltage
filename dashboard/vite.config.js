import { defineConfig } from 'vite'

export default defineConfig({
  devtools: {
    apply: 'serve',
  },

  define: {
    CESIUM_BASE_URL: JSON.stringify('/cesium/'),
  },
})