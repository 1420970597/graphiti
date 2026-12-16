import { defineConfig } from 'vite'

export default defineConfig({
  server: {
    host: '0.0.0.0',
    proxy: {
      '/api': {
        target: process.env.API_PROXY_TARGET || 'http://business-api:8000',
        changeOrigin: true,
        configure: (proxy) => {
          proxy.on('proxyReq', (proxyRequest, request) => {
            if (request.socket.remoteAddress) {
              proxyRequest.setHeader(
                'X-Real-IP',
                request.socket.remoteAddress.replace(/^::ffff:/, ''),
              )
            }
          })
        },
      },
    },
  },
})
