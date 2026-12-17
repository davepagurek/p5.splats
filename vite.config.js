import { defineConfig } from 'vite'

export default defineConfig({
  build: {
    outDir: '.',
    emptyOutDir: false,
    minify: 'oxc',
    lib: {
      entry: 'src/index.js',
      name: 'p5splat',
      formats: ['iife'],
      fileName: () => 'p5.splat.js',
    },
    rollupOptions: {
      output: { inlineDynamicImports: true },
    },
  },
})
