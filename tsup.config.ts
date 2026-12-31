import { defineConfig } from 'tsup';

export default defineConfig({
  entry: {
    index: 'src/index.ts',
    subgroupMatrix: 'src/subgroupMatrix.ts',
    computeSupport: 'src/computeSupport.ts',
    weightSupport: 'src/weightSupport.ts',
    matrixKernels: 'src/matrixKernels.ts',
    'model-flux2': 'src/models/flux2.ts',
    'model-z-image': 'src/models/z-image.ts',
    'model-diffusion': 'src/models/diffusion.ts',
    'model-language': 'src/models/language.ts',
    'model-vision': 'src/models/vision.ts',
    'model-alpha': 'src/models/alpha.ts',
  },
  format: ['esm'],
  dts: true,
  clean: true,
});
