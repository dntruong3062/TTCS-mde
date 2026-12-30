// Đóng gói extension VS Code và language server thành CommonJS, để VSIX không cần node_modules.
import * as esbuild from 'esbuild';

await esbuild.build({
    entryPoints: ['src/extension/main.ts', 'src/language/main.ts'],
    outdir: 'out',
    outExtension: { '.js': '.cjs' },
    bundle: true,
    platform: 'node',
    format: 'cjs',
    target: 'node18',
    external: ['vscode'],
    sourcemap: true,
    logLevel: 'warning'
});
