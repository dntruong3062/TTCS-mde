import * as fs from 'node:fs';
import * as path from 'node:path';
import chalk from 'chalk';
import { URI, type LangiumCoreServices, type LangiumDocument } from 'langium';
import type { Model } from '../language/generated/ast.js';

/** Kiểu Diagnostic của LSP, lấy qua LangiumDocument để không phụ thuộc trực tiếp gói vscode-languageserver-types. */
export type Diagnostic = NonNullable<LangiumDocument['diagnostics']>[number];

/** Lỗi sử dụng CLI (sai đuôi file, file không tồn tại...) : exit code 2. */
export class CliUsageError extends Error { }

export interface ValidatedModel {
    document: LangiumDocument<Model>;
    model: Model;
    diagnostics: Diagnostic[];
    errors: Diagnostic[];
    warnings: Diagnostic[];
}

/** LSP DiagnosticSeverity: 1 = Error, 2 = Warning, 3 = Information, 4 = Hint */
export const SEVERITY_ERROR = 1;
export const SEVERITY_WARNING = 2;

/**
 * Nạp một file .lb vào workspace của Langium, chạy parse + link + validate,
 * rồi trả về AST cùng toàn bộ diagnostic (đã sắp theo vị trí).
 */
export async function loadAndValidate(fileName: string, services: LangiumCoreServices): Promise<ValidatedModel> {
    const extensions = services.LanguageMetaData.fileExtensions;
    if (!extensions.includes(path.extname(fileName))) {
        throw new CliUsageError(`File '${fileName}' không đúng đuôi. Hãy dùng một trong các đuôi: ${extensions.join(', ')}.`);
    }
    if (!fs.existsSync(fileName)) {
        throw new CliUsageError(`Không tìm thấy file '${fileName}'.`);
    }
    if (!fs.statSync(fileName).isFile()) {
        throw new CliUsageError(`'${fileName}' là thư mục, không phải file.`);
    }
    const uri = URI.file(path.resolve(fileName));
    const document = await services.shared.workspace.LangiumDocuments.getOrCreateDocument(uri) as LangiumDocument<Model>;
    await services.shared.workspace.DocumentBuilder.build([document], { validation: true });
    const diagnostics = [...(document.diagnostics ?? [])].sort(compareDiagnostics);
    return {
        document,
        model: document.parseResult.value,
        diagnostics,
        errors: diagnostics.filter(d => d.severity === SEVERITY_ERROR),
        warnings: diagnostics.filter(d => d.severity === SEVERITY_WARNING)
    };
}

function compareDiagnostics(a: Diagnostic, b: Diagnostic): number {
    return a.range.start.line - b.range.start.line
        || a.range.start.character - b.range.start.character
        || (a.severity ?? 0) - (b.severity ?? 0);
}

/** Mã của diagnostic: LB_ERR_xxx / LB_WARN_xxx, hoặc mã nội bộ của Langium (lexing-error, parsing-error, linking-error). */
export function diagnosticCode(diagnostic: Diagnostic): string {
    if (diagnostic.code !== undefined) {
        return String(diagnostic.code);
    }
    const data = diagnostic.data as { code?: unknown } | undefined;
    return typeof data?.code === 'string' ? data.code : 'unknown';
}

/** examples/x.lb:12:5  error    [LB_ERR_003]  thông báo */
export function formatDiagnostic(fileName: string, diagnostic: Diagnostic, color = true): string {
    const line = diagnostic.range.start.line + 1;
    const column = diagnostic.range.start.character + 1;
    const location = `${fileName}:${line}:${column}`;
    const isError = diagnostic.severity === SEVERITY_ERROR;
    const severity = (isError ? 'error' : diagnostic.severity === SEVERITY_WARNING ? 'warning' : 'info').padEnd(7);
    const code = `[${diagnosticCode(diagnostic)}]`;
    if (!color) {
        return `${location}  ${severity}  ${code}  ${diagnostic.message}`;
    }
    const paint = isError ? chalk.red : chalk.yellow;
    return `${chalk.gray(location)}  ${paint(severity)}  ${paint.bold(code)}  ${diagnostic.message}`;
}

export function summarize(errors: number, warnings: number): string {
    return `${errors} lỗi (error), ${warnings} cảnh báo (warning)`;
}
