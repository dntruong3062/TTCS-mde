/**
 * CLI của LangBiTe.
 *
 *   langbite validate <file.lb> [--strict]        kiểm chứng tĩnh, in diagnostic
 *   langbite generate <file.lb> [-d <dir>] [--stdout]   kiểm chứng rồi xuất JSON
 *   langbite rules                                 in danh mục luật LB_ERR / LB_WARN
 *
 * Exit code: 0 = thành công, 1 = mô hình có lỗi (hoặc có cảnh báo khi --strict),
 *            2 = lỗi sử dụng (sai lệnh hoặc tùy chọn, sai đuôi file, không tìm thấy file, lỗi nội bộ).
 */
import * as fs from 'node:fs';
import chalk from 'chalk';
import { Command, CommanderError } from 'commander';
import { NodeFileSystem } from 'langium/node';
import { LangBiTeLanguageMetaData } from '../language/generated/module.js';
import { createLangBiTeServices } from '../language/langbite-module.js';
import { LB_RULES } from '../language/langbite-rules.js';
import { CliUsageError, formatDiagnostic, loadAndValidate, summarize, type Diagnostic } from './cli-util.js';
import { generateJsonFromFile } from './generator.js';

export const EXIT_OK = 0;
export const EXIT_MODEL_ERRORS = 1;
export const EXIT_USAGE = 2;

function readVersion(): string {
    try {
        const pkg = JSON.parse(fs.readFileSync(new URL('../../package.json', import.meta.url), 'utf-8')) as { version?: string };
        return pkg.version ?? '0.0.0';
    } catch {
        return '0.0.0';
    }
}

function printDiagnostics(fileName: string, diagnostics: readonly Diagnostic[]): void {
    for (const diagnostic of diagnostics) {
        console.error(formatDiagnostic(fileName, diagnostic));
    }
}

async function runGuarded(action: () => Promise<number>): Promise<void> {
    try {
        process.exitCode = await action();
    } catch (error) {
        if (error instanceof CliUsageError) {
            console.error(chalk.red(error.message));
        } else {
            console.error(chalk.red(`Lỗi nội bộ: ${error instanceof Error ? error.stack ?? error.message : String(error)}`));
        }
        process.exitCode = EXIT_USAGE;
    }
}

export async function validateAction(fileName: string, opts: { strict?: boolean }): Promise<number> {
    const services = createLangBiTeServices(NodeFileSystem).LangBiTe;
    const { diagnostics, errors, warnings } = await loadAndValidate(fileName, services);
    printDiagnostics(fileName, diagnostics);
    const failed = errors.length > 0 || (opts.strict === true && warnings.length > 0);
    const summary = `${fileName}: ${summarize(errors.length, warnings.length)}.`;
    if (failed) {
        console.error(chalk.red(`✗ Mô hình KHÔNG hợp lệ. ${summary}`));
        return EXIT_MODEL_ERRORS;
    }
    console.log(chalk.green(`✓ Mô hình hợp lệ. ${summary}`));
    return EXIT_OK;
}

export async function generateAction(fileName: string, opts: { destination?: string; stdout?: boolean }): Promise<number> {
    const services = createLangBiTeServices(NodeFileSystem).LangBiTe;
    const result = await generateJsonFromFile(fileName, services, {
        destination: opts.destination,
        write: opts.stdout !== true
    });
    printDiagnostics(fileName, [...result.errors, ...result.warnings].sort((a, b) => a.range.start.line - b.range.start.line));
    if (result.status === 'rejected') {
        console.error(chalk.red(`✗ Không xuất JSON vì mô hình còn lỗi. ${fileName}: ${summarize(result.errors.length, result.warnings.length)}.`));
        return EXIT_MODEL_ERRORS;
    }
    if (opts.stdout === true) {
        process.stdout.write(JSON.stringify(result.spec, null, 2) + '\n');
    } else {
        console.log(chalk.green(`✓ Đã xuất JSON: ${result.outputPath} (${summarize(0, result.warnings.length)}).`));
    }
    return EXIT_OK;
}

export function rulesAction(): number {
    for (const rule of LB_RULES) {
        const paint = rule.severity === 'warning' ? chalk.yellow : chalk.red;
        console.log(`${paint.bold(rule.code.padEnd(12))} ${chalk.gray(`[${rule.severity}]`.padEnd(16))} ${chalk.cyan(rule.category)}`);
        console.log(`  ${rule.description}`);
        console.log(chalk.gray(`  OCL: ${rule.ocl.join(', ')}`));
    }
    return EXIT_OK;
}

export default async function main(argv: string[] = process.argv): Promise<void> {
    const program = new Command();
    const extensions = LangBiTeLanguageMetaData.fileExtensions.join(', ');

    program
        .name('langbite')
        .description('LangBiTe MDE: kiểm chứng tĩnh mô hình .lb và xuất đặc tả JSON cho Python Testing Engine')
        .version(readVersion())
        // Đặt trước khi tạo lệnh con để chúng kế thừa: Commander mặc định thoát với mã 1, trùng mã "mô hình có lỗi".
        .exitOverride()
        .allowExcessArguments(false);

    program
        .command('validate')
        .argument('<file>', `file nguồn (${extensions})`)
        .option('--strict', 'coi cảnh báo (warning) là lỗi')
        .description('kiểm chứng tĩnh mô hình, in toàn bộ lỗi/cảnh báo kèm dòng:cột và mã LB_ERR/LB_WARN')
        .action((file: string, opts: { strict?: boolean }) => runGuarded(() => validateAction(file, opts)));

    program
        .command('generate')
        .argument('<file>', `file nguồn (${extensions})`)
        .option('-d, --destination <dir>', 'thư mục đích (mặc định: <thư mục file nguồn>/generated)')
        .option('--stdout', 'in JSON ra stdout thay vì ghi file')
        .description('kiểm chứng mô hình; chỉ xuất JSON (evaluationSpec + augmentationSpec) khi không còn lỗi')
        .action((file: string, opts: { destination?: string; stdout?: boolean }) => runGuarded(() => generateAction(file, opts)));

    program
        .command('rules')
        .description('in danh mục luật well-formedness và invariant OCL tương ứng')
        .action(() => { process.exitCode = rulesAction(); });

    try {
        await program.parseAsync(argv);
    } catch (error) {
        if (!(error instanceof CommanderError)) {
            throw error;
        }
        process.exitCode = error.exitCode === 0 ? EXIT_OK : EXIT_USAGE; // Commander đã in thông báo
    }
}
