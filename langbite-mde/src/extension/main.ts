/** Extension VS Code: khởi động language server và cung cấp lệnh xuất JSON cho Testing Engine. */
import { NodeFileSystem } from 'langium/node';
import * as vscode from 'vscode';
import { LanguageClient, TransportKind } from 'vscode-languageclient/node.js';
import { summarize } from '../cli/cli-util.js';
import { generateJsonFromFile } from '../cli/generator.js';
import { createLangBiTeServices } from '../language/langbite-module.js';

let client: LanguageClient | undefined;

export async function activate(context: vscode.ExtensionContext): Promise<void> {
    context.subscriptions.push(vscode.commands.registerCommand('langbite.generateJson', generateJson));
    const module = context.asAbsolutePath('out/language/main.cjs');
    client = new LanguageClient(
        'langbite',
        'LangBiTe',
        { module, transport: TransportKind.ipc },
        { documentSelector: [{ language: 'langbite' }] }
    );
    await client.start();
}

export async function deactivate(): Promise<void> {
    await client?.stop();
}

/** Lưu file .lb đang mở, kiểm chứng rồi ghi `generated/<tên>.json` cạnh nó, giống `langbite generate`. */
async function generateJson(): Promise<void> {
    const document = vscode.window.activeTextEditor?.document;
    if (document?.languageId !== 'langbite' || document.uri.scheme !== 'file') {
        void vscode.window.showErrorMessage('LangBiTe: hãy mở một file .lb trên đĩa trước.');
        return;
    }
    if (document.isDirty && !await document.save()) {
        void vscode.window.showErrorMessage('LangBiTe: chưa lưu được file, không xuất JSON.');
        return;
    }
    try {
        const services = createLangBiTeServices(NodeFileSystem).LangBiTe;
        const result = await generateJsonFromFile(document.uri.fsPath, services);
        if (result.status === 'rejected') {
            const counts = summarize(result.errors.length, result.warnings.length);
            void vscode.window.showErrorMessage(`LangBiTe: không xuất JSON vì mô hình còn lỗi: ${counts}. Xem bảng Problems.`);
            return;
        }
        void vscode.window.showInformationMessage(`LangBiTe: đã xuất ${result.outputPath}`);
    } catch (error) {
        void vscode.window.showErrorMessage(`LangBiTe: ${error instanceof Error ? error.message : String(error)}`);
    }
}
