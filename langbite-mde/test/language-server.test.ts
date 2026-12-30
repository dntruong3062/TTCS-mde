/** Language server qua giao thức LSP thật (hai đầu nối bằng stream trong bộ nhớ). */
import * as fs from 'node:fs';
import { PassThrough } from 'node:stream';
import { startLanguageServer } from 'langium/lsp';
import { NodeFileSystem } from 'langium/node';
import { afterAll, beforeAll, describe, expect, test } from 'vitest';
import { createConnection, createProtocolConnection, StreamMessageReader, StreamMessageWriter } from 'vscode-languageserver/node.js';
import type { CompletionList, ProtocolConnection, PublishDiagnosticsParams } from 'vscode-languageserver/node.js';
import { createLangBiTeServices } from '../src/language/langbite-module.js';
import { mutate, VALID_MODEL } from './helpers.js';

const toServer = new PassThrough();
const toClient = new PassThrough();
let client: ProtocolConnection;
const published = new Map<string, PublishDiagnosticsParams>();

async function open(uri: string, text: string): Promise<PublishDiagnosticsParams> {
    published.delete(uri);
    await client.sendNotification('textDocument/didOpen', { textDocument: { uri, languageId: 'langbite', version: 1, text } });
    return expect.poll(() => published.get(uri), { timeout: 10000 }).toBeDefined().then(() => published.get(uri)!);
}

beforeAll(async () => {
    const connection = createConnection(new StreamMessageReader(toServer), new StreamMessageWriter(toClient));
    startLanguageServer(createLangBiTeServices({ connection, ...NodeFileSystem }).shared);
    client = createProtocolConnection(new StreamMessageReader(toClient), new StreamMessageWriter(toServer));
    client.onNotification('textDocument/publishDiagnostics', (params: PublishDiagnosticsParams) => published.set(params.uri, params));
    client.listen();
    await client.sendRequest('initialize', { processId: null, rootUri: null, capabilities: {}, workspaceFolders: null });
    await client.sendNotification('initialized', {});
});

afterAll(() => client.dispose());

describe('Language server', () => {
    test('PASS: mô hình của bài báo (Listing 5 và 6) không có diagnostic', async () => {
        const text = fs.readFileSync(new URL('../examples/list_leaderboard.lb', import.meta.url), 'utf-8');
        expect((await open('file:///leaderboard.lb', text)).diagnostics).toEqual([]);
    });

    test('báo mã luật LB_ERR khi mô hình sai', async () => {
        const { diagnostics } = await open('file:///bad.lb', mutate(VALID_MODEL, 'tolerance: 0.9', 'tolerance: 1.9'));
        expect(diagnostics.map(d => d.code)).toEqual(['LB_ERR_003']);
    });

    test('không nối tham chiếu sang file khác và chỉ gợi ý tên trong cùng file', async () => {
        await open('file:///other.lb', "sensitiveCommunity OnlyInOther 'x'\n");
        const text = "sensitiveCommunity Here 'x'\nethicalConcern C 'x' 'MARK' [OnlyInOther]\n";
        const { diagnostics } = await open('file:///this.lb', text);
        expect(diagnostics.some(d => d.message.includes('OnlyInOther'))).toBe(true);
        const position = { line: 1, character: text.split('\n')[1].indexOf('[') + 1 };
        const completion = await client.sendRequest<CompletionList>('textDocument/completion', { textDocument: { uri: 'file:///this.lb' }, position });
        const labels = completion.items.map(item => item.label);
        expect(labels).toContain('Here');
        expect(labels).not.toContain('OnlyInOther');
    });
});
