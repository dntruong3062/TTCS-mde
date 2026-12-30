/** Language server của LangBiTe: chạy trong tiến trình riêng, do extension VS Code khởi động. */
import { startLanguageServer } from 'langium/lsp';
import { NodeFileSystem } from 'langium/node';
import { createConnection, ProposedFeatures } from 'vscode-languageserver/node.js';
import { createLangBiTeServices } from './langbite-module.js';

const connection = createConnection(ProposedFeatures.all);
const { shared } = createLangBiTeServices({ connection, ...NodeFileSystem });
startLanguageServer(shared);
