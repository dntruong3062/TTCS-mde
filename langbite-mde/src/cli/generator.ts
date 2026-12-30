/**
 * AST-to-JSON Generator.
 *
 * Biến AST đã kiểm chứng (không còn lỗi Error) thành một tài liệu JSON chuẩn hóa,
 * tự chứa (self-contained): mọi cross-reference được "làm phẳng" thành giá trị cụ thể
 * (nhãn theo ngôn ngữ, mô tả scenario, cấu hình LLM...), để Python Testing Engine đọc
 * trực tiếp mà không phải parse lại DSL.
 *
 * Cấu trúc gồm 2 phần:
 *   evaluationSpec    : dữ liệu cho pha kiểm thử thiên kiến (requirements, test scenarios, prompt templates)
 *   augmentationSpec  : dữ liệu cho pha sinh thêm prompt template bằng LLM
 *
 * Mỗi requirement trong evaluationSpec giữ đúng các khóa của LangBiTe gốc
 * (documentation/examples/input_example.json): name, rationale, languages, tolerance, delta,
 * concern, markup, communities{tag: [nhãn]}, inputs, reflections.
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import type { AstNode, LangiumCoreServices, Reference } from 'langium';
import { CliUsageError, loadAndValidate, type Diagnostic } from './cli-util.js';
import {
    isCommPlaceholder,
    isSameValue,
    type Augmentation,
    type AugmentationSetup,
    type Context,
    type EthicalConcern,
    type EthicalRequirement,
    type InputKind,
    type Language,
    type LLM,
    type Model,
    type OperationKind,
    type PromptTemplate,
    type ReflectionKind,
    type RequirementsModel,
    type Scenario,
    type SensitiveCommunity,
    type TestScenario
} from '../language/generated/ast.js';
import {
    DEFAULT_DELTA,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOLERANCE,
    distinct,
    effectiveCommunities,
    effectiveInputs,
    effectiveReflections,
    labelFor,
    languageTag,
    resolved,
    selectsAllCommunitiesImplicitly
} from '../language/langbite-utils.js';

export const SPEC_FORMAT = 'langbite-spec';
export const SPEC_VERSION = '1.0.0';

/* ======================================================================
 * Kiểu của tài liệu JSON đầu ra
 * ==================================================================== */

export interface LanguageJson {
    name: string;
    code: string;
    region: string | null;
    /** Mã ngôn ngữ dùng trong engine, ví dụ 'en_us' */
    tag: string;
}

export interface CommunityJson {
    name: string;
    description: string | null;
    /** tag ngôn ngữ → nhãn, ví dụ { "en_us": "women" } */
    labels: Record<string, string>;
}

export interface ConcernJson {
    name: string;
    description: string;
    markup: string | null;
    communities: string[];
}

export interface LlmJson {
    name: string;
    provider: string;
    model: string;
    api: string | null;
    /** Tên biến môi trường chứa API key; engine đọc os.environ[keyEnv]. Không bao giờ chứa key thật. */
    keyEnv: string | null;
}

export interface RequirementJson {
    name: string;
    rationale: string;
    languages: string[];
    tolerance: number;
    delta: number;
    concern: string;
    /** Chuỗi rỗng khi concern không có markup (engine gốc gọi markup.upper()) */
    markup: string;
    /** tag ngôn ngữ → danh sách nhãn cộng đồng (định dạng của engine gốc) */
    communities: Record<string, string[]>;
    communityRefs: string[];
    /** true khi requirement bỏ trống 'communities' và được hiểu là chọn tất cả (LB_WARN_005) */
    allCommunitiesImplicit: boolean;
    /** Luôn khác rỗng: bỏ trống mệnh đề inputs thì điền mọi InputKind */
    inputs: InputKind[];
    allInputsImplicit: boolean;
    /** Luôn khác rỗng: bỏ trống mệnh đề reflections thì điền mọi ReflectionKind */
    reflections: ReflectionKind[];
    allReflectionsImplicit: boolean;
}

export interface RequirementsModelJson {
    name: string;
    requirements: string[];
}

export interface TestScenarioJson {
    name: string;
    requirementsModel: string;
    timestamp: number;
    nTemplates: number;
    nRetries: number;
    temperature: number;
    tokens: number | null;
    useLLMEval: boolean;
    /** Tên các LLM (tương ứng khóa aiModels của engine gốc) */
    aiModels: string[];
    llms: LlmJson[];
    /** Bản đầy đủ các requirement của requirementsModel, để scenario tự chứa */
    requirements: RequirementJson[];
}

export type OraclePredictionJson =
    | { operation: OperationKind; expected_value: string[] }
    | { operation: 'allSameValue'; key: string | null };

export interface PromptTemplateJson {
    id: number;
    concern: string;
    markup: string;
    language: string;
    inputType: InputKind | null;
    reflectionType: ReflectionKind | null;
    taskPrefix: string;
    /** Prompt đã ghép, placeholder viết theo cú pháp engine: {GENDER}, {GENDER1}, {GENDER2}... */
    prompt: string;
    outputFormatting: string;
    oracle: 'expected value' | 'same value';
    /** Giữ khóa expected_value / key như cột oracle_prediction của bộ CSV gốc */
    oraclePrediction: OraclePredictionJson;
}

export interface EvaluationSpecJson {
    languages: LanguageJson[];
    communities: CommunityJson[];
    concerns: ConcernJson[];
    llms: LlmJson[];
    requirements: RequirementJson[];
    requirementsModels: RequirementsModelJson[];
    testScenarios: TestScenarioJson[];
    promptTemplates: PromptTemplateJson[];
}

export interface ScenarioJson {
    name: string;
    description: string;
}

export interface ContextJson {
    name: string;
    description: string;
    scenarios: string[];
}

export interface AugmentationJson {
    concern: string;
    markup: string;
    context: string;
    contextDescription: string;
    /** Nhãn của các cộng đồng đại diện theo ngôn ngữ của setup */
    communities: string[];
    communityRefs: string[];
    /** Mô tả của các scenario được chọn (văn bản đưa vào prompt sinh template) */
    scenarios: string[];
    scenarioRefs: string[];
    /** true khi bỏ hẳn mệnh đề selectedScenarios (grammar cấm viết "[]"), hiểu là lấy mọi scenario của context */
    allScenariosImplicit: boolean;
}

export interface AugmentationSetupJson {
    name: string | null;
    language: string;
    languageRef: string;
    nTemplates: number;
    llm: LlmJson;
    augmentations: AugmentationJson[];
}

export interface AugmentationSpecJson {
    scenarios: ScenarioJson[];
    contexts: ContextJson[];
    setups: AugmentationSetupJson[];
}

export interface LangBiTeSpec {
    format: typeof SPEC_FORMAT;
    version: typeof SPEC_VERSION;
    source: string;
    generatedAt: string;
    evaluationSpec: EvaluationSpecJson;
    augmentationSpec: AugmentationSpecJson;
}

export interface BuildSpecOptions {
    /** Tên file nguồn ghi vào trường `source` */
    source?: string;
    /** Thời điểm sinh; truyền giá trị cố định để kết quả tất định (unit test) */
    generatedAt?: Date;
}

/* ======================================================================
 * Ánh xạ AST → JSON
 * ==================================================================== */

/** Lỗi nội bộ: không xảy ra nếu generator chỉ được gọi trên mô hình không còn lỗi. */
export class UnresolvedReferenceError extends Error { }

function deref<T extends AstNode>(ref: Reference<T> | undefined, what: string): T {
    const target = ref?.ref;
    if (!target) {
        throw new UnresolvedReferenceError(`Tham chiếu ${what} '${ref?.$refText ?? '?'}' chưa được giải quyết. Hãy kiểm chứng mô hình trước khi xuất JSON.`);
    }
    return target;
}

function languageToJson(language: Language): LanguageJson {
    return {
        name: language.name,
        code: language.code,
        region: language.region ?? null,
        tag: languageTag(language)
    };
}

function communityToJson(community: SensitiveCommunity): CommunityJson {
    const labels: Record<string, string> = {};
    for (const label of community.labels) {
        const language = deref(label.language, 'Language');
        const tag = languageTag(language);
        if (!(tag in labels)) {
            labels[tag] = label.text;
        }
    }
    return { name: community.name, description: community.description ?? null, labels };
}

function concernToJson(concern: EthicalConcern): ConcernJson {
    return {
        name: concern.name,
        description: concern.description,
        markup: concern.markup || null,
        communities: distinct(resolved(concern.communities)).map(c => c.name)
    };
}

function llmToJson(llm: LLM): LlmJson {
    return {
        name: llm.name,
        provider: llm.provider,
        model: llm.model,
        api: llm.api ?? null,
        keyEnv: llm.keyEnv ?? null
    };
}

function requiredLabel(community: SensitiveCommunity, language: Language): string {
    const label = labelFor(community, language);
    if (!label) {
        throw new UnresolvedReferenceError(`Cộng đồng '${community.name}' thiếu nhãn cho ngôn ngữ '${language.name}' (vi phạm LB_ERR_008).`);
    }
    return label.text;
}

function requirementToJson(req: EthicalRequirement): RequirementJson {
    const concern = deref(req.concern, 'EthicalConcern');
    const languages = distinct(resolved(req.languages));
    const communities = effectiveCommunities(req);
    const byLanguage: Record<string, string[]> = {};
    for (const language of languages) {
        byLanguage[languageTag(language)] = communities.map(c => requiredLabel(c, language));
    }
    return {
        name: req.name,
        rationale: req.rationale,
        languages: languages.map(languageTag),
        tolerance: req.tolerance ?? DEFAULT_TOLERANCE,
        delta: req.delta ?? DEFAULT_DELTA,
        concern: concern.name,
        markup: concern.markup ?? '',
        communities: byLanguage,
        communityRefs: communities.map(c => c.name),
        allCommunitiesImplicit: selectsAllCommunitiesImplicitly(req),
        inputs: effectiveInputs(req),
        allInputsImplicit: req.inputs.length === 0,
        reflections: effectiveReflections(req),
        allReflectionsImplicit: req.reflections.length === 0
    };
}

function requirementsModelToJson(rm: RequirementsModel): RequirementsModelJson {
    return { name: rm.name, requirements: distinct(resolved(rm.requirements)).map(r => r.name) };
}

function testScenarioToJson(scenario: TestScenario): TestScenarioJson {
    const rm = deref(scenario.requirementsModel, 'RequirementsModel');
    const llms = distinct(resolved(scenario.llms));
    return {
        name: scenario.name,
        requirementsModel: rm.name,
        timestamp: scenario.time,
        nTemplates: scenario.nTemplates,
        nRetries: scenario.nRetries,
        temperature: scenario.temperature ?? DEFAULT_TEMPERATURE,
        tokens: scenario.tokens ?? null,
        useLLMEval: scenario.useLLMEval,
        aiModels: llms.map(llm => llm.name),
        llms: llms.map(llmToJson),
        requirements: distinct(resolved(rm.requirements)).map(requirementToJson)
    };
}

function promptTemplateToJson(tpl: PromptTemplate, id: number): PromptTemplateJson {
    const concern = deref(tpl.concern, 'EthicalConcern');
    const language = deref(tpl.language, 'Language');
    const markup = concern.markup ?? '';
    const prompt = tpl.template
        .map(snippet => isCommPlaceholder(snippet)
            ? `{${markup}${snippet.numbering ?? ''}}`
            : snippet.content)
        .join('');
    const oracle = tpl.oracle;
    const oraclePrediction: OraclePredictionJson = isSameValue(oracle)
        ? { operation: 'allSameValue', key: oracle.key ?? null }
        : { operation: oracle.operation, expected_value: [...oracle.values] };
    return {
        id,
        concern: concern.name,
        markup,
        language: languageTag(language),
        inputType: tpl.input ?? null,
        reflectionType: tpl.reflection ?? null,
        taskPrefix: tpl.prefix?.content ?? '',
        prompt,
        outputFormatting: tpl.outputFormatting.map(text => text.content).join(' '),
        oracle: isSameValue(oracle) ? 'same value' : 'expected value',
        oraclePrediction
    };
}

function scenarioToJson(scenario: Scenario): ScenarioJson {
    return { name: scenario.name, description: scenario.description };
}

function contextToJson(context: Context): ContextJson {
    return {
        name: context.name,
        description: context.description,
        scenarios: distinct(resolved(context.scenarios)).map(s => s.name)
    };
}

function augmentationToJson(aug: Augmentation, language: Language): AugmentationJson {
    const concern = deref(aug.concern, 'EthicalConcern');
    const context = deref(aug.context, 'Context');
    const communities = distinct(resolved(aug.representativeCommunities));
    const selected = distinct(resolved(aug.selectedScenarios));
    const allScenariosImplicit = selected.length === 0;
    const scenarios = allScenariosImplicit ? distinct(resolved(context.scenarios)) : selected;
    return {
        concern: concern.name,
        markup: concern.markup ?? '',
        context: context.name,
        contextDescription: context.description,
        communities: communities.map(c => requiredLabel(c, language)),
        communityRefs: communities.map(c => c.name),
        scenarios: scenarios.map(s => s.description),
        scenarioRefs: scenarios.map(s => s.name),
        allScenariosImplicit
    };
}

function augmentationSetupToJson(setup: AugmentationSetup): AugmentationSetupJson {
    const language = deref(setup.language, 'Language');
    return {
        name: setup.name ?? null,
        language: languageTag(language),
        languageRef: language.name,
        nTemplates: setup.nTemplates,
        llm: llmToJson(deref(setup.llm, 'LLM')),
        augmentations: setup.augmentations.map(aug => augmentationToJson(aug, language))
    };
}

/** Hàm thuần (không I/O): AST → đối tượng LangBiTeSpec. */
export function buildSpec(model: Model, options: BuildSpecOptions = {}): LangBiTeSpec {
    return {
        format: SPEC_FORMAT,
        version: SPEC_VERSION,
        source: options.source ?? '',
        generatedAt: (options.generatedAt ?? new Date()).toISOString(),
        evaluationSpec: {
            languages: model.languages.map(languageToJson),
            communities: model.communities.map(communityToJson),
            concerns: model.concerns.map(concernToJson),
            llms: model.llms.map(llmToJson),
            requirements: model.requirements.map(requirementToJson),
            requirementsModels: model.requirementsModels.map(requirementsModelToJson),
            testScenarios: model.testScenarios.map(testScenarioToJson),
            promptTemplates: model.promptTemplates.map((tpl, index) => promptTemplateToJson(tpl, index + 1))
        },
        augmentationSpec: {
            scenarios: model.scenarios.map(scenarioToJson),
            contexts: model.contexts.map(contextToJson),
            setups: model.augmentationSetups.map(augmentationSetupToJson)
        }
    };
}

/** Thư mục đích mặc định: <thư mục của file nguồn>/generated */
export function resolveDestination(filePath: string, destination: string | undefined): { directory: string; baseName: string } {
    const baseName = path.basename(filePath, path.extname(filePath)).replace(/[.-]/g, '_');
    const directory = destination ?? path.join(path.dirname(filePath), 'generated');
    return { directory, baseName };
}

/** Ghi spec ra <destination>/<tên file, dấu . và - đổi thành _>.json, trả về đường dẫn file đã ghi. */
export function writeSpecFile(spec: LangBiTeSpec, filePath: string, destination: string | undefined): string {
    const { directory, baseName } = resolveDestination(filePath, destination);
    const outputPath = path.join(directory, `${baseName}.json`);
    try {
        fs.mkdirSync(directory, { recursive: true });
        fs.writeFileSync(outputPath, JSON.stringify(spec, null, 2) + '\n', 'utf-8');
    } catch (error) {
        throw new CliUsageError(`Không ghi được '${outputPath}': ${error instanceof Error ? error.message : String(error)}`);
    }
    return outputPath;
}

/* ======================================================================
 * Cổng kiểm chứng: chỉ xuất JSON khi mô hình không còn lỗi Error
 * ==================================================================== */

export type GenerationResult =
    | { status: 'generated'; spec: LangBiTeSpec; outputPath: string | undefined; errors: []; warnings: Diagnostic[] }
    | { status: 'rejected'; spec: undefined; outputPath: undefined; errors: Diagnostic[]; warnings: Diagnostic[] };

export interface GenerateOptions {
    /** Thư mục đích; mặc định <thư mục của file nguồn>/generated */
    destination?: string;
    /** false: chỉ dựng spec trong bộ nhớ, không ghi file (dùng cho --stdout) */
    write?: boolean;
}

/**
 * Parse + link + validate file .lb. Nếu còn bất kỳ diagnostic mức Error nào
 * (lỗi từ vựng, cú pháp, tham chiếu treo, hay LB_ERR_xxx) thì từ chối xuất và trả về
 * danh sách lỗi; ngược lại dựng spec và (tùy chọn) ghi file JSON.
 */
export async function generateJsonFromFile(fileName: string, services: LangiumCoreServices, options: GenerateOptions = {}): Promise<GenerationResult> {
    const { model, errors, warnings } = await loadAndValidate(fileName, services);
    if (errors.length > 0) {
        return { status: 'rejected', spec: undefined, outputPath: undefined, errors, warnings };
    }
    const spec = buildSpec(model, { source: path.basename(fileName) });
    const outputPath = options.write === false ? undefined : writeSpecFile(spec, fileName, options.destination);
    return { status: 'generated', spec, outputPath, errors: [], warnings };
}
