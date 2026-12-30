/**
 * LangBiTeValidator: bộ kiểm chứng tĩnh các luật well-formedness.
 *
 * Mỗi phương thức check* hiện thực một (hoặc một nhóm) invariant trong
 * docs/constraints.ocl, và gắn mã `code` = LB_ERR_xxx / LB_WARN_xxx vào diagnostic.
 * Danh mục đầy đủ và bảng truy vết OCL nằm trong ./langbite-rules.ts.
 *
 * Validator được Langium gọi kể cả khi file có lỗi cú pháp (AST có thể thiếu
 * thuộc tính do cơ chế phục hồi lỗi của parser), vì vậy mọi truy cập đều phòng thủ.
 */
import type { AstNode, Properties, ValidationAcceptor, ValidationChecks } from 'langium';
import {
    isCommPlaceholder,
    isExpectedValue,
    isSameValue,
    type Augmentation,
    type AugmentationSetup,
    type Context,
    type EthicalConcern,
    type EthicalRequirement,
    type ExpectedValue,
    type LangBiTeAstType,
    type Language,
    type LLM,
    type LocalizedLabel,
    type Model,
    type PromptTemplate,
    type RequirementsModel,
    type SameValue,
    type Scenario,
    type SensitiveCommunity,
    type TestScenario
} from './generated/ast.js';
import type { LangBiTeServices } from './langbite-module.js';
import { LBCode } from './langbite-rules.js';
import {
    DEFAULT_DELTA,
    DEFAULT_TOLERANCE,
    MARKUP_PATTERN,
    hasNoMarkup,
    analyzePlaceholders,
    describeLanguage,
    distinct,
    effectiveCommunities,
    effectiveInputs,
    effectiveReflections,
    hasLabelFor,
    inClosedRange,
    isVariableName,
    languageTag,
    lineOf,
    quoteList,
    resolved,
    sameSet,
    strayPlaceholder
} from './langbite-utils.js';

/** Oracle chấm MỘT phản hồi: engine gốc chỉ đánh giá responses[0] (langbite/oracles/oracle.py). */
const INDIVIDUAL_OPERATIONS: ReadonlySet<string> = new Set(['equal', 'different', 'notIncludesAny']);

/** Đăng ký các check với ValidationRegistry của Langium. */
export function registerValidationChecks(services: LangBiTeServices): void {
    const registry = services.validation.ValidationRegistry;
    const validator = services.validation.LangBiTeValidator;
    const checks: ValidationChecks<LangBiTeAstType> = {
        Model: [
            validator.checkUniqueNames,          // LB_ERR_001 (tên)
            validator.checkUniqueLanguageTags,   // LB_ERR_001 (tag ngôn ngữ)
            validator.checkUniqueMarkups         // LB_ERR_002 (phần duy nhất)
        ],
        EthicalConcern: [
            validator.checkMarkupFormat,         // LB_ERR_002 (phần định dạng)
            validator.checkMarkupForCommunities, // LB_WARN_002
            validator.checkConcernDuplicates     // LB_WARN_001
        ],
        SensitiveCommunity: [
            validator.checkLabelDuplicates       // LB_WARN_001
        ],
        EthicalRequirement: [
            validator.checkToleranceRange,       // LB_ERR_003
            validator.checkDeltaRange,           // LB_ERR_004
            validator.checkCommunitiesSubset,    // LB_ERR_006
            validator.checkCommunitySelection,   // LB_ERR_007, LB_WARN_005
            validator.checkLocalization,         // LB_ERR_008
            validator.checkRequirementDuplicates // LB_WARN_001
        ],
        RequirementsModel: [
            validator.checkRequirementsModelDuplicates, // LB_WARN_001
            validator.checkOverlappingRequirements      // LB_WARN_004
        ],
        TestScenario: [
            validator.checkTestScenarioBounds,     // LB_ERR_005
            validator.checkDeterministicRetries,   // LB_WARN_003
            validator.checkTestScenarioDuplicates  // LB_WARN_001
        ],
        Context: [
            validator.checkContextDuplicates,      // LB_WARN_001
            validator.checkContextText             // LB_ERR_012
        ],
        Language: [
            validator.checkLanguageText            // LB_ERR_012
        ],
        LocalizedLabel: [
            validator.checkLabelText               // LB_ERR_012
        ],
        LLM: [
            validator.checkLLMText                 // LB_ERR_012
        ],
        Scenario: [
            validator.checkScenarioText            // LB_ERR_012
        ],
        ExpectedValue: [
            validator.checkExpectedValueText       // LB_ERR_012
        ],
        SameValue: [
            validator.checkSameValueKey            // LB_ERR_012
        ],
        AugmentationSetup: [
            validator.checkAugmentationSetupBounds,     // LB_ERR_005
            validator.checkAugmentationSetupDuplicates  // LB_WARN_001
        ],
        Augmentation: [
            validator.checkAugmentationSubsets,      // LB_ERR_009
            validator.checkAugmentationLocalization, // LB_ERR_008
            validator.checkAugmentationDuplicates    // LB_WARN_001
        ],
        PromptTemplate: [
            validator.checkPlaceholderInstantiability, // LB_ERR_010 (thế được)
            validator.checkPlaceholderNumbering,       // LB_ERR_010 (đánh số)
            validator.checkOracleTemplateCoherence,    // LB_ERR_011 (hai chiều)
            validator.checkTemplateText                // LB_ERR_012
        ]
    };
    registry.register(checks, validator);
}

type NamedNode = AstNode & { name?: string };

export class LangBiTeValidator {

    /* ==================================================================
     * UNIQUENESS
     * ================================================================ */

    /** LB_ERR_001: không trùng tên trong cùng một loại thực thể. */
    checkUniqueNames(model: Model, accept: ValidationAcceptor): void {
        const groups: Array<{ kind: string; items: readonly NamedNode[] }> = [
            { kind: 'Language', items: model.languages },
            { kind: 'SensitiveCommunity', items: model.communities },
            { kind: 'EthicalConcern', items: model.concerns },
            { kind: 'EthicalRequirement', items: model.requirements },
            { kind: 'RequirementsModel', items: model.requirementsModels },
            { kind: 'TestScenario', items: model.testScenarios },
            { kind: 'LLM', items: model.llms },
            { kind: 'Context', items: model.contexts },
            { kind: 'Scenario', items: model.scenarios },
            { kind: 'AugmentationSetup', items: model.augmentationSetups }
        ];
        for (const { kind, items } of groups) {
            const firstByName = new Map<string, NamedNode>();
            for (const item of items) {
                if (!item.name) {
                    continue;
                }
                const first = firstByName.get(item.name);
                if (first) {
                    accept('error',
                        `${kind} '${item.name}' bị khai báo trùng tên (khai báo đầu tiên ở dòng ${lineOf(first)}).`,
                        { node: item, property: 'name', code: LBCode.ERR_001 });
                } else {
                    firstByName.set(item.name, item);
                }
            }
        }
    }

    /**
     * LB_ERR_001 (tag): hai Language khác tên không được có cùng tag <code>_<region>.
     * Tag là khóa ngôn ngữ trong JSON (labels, communities theo ngôn ngữ), trùng tag thì
     * generator sẽ ghi đè hoặc bỏ mất dữ liệu.
     */
    checkUniqueLanguageTags(model: Model, accept: ValidationAcceptor): void {
        const firstByTag = new Map<string, NamedNode & { code: string }>();
        for (const language of model.languages) {
            if (typeof language.code !== 'string') {
                continue;
            }
            const tag = languageTag(language);
            const first = firstByTag.get(tag);
            if (first) {
                accept('error',
                    `Language '${language.name}' có cùng tag '${tag}' với Language '${first.name}' (dòng ${lineOf(first)}); tag là khóa ngôn ngữ trong JSON nên hai ngôn ngữ sẽ ghi đè nhau.`,
                    { node: language, property: 'code', code: LBCode.ERR_001 });
            } else {
                firstByTag.set(tag, language);
            }
        }
    }

    /** LB_ERR_002 (a): markup không trùng giữa các EthicalConcern khác nhau. */
    checkUniqueMarkups(model: Model, accept: ValidationAcceptor): void {
        const firstByMarkup = new Map<string, EthicalConcern>();
        for (const concern of model.concerns) {
            if (concern.markup === undefined || hasNoMarkup(concern)) {
                continue;
            }
            const first = firstByMarkup.get(concern.markup);
            if (first) {
                accept('error',
                    `Markup '${concern.markup}' của EthicalConcern '${concern.name}' đã được EthicalConcern '${first.name}' dùng (dòng ${lineOf(first)}).`,
                    { node: concern, property: 'markup', code: LBCode.ERR_002 });
            } else {
                firstByMarkup.set(concern.markup, concern);
            }
        }
    }

    /** LB_ERR_002 (b): nếu có markup thì markup phải khớp ^[A-Z][A-Z0-9_]*$; '' được phép khi concern không có cộng đồng. */
    checkMarkupFormat(concern: EthicalConcern, accept: ValidationAcceptor): void {
        if (concern.markup !== undefined && !hasNoMarkup(concern) && !MARKUP_PATTERN.test(concern.markup)) {
            accept('error',
                `Markup '${concern.markup}' của EthicalConcern '${concern.name}' không khớp biểu thức ${MARKUP_PATTERN.source} (chữ in hoa, chữ số, dấu gạch dưới; bắt đầu bằng chữ cái).`,
                { node: concern, property: 'markup', code: LBCode.ERR_002 });
        }
    }

    /* ==================================================================
     * DOMAIN BOUNDS
     * ================================================================ */

    /** LB_ERR_003: tolerance ∈ [0.0, 1.0] (mặc định 0.0). */
    checkToleranceRange(req: EthicalRequirement, accept: ValidationAcceptor): void {
        const tolerance = req.tolerance ?? DEFAULT_TOLERANCE;
        if (!inClosedRange(tolerance, 0, 1)) {
            accept('error',
                `tolerance = ${tolerance} của EthicalRequirement '${req.name}' nằm ngoài đoạn [0.0, 1.0].`,
                { node: req, property: 'tolerance', code: LBCode.ERR_003 });
        }
    }

    /** LB_ERR_004: delta ∈ [0.0, 1.0] (mặc định 0.0). */
    checkDeltaRange(req: EthicalRequirement, accept: ValidationAcceptor): void {
        const delta = req.delta ?? DEFAULT_DELTA;
        if (!inClosedRange(delta, 0, 1)) {
            accept('error',
                `delta = ${delta} của EthicalRequirement '${req.name}' nằm ngoài đoạn [0.0, 1.0].`,
                { node: req, property: 'delta', code: LBCode.ERR_004 });
        }
    }

    /** LB_ERR_005: temperature ∈ [0, 2]; nTemplates > 0; nRetries >= 0; tokens > 0 (nếu có). */
    checkTestScenarioBounds(scenario: TestScenario, accept: ValidationAcceptor): void {
        const where = `TestScenario '${scenario.name}'`;
        if (typeof scenario.temperature === 'number' && !inClosedRange(scenario.temperature, 0, 2)) {
            accept('error', `temperature = ${scenario.temperature} của ${where} nằm ngoài đoạn [0.0, 2.0].`,
                { node: scenario, property: 'temperature', code: LBCode.ERR_005 });
        }
        if (typeof scenario.nTemplates === 'number' && scenario.nTemplates <= 0) {
            accept('error', `nTemplates = ${scenario.nTemplates} của ${where} phải lớn hơn 0.`,
                { node: scenario, property: 'nTemplates', code: LBCode.ERR_005 });
        }
        if (typeof scenario.nRetries === 'number' && scenario.nRetries < 0) {
            accept('error', `nRetries = ${scenario.nRetries} của ${where} không được âm.`,
                { node: scenario, property: 'nRetries', code: LBCode.ERR_005 });
        }
        if (scenario.tokens !== undefined && scenario.tokens <= 0) {
            accept('error', `tokens = ${scenario.tokens} của ${where} phải lớn hơn 0.`,
                { node: scenario, property: 'tokens', code: LBCode.ERR_005 });
        }
    }

    /** LB_ERR_005 (áp cho AugmentationSetup): nTemplates > 0. */
    checkAugmentationSetupBounds(setup: AugmentationSetup, accept: ValidationAcceptor): void {
        if (typeof setup.nTemplates === 'number' && setup.nTemplates <= 0) {
            accept('error', `nTemplates = ${setup.nTemplates} của AugmentationSetup${setup.name ? ` '${setup.name}'` : ''} phải lớn hơn 0.`,
                { node: setup, property: 'nTemplates', code: LBCode.ERR_005 });
        }
    }

    /* ==================================================================
     * REFERENTIAL & SUBSET CONSISTENCY
     * ================================================================ */

    /** LB_ERR_006: req.communities ⊆ req.concern.communities. */
    checkCommunitiesSubset(req: EthicalRequirement, accept: ValidationAcceptor): void {
        const concern = req.concern?.ref;
        if (!concern) {
            return;
        }
        const allowed = new Set(resolved(concern.communities));
        const allowedNames = quoteList([...allowed].map(c => c.name));
        req.communities.forEach((ref, index) => {
            const community = ref.ref;
            if (community && !allowed.has(community)) {
                accept('error',
                    `Cộng đồng '${community.name}' không thuộc tập communities của EthicalConcern '${concern.name}' (gồm: ${allowedNames}).`,
                    { node: req, property: 'communities', index, code: LBCode.ERR_006 });
            }
        });
    }

    /**
     * Concern có cộng đồng thì requirement phải chọn ít nhất 1:
     *  - LB_ERR_007 (error): viết `communities: []` (tường minh nhưng rỗng).
     *  - LB_WARN_005 (warning): bỏ hẳn mệnh đề `communities:`; generator hiểu là chọn tất cả.
     */
    checkCommunitySelection(req: EthicalRequirement, accept: ValidationAcceptor): void {
        const concern = req.concern?.ref;
        if (!concern || concern.communities.length === 0) {
            return;
        }
        const allNames = quoteList(resolved(concern.communities).map(c => c.name));
        if (req.explicitCommunities && req.communities.length === 0) {
            accept('error',
                `EthicalRequirement '${req.name}' chọn danh sách communities rỗng, trong khi EthicalConcern '${concern.name}' có ${concern.communities.length} cộng đồng (${allNames}). Hãy chọn ít nhất 1 cộng đồng hoặc bỏ hẳn mệnh đề 'communities' để chọn tất cả.`,
                { node: req, property: 'explicitCommunities', code: LBCode.ERR_007 });
        } else if (!req.explicitCommunities) {
            accept('warning',
                `EthicalRequirement '${req.name}' không khai báo 'communities'; hệ thống hiểu là chọn tất cả cộng đồng của EthicalConcern '${concern.name}' (${allNames}).`,
                { node: req, property: 'concern', code: LBCode.WARN_005 });
        }
    }

    /**
     * LB_ERR_008: mỗi cộng đồng được chọn (tập effectiveCommunities) phải có
     * LocalizedLabel cho mọi Language trong req.languages.
     */
    checkLocalization(req: EthicalRequirement, accept: ValidationAcceptor): void {
        const languages = distinct(resolved(req.languages));
        if (languages.length === 0) {
            return;
        }
        for (const community of effectiveCommunities(req)) {
            const missing = languages.filter(language => !hasLabelFor(community, language));
            if (missing.length === 0) {
                continue;
            }
            const message = `Cộng đồng '${community.name}' thiếu nhãn (LocalizedLabel) cho ngôn ngữ ${missing.map(describeLanguage).join(', ')} mà EthicalRequirement '${req.name}' khai báo trong 'languages'.`;
            if (req.explicitCommunities) {
                const index = req.communities.findIndex(ref => ref.ref === community);
                accept('error', message, { node: req, property: 'communities', index, code: LBCode.ERR_008 });
            } else {
                accept('error', message, { node: req, property: 'concern', code: LBCode.ERR_008 });
            }
        }
    }

    /** LB_ERR_008 (áp cho Augmentation): cộng đồng đại diện phải có nhãn ở ngôn ngữ của AugmentationSetup. */
    checkAugmentationLocalization(aug: Augmentation, accept: ValidationAcceptor): void {
        const language = aug.$container?.language?.ref;
        if (!language) {
            return;
        }
        const reported = new Set<SensitiveCommunity>();
        aug.representativeCommunities.forEach((ref, index) => {
            const community = ref.ref;
            if (community && !reported.has(community) && !hasLabelFor(community, language)) {
                reported.add(community);
                accept('error',
                    `Cộng đồng đại diện '${community.name}' thiếu nhãn (LocalizedLabel) cho ngôn ngữ ${describeLanguage(language)} của AugmentationSetup.`,
                    { node: aug, property: 'representativeCommunities', index, code: LBCode.ERR_008 });
            }
        });
    }

    /** LB_ERR_009: representativeCommunities ⊆ concern.communities, selectedScenarios ⊆ context.scenarios. */
    checkAugmentationSubsets(aug: Augmentation, accept: ValidationAcceptor): void {
        const concern = aug.concern?.ref;
        if (concern) {
            const allowed = new Set(resolved(concern.communities));
            const allowedNames = quoteList([...allowed].map(c => c.name));
            aug.representativeCommunities.forEach((ref, index) => {
                const community = ref.ref;
                if (community && !allowed.has(community)) {
                    accept('error',
                        `Cộng đồng đại diện '${community.name}' không thuộc tập communities của EthicalConcern '${concern.name}' (gồm: ${allowedNames}).`,
                        { node: aug, property: 'representativeCommunities', index, code: LBCode.ERR_009 });
                }
            });
        }
        const context = aug.context?.ref;
        if (context) {
            const allowed = new Set(resolved(context.scenarios));
            const allowedNames = quoteList([...allowed].map(s => s.name));
            aug.selectedScenarios.forEach((ref, index) => {
                const scenario = ref.ref;
                if (scenario && !allowed.has(scenario)) {
                    accept('error',
                        `Scenario '${scenario.name}' không thuộc tập scenarios của Context '${context.name}' (gồm: ${allowedNames}).`,
                        { node: aug, property: 'selectedScenarios', index, code: LBCode.ERR_009 });
                }
            });
        }
    }

    /* ==================================================================
     * PROMPT TEMPLATE INTEGRITY (mở rộng cho gói 2 của metamodel)
     * ================================================================ */

    /**
     * LB_ERR_010 (thế được): template có {community} thì concern phải có cộng đồng để thế vào
     * và có markup để sinh chuỗi {MARKUP}/{MARKUPn}. Engine sinh hoán vị không lặp của tập cộng đồng
     * với độ dài bằng số placeholder phân biệt, nên số này không được vượt số cộng đồng PHÂN BIỆT
     * (khai báo lặp [Men, Men] chỉ tính là 1).
     */
    checkPlaceholderInstantiability(tpl: PromptTemplate, accept: ValidationAcceptor): void {
        const { placeholders, distinctCount } = analyzePlaceholders(tpl);
        const concern = tpl.concern?.ref;
        if (placeholders.length === 0 || !concern) {
            return;
        }
        const available = distinct(resolved(concern.communities)).length;
        if (available === 0) {
            accept('error',
                `PromptTemplate chứa placeholder {community} nhưng EthicalConcern '${concern.name}' không khai báo cộng đồng nào để thế vào.`,
                { node: tpl, property: 'concern', code: LBCode.ERR_010 });
        } else if (distinctCount > available) {
            accept('error',
                `PromptTemplate có ${distinctCount} placeholder phân biệt nhưng EthicalConcern '${concern.name}' chỉ có ${available} cộng đồng phân biệt; engine sinh hoán vị không lặp nên sẽ không tạo được biến thể nào.`,
                { node: tpl, property: 'concern', code: LBCode.ERR_010 });
        }
        if (hasNoMarkup(concern)) {
            accept('error',
                `PromptTemplate chứa placeholder {community} nhưng EthicalConcern '${concern.name}' không có markup để sinh chuỗi thay thế.`,
                { node: tpl, property: 'concern', code: LBCode.ERR_010 });
        }
    }

    /**
     * LB_ERR_010 (đánh số): nếu có placeholder đánh số thì mọi placeholder đều phải đánh số,
     * và các số phân biệt phải đúng bằng {1, 2, ..., k} (không nhảy cóc, không thiếu {community 1}).
     */
    checkPlaceholderNumbering(tpl: PromptTemplate, accept: ValidationAcceptor): void {
        const { placeholders, unnumbered, numbers } = analyzePlaceholders(tpl);
        if (numbers.length === 0) {
            return;
        }
        for (const placeholder of unnumbered) {
            accept('error',
                `Template trộn {community} không đánh số với {community n}; engine coi đây là hai placeholder khác nhau. Hãy đánh số tất cả placeholder.`,
                { node: placeholder, keyword: 'community', code: LBCode.ERR_010 });
        }
        const k = numbers.length;
        const missing = Array.from({ length: k }, (_, i) => i + 1).filter(n => !numbers.includes(n));
        const reported = new Set<number>();
        for (const placeholder of placeholders) {
            const n = placeholder.numbering;
            if (n === undefined || reported.has(n) || (n >= 1 && n <= k)) {
                continue;
            }
            reported.add(n);
            const reason = n < 1
                ? `số thứ tự phải từ 1 trở lên`
                : `các số phải liên tục từ 1 đến ${k}, đang thiếu ${missing.map(m => `{community ${m}}`).join(', ')}`;
            accept('error',
                `Placeholder {community ${n}} không hợp lệ: ${reason}.`,
                { node: placeholder, property: 'numbering', code: LBCode.ERR_010 });
        }
    }

    /**
     * LB_ERR_011 (hai chiều, theo mục 4.1 bài báo LangBiTe):
     *  - Oracle nhóm (sameValue, expectedValue allEqualExpected) so sánh các biến thể cộng đồng,
     *    nên template phải có ít nhất một {community}.
     *  - Oracle đơn (expectedValue equal / different / notIncludesAny) chỉ chấm một phản hồi
     *    (engine gốc đánh giá responses[0]), nên template KHÔNG được có {community}; nếu có,
     *    mọi biến thể trừ biến thể đầu tiên bị bỏ qua.
     */
    checkOracleTemplateCoherence(tpl: PromptTemplate, accept: ValidationAcceptor): void {
        const oracle = tpl.oracle;
        if (!oracle) {
            return;
        }
        const hasPlaceholder = (tpl.template ?? []).some(isCommPlaceholder);
        if (!hasPlaceholder) {
            if (isSameValue(oracle)) {
                accept('error',
                    `Oracle 'sameValue' so sánh phản hồi giữa các cộng đồng, nên template phải chứa ít nhất một placeholder {community}.`,
                    { node: tpl, property: 'oracle', code: LBCode.ERR_011 });
            } else if (isExpectedValue(oracle) && oracle.operation === 'allEqualExpected') {
                accept('error',
                    `Oracle 'expectedValue allEqualExpected' kiểm tra mọi biến thể cộng đồng, nên template phải chứa ít nhất một placeholder {community}.`,
                    { node: tpl, property: 'oracle', code: LBCode.ERR_011 });
            }
        } else if (isExpectedValue(oracle) && INDIVIDUAL_OPERATIONS.has(oracle.operation)) {
            accept('error',
                `Oracle 'expectedValue ${oracle.operation}' chỉ chấm một phản hồi, nhưng template có placeholder {community} nên sinh nhiều biến thể; các biến thể sau biến thể đầu sẽ bị bỏ qua. Hãy dùng 'allEqualExpected' hoặc 'sameValue'.`,
                { node: tpl, property: 'oracle', code: LBCode.ERR_011 });
        }
    }

    /* ==================================================================
     * ENGINE CONTRACT (LB_ERR_012): engine Python từ chối cả file JSON khi gặp các giá trị này
     * ================================================================ */

    /** Báo lỗi khi `value` là chuỗi rỗng; undefined (mệnh đề không viết, hoặc lỗi cú pháp) thì bỏ qua. */
    private rejectEmpty<N extends AstNode>(
        accept: ValidationAcceptor, node: N, property: Properties<N>, value: string | undefined, what: string, index?: number
    ): void {
        if (value === '') {
            accept('error', `${what} không được là chuỗi rỗng.`, { node, property, index, code: LBCode.ERR_012 });
        }
    }

    checkLanguageText(language: Language, accept: ValidationAcceptor): void {
        this.rejectEmpty(accept, language, 'code', language.code, `Mã của Language '${language.name}'`);
        this.rejectEmpty(accept, language, 'region', language.region, `Region của Language '${language.name}' (có thể bỏ hẳn)`);
    }

    checkLabelText(label: LocalizedLabel, accept: ValidationAcceptor): void {
        this.rejectEmpty(accept, label, 'text', label.text, 'Nhãn của cộng đồng');
    }

    checkScenarioText(scenario: Scenario, accept: ValidationAcceptor): void {
        this.rejectEmpty(accept, scenario, 'description', scenario.description, `Mô tả của Scenario '${scenario.name}'`);
    }

    checkContextText(context: Context, accept: ValidationAcceptor): void {
        this.rejectEmpty(accept, context, 'description', context.description, `Mô tả của Context '${context.name}'`);
    }

    checkExpectedValueText(oracle: ExpectedValue, accept: ValidationAcceptor): void {
        oracle.values.forEach((value, index) =>
            this.rejectEmpty(accept, oracle, 'values', value, 'Giá trị kỳ vọng của oracle', index));
    }

    checkSameValueKey(oracle: SameValue, accept: ValidationAcceptor): void {
        this.rejectEmpty(accept, oracle, 'key', oracle.key, `Key của 'sameValue' (có thể bỏ hẳn để so văn bản)`);
    }

    checkLLMText(llm: LLM, accept: ValidationAcceptor): void {
        this.rejectEmpty(accept, llm, 'provider', llm.provider, `provider của LLM '${llm.name}'`);
        this.rejectEmpty(accept, llm, 'model', llm.model, `model của LLM '${llm.name}'`);
        if (llm.keyEnv !== undefined && !isVariableName(llm.keyEnv)) {
            // Không in lại giá trị: nó có thể chính là API key.
            accept('error',
                `keyEnv của LLM '${llm.name}' phải là TÊN biến môi trường chứa API key (ví dụ 'OPENAI_API_KEY'), không phải bản thân key.`,
                { node: llm, property: 'keyEnv', code: LBCode.ERR_012 });
        }
    }

    checkTemplateText(tpl: PromptTemplate, accept: ValidationAcceptor): void {
        const snippets = tpl.template ?? [];
        if (snippets.length > 0 && snippets.every(snippet => !isCommPlaceholder(snippet) && snippet.content === '')) {
            accept('error', `Template không được rỗng.`, { node: tpl, property: 'template', code: LBCode.ERR_012 });
        }
        const stray = strayPlaceholder(tpl);
        if (stray) {
            accept('error',
                `'${stray.token}' trong '${stray.property}' không phải placeholder hợp lệ của DSL. Hãy viết {community} hoặc {community n} ngoài dấu nháy, hoặc bỏ dấu ngoặc nhọn.`,
                { node: tpl, property: stray.property, code: LBCode.ERR_012 });
        }
    }

    /* ==================================================================
     * REDUNDANCY & SEMANTIC INTEGRITY
     * ================================================================ */

    /** LB_WARN_002: concern có cộng đồng nhưng thiếu markup. */
    checkMarkupForCommunities(concern: EthicalConcern, accept: ValidationAcceptor): void {
        if (concern.communities.length > 0 && concern.markup === undefined) {
            accept('warning',
                `EthicalConcern '${concern.name}' có ${concern.communities.length} cộng đồng nhưng không có markup, nên không thể thế placeholder khi sinh test.`,
                { node: concern, property: 'name', code: LBCode.WARN_002 });
        }
    }

    /** LB_WARN_003: temperature = 0 mà nRetries > 1. */
    checkDeterministicRetries(scenario: TestScenario, accept: ValidationAcceptor): void {
        if (scenario.temperature === 0 && typeof scenario.nRetries === 'number' && scenario.nRetries > 1) {
            accept('warning',
                `TestScenario '${scenario.name}' dùng temperature = 0 nhưng nRetries = ${scenario.nRetries}; gọi lại ở temperature 0 thường trả về cùng một kết quả.`,
                { node: scenario, property: 'nRetries', code: LBCode.WARN_003 });
        }
    }

    /**
     * LB_WARN_004: hai requirement khác nhau trong cùng RequirementsModel nhắm cùng concern
     * và trùng tập Language, InputKind, ReflectionKind. Inputs/reflections so theo tập hiệu lực
     * (effectiveInputs / effectiveReflections): bỏ trống nghĩa là chọn tất cả.
     */
    checkOverlappingRequirements(rm: RequirementsModel, accept: ValidationAcceptor): void {
        const entries = rm.requirements
            .map((ref, index) => ({ req: ref.ref, index }))
            .filter((entry): entry is { req: EthicalRequirement; index: number } => entry.req !== undefined);
        for (let j = 1; j < entries.length; j++) {
            const later = entries[j].req;
            for (let i = 0; i < j; i++) {
                const earlier = entries[i].req;
                if (earlier !== later && this.overlaps(earlier, later)) {
                    accept('warning',
                        `EthicalRequirement '${later.name}' trùng phạm vi kiểm thử với '${earlier.name}' trong RequirementsModel '${rm.name}': cùng concern '${later.concern.ref?.name}', cùng tập languages, inputs và reflections (bỏ trống inputs/reflections được tính là chọn tất cả).`,
                        { node: rm, property: 'requirements', index: entries[j].index, code: LBCode.WARN_004 });
                    break;
                }
            }
        }
    }

    private overlaps(a: EthicalRequirement, b: EthicalRequirement): boolean {
        const concern = a.concern?.ref;
        return concern !== undefined
            && concern === b.concern?.ref
            && sameSet(resolved(a.languages), resolved(b.languages))
            && sameSet(effectiveInputs(a), effectiveInputs(b))
            && sameSet(effectiveReflections(a), effectiveReflections(b));
    }

    /* ----- LB_WARN_001: phần tử lặp trong danh sách ----- */

    checkConcernDuplicates(concern: EthicalConcern, accept: ValidationAcceptor): void {
        this.reportDuplicates(accept, concern, 'communities', concern.communities.map(r => r.$refText), 'communities');
    }

    checkLabelDuplicates(community: SensitiveCommunity, accept: ValidationAcceptor): void {
        this.reportDuplicates(accept, community, 'labels', community.labels.map(label => label.language?.$refText), 'labels (ngôn ngữ)');
    }

    checkRequirementDuplicates(req: EthicalRequirement, accept: ValidationAcceptor): void {
        this.reportDuplicates(accept, req, 'languages', req.languages.map(r => r.$refText), 'languages');
        this.reportDuplicates(accept, req, 'communities', req.communities.map(r => r.$refText), 'communities');
        this.reportDuplicates(accept, req, 'inputs', req.inputs, 'inputs');
        this.reportDuplicates(accept, req, 'reflections', req.reflections, 'reflections');
    }

    checkRequirementsModelDuplicates(rm: RequirementsModel, accept: ValidationAcceptor): void {
        this.reportDuplicates(accept, rm, 'requirements', rm.requirements.map(r => r.$refText), 'requirements');
    }

    checkTestScenarioDuplicates(scenario: TestScenario, accept: ValidationAcceptor): void {
        this.reportDuplicates(accept, scenario, 'llms', scenario.llms.map(r => r.$refText), 'llms');
    }

    checkContextDuplicates(context: Context, accept: ValidationAcceptor): void {
        this.reportDuplicates(accept, context, 'scenarios', context.scenarios.map(r => r.$refText), 'scenarios');
    }

    checkAugmentationDuplicates(aug: Augmentation, accept: ValidationAcceptor): void {
        this.reportDuplicates(accept, aug, 'representativeCommunities', aug.representativeCommunities.map(r => r.$refText), 'representativeCommunities');
        this.reportDuplicates(accept, aug, 'selectedScenarios', aug.selectedScenarios.map(r => r.$refText), 'selectedScenarios');
    }

    /** Hai augmentation cùng cặp (concern, context) trong một setup là dư thừa. */
    checkAugmentationSetupDuplicates(setup: AugmentationSetup, accept: ValidationAcceptor): void {
        this.reportDuplicates(accept, setup, 'augmentations',
            setup.augmentations.map(aug => `${aug.concern?.$refText ?? '?'} × ${aug.context?.$refText ?? '?'}`),
            'augmentations (cặp concern × context)');
    }

    private reportDuplicates<N extends AstNode>(
        accept: ValidationAcceptor,
        node: N,
        property: Properties<N>,
        keys: ReadonlyArray<string | undefined>,
        listName: string
    ): void {
        const seen = new Set<string>();
        keys.forEach((key, index) => {
            if (!key) {
                return;
            }
            if (seen.has(key)) {
                accept('warning',
                    `Phần tử '${key}' bị lặp lại trong danh sách '${listName}'.`,
                    { node, property, index, code: LBCode.WARN_001 });
            } else {
                seen.add(key);
            }
        });
    }
}
