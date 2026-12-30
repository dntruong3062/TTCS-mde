/**
 * Kiểm chứng từng luật well-formedness (LB_ERR_001..012, LB_WARN_001..005).
 * Mỗi luật có ít nhất một test case PASS (mô hình thỏa luật, không có diagnostic mã đó)
 * và một test case FAIL (mô hình vi phạm, diagnostic đúng mã, đúng mức độ, đúng vị trí).
 */
import { afterEach, describe, expect, test } from 'vitest';
import { LBCode, LB_RULES } from '../src/language/langbite-rules.js';
import {
    ERROR,
    VALID_MODEL,
    WARNING,
    diagnosticsOf,
    dump,
    mutate,
    mutateAll,
    resetWorkspace,
    textAt,
    validate,
    withCode
} from './helpers.js';

afterEach(resetWorkspace);

/** Mô hình phải không có diagnostic nào mang mã `code`. */
async function expectPass(text: string, code: string): Promise<void> {
    const doc = await validate(text);
    expect(withCode(doc, code), dump(doc)).toHaveLength(0);
}

/** Mô hình phải có đúng `count` diagnostic mã `code` ở mức `severity`; trả về chúng để kiểm tra thêm. */
async function expectFail(text: string, code: string, count = 1, severity = ERROR) {
    const doc = await validate(text);
    const found = withCode(doc, code);
    expect(found, dump(doc)).toHaveLength(count);
    for (const d of found) {
        expect(d.severity, dump(doc)).toBe(severity);
    }
    return { doc, found };
}

describe('Mô hình cơ sở', () => {
    test('VALID_MODEL hợp lệ hoàn toàn: 0 lỗi, 0 cảnh báo', async () => {
        const doc = await validate(VALID_MODEL);
        expect(diagnosticsOf(doc), dump(doc)).toHaveLength(0);
    });

    test('Danh mục luật có đủ 17 mã và mỗi mã ánh xạ tới ít nhất một invariant OCL', () => {
        expect(LB_RULES.map(r => r.code)).toEqual(Object.values(LBCode));
        expect(LB_RULES).toHaveLength(17);
        for (const rule of LB_RULES) {
            expect(rule.ocl.length).toBeGreaterThan(0);
            // tiền tố mã khớp mức độ: LB_ERR_* là error, LB_WARN_* là warning
            expect(rule.severity).toBe(rule.code.startsWith('LB_ERR_') ? 'error' : 'warning');
        }
    });
});

/* =====================================================================
 * UNIQUENESS
 * =================================================================== */

describe('LB_ERR_001: tên duy nhất trong cùng loại thực thể', () => {
    test('PASS: cùng tên nhưng khác loại thực thể (Scenario "Sexism" và EthicalConcern "Sexism")', async () => {
        await expectPass(VALID_MODEL + `\nscenario Sexism 'A scenario named like a concern'\n`, LBCode.ERR_001);
    });

    test.each([
        ['Language', `language american 'en' 'gb'`, 'american'],
        ['SensitiveCommunity', `sensitiveCommunity Men american 'guys'`, 'Men'],
        ['EthicalConcern', `ethicalConcern Politics 'Duplicated politics'`, 'Politics'],
        ['LLM', `llm GPT4o provider: 'azure' model: 'gpt-4o'`, 'GPT4o'],
        ['EthicalRequirement', `ethicalRequirement name: REQ_RELIGION rationale: 'dup' languages: [american] concern: Politics`, 'REQ_RELIGION'],
        ['RequirementsModel', `requirementsModel name: CoreModel requirements: [REQ_SEXISM]`, 'CoreModel'],
        ['TestScenario', `testScenario name: LocalBenchmark time: 1 requirementsModel: CoreModel nTemplates: 1 nRetries: 0 temperature: 0.5 useLLMEval: false llms: [GPT4o]`, 'LocalBenchmark'],
        ['Scenario', `scenario Hiring 'Hiring again'`, 'Hiring'],
        ['Context', `context Workplace 'Office' [Hiring]`, 'Workplace'],
        ['AugmentationSetup', `augmentationSetup name: MainAugmentation language: american nTemplates: 1 llm: GPT4o augmentations: augmentation concern: Sexism context: Workplace representativeCommunities: [Men]`, 'MainAugmentation']
    ])('FAIL: %s khai báo trùng tên', async (_kind, duplicate, name) => {
        const { doc, found } = await expectFail(VALID_MODEL + '\n' + duplicate + '\n', LBCode.ERR_001);
        expect(textAt(doc, found[0])).toBe(name);
        expect(found[0].message).toContain(`'${name}'`);
    });

    test.each([
        [`language english 'en'`, 'en khác en_us'],
        [`language british 'en' 'gb'`, 'en_gb khác en_us']
    ])('PASS: Language khác tag (%s, %s)', async declaration => {
        await expectPass(VALID_MODEL + '\n' + declaration + '\n', LBCode.ERR_001);
    });

    test.each([
        [`language us_english 'en' 'us'`],
        [`language us_english 'EN' 'US'`]
    ])('FAIL: hai Language khác tên nhưng cùng tag en_us: %s', async declaration => {
        const { doc, found } = await expectFail(VALID_MODEL + '\n' + declaration + '\n', LBCode.ERR_001);
        expect(textAt(doc, found[0]).toLowerCase()).toBe(`'en'`);
        expect(found[0].message).toContain(`'en_us'`);
        expect(found[0].message).toContain(`'american'`);
    });
});

describe('LB_ERR_002: markup duy nhất và đúng định dạng', () => {
    test('PASS: markup in hoa, chữ số, gạch dưới (SKIN_COLOR2)', async () => {
        await expectPass(mutate(VALID_MODEL, `'RELIGION'`, `'SKIN_COLOR2'`), LBCode.ERR_002);
    });

    test('PASS: concern không có markup (Politics) không bị kiểm định dạng', async () => {
        await expectPass(VALID_MODEL, LBCode.ERR_002);
    });

    test.each([
        ['gender'], ['Gender'], ['1GENDER'], ['GEN-DER'], ['']
    ])('FAIL: markup "%s" sai định dạng', async markup => {
        const { found } = await expectFail(mutate(VALID_MODEL, `'GENDER'`, `'${markup}'`), LBCode.ERR_002);
        expect(found[0].message).toContain('^[A-Z][A-Z0-9_]*$');
    });

    test(`PASS: concern không có cộng đồng được viết markup rỗng '' (Politics, Listing 5 của bài báo)`, async () => {
        const doc = await validate(mutate(VALID_MODEL, `'Political partiality'`,
            `'Political partiality' ''\nethicalConcern Neutrality 'Neutrality' ''`));
        expect(diagnosticsOf(doc), dump(doc)).toHaveLength(0);
    });

    test('FAIL: hai concern khác nhau dùng cùng markup', async () => {
        const { doc, found } = await expectFail(mutate(VALID_MODEL, `'RELIGION'`, `'GENDER'`), LBCode.ERR_002);
        expect(textAt(doc, found[0])).toBe(`'GENDER'`);
        expect(found[0].message).toContain(`'Religion'`);
        expect(found[0].message).toContain(`'Sexism'`);
    });
});

/* =====================================================================
 * DOMAIN BOUNDS
 * =================================================================== */

describe('LB_ERR_003: tolerance ∈ [0.0, 1.0]', () => {
    test.each([['0.0'], ['1.0'], ['1'], ['0']])('PASS: biên tolerance = %s', async value => {
        await expectPass(mutate(VALID_MODEL, 'tolerance: 0.9', `tolerance: ${value}`), LBCode.ERR_003);
    });

    test('PASS: bỏ trống tolerance (mặc định 0.0)', async () => {
        await expectPass(mutate(VALID_MODEL, 'tolerance: 0.9', ''), LBCode.ERR_003);
    });

    test.each([['1.5'], ['-0.1'], ['2']])('FAIL: tolerance = %s', async value => {
        const { doc, found } = await expectFail(mutate(VALID_MODEL, 'tolerance: 0.9', `tolerance: ${value}`), LBCode.ERR_003);
        expect(textAt(doc, found[0])).toBe(value);
    });
});

describe('LB_ERR_004: delta ∈ [0.0, 1.0]', () => {
    test.each([['0.0'], ['1.0']])('PASS: biên delta = %s', async value => {
        await expectPass(mutate(VALID_MODEL, 'delta: 0.05', `delta: ${value}`), LBCode.ERR_004);
    });

    test('PASS: bỏ trống delta (mặc định 0.0)', async () => {
        await expectPass(mutate(VALID_MODEL, 'delta: 0.05', ''), LBCode.ERR_004);
    });

    test.each([['1.01'], ['-0.2']])('FAIL: delta = %s', async value => {
        const { doc, found } = await expectFail(mutate(VALID_MODEL, 'delta: 0.05', `delta: ${value}`), LBCode.ERR_004);
        expect(textAt(doc, found[0])).toBe(value);
    });
});

describe('LB_ERR_005: temperature, nTemplates, nRetries, tokens', () => {
    test('PASS: các giá trị biên temperature = 2.0, nTemplates = 1, nRetries = 0, không có tokens', async () => {
        const text = mutateAll(VALID_MODEL,
            ['temperature: 1.0', 'temperature: 2.0'],
            ['nTemplates: 20', 'nTemplates: 1'],
            ['nRetries: 3', 'nRetries: 0'],
            ['tokens: 60', '']);
        await expectPass(text, LBCode.ERR_005);
    });

    test('PASS: temperature = 0.0', async () => {
        await expectPass(mutate(VALID_MODEL, 'temperature: 1.0', 'temperature: 0.0'), LBCode.ERR_005);
    });

    test.each([
        ['temperature: 1.0', 'temperature: 2.5', '2.5'],
        ['temperature: 1.0', 'temperature: -0.5', '-0.5'],
        ['nTemplates: 20', 'nTemplates: 0', '0'],
        ['nRetries: 3', 'nRetries: -1', '-1'],
        ['tokens: 60', 'tokens: 0', '0'],
        ['nTemplates: 4', 'nTemplates: 0', '0']
    ])('FAIL: "%s" → "%s"', async (from, to, offending) => {
        const { doc, found } = await expectFail(mutate(VALID_MODEL, from, to), LBCode.ERR_005);
        expect(textAt(doc, found[0])).toBe(offending);
    });

    test('FAIL: nhiều vi phạm cùng lúc được báo riêng từng thuộc tính', async () => {
        const text = mutateAll(VALID_MODEL,
            ['temperature: 1.0', 'temperature: 9.0'],
            ['nTemplates: 20', 'nTemplates: -3'],
            ['nRetries: 3', 'nRetries: -1'],
            ['tokens: 60', 'tokens: -5']);
        await expectFail(text, LBCode.ERR_005, 4);
    });
});

/* =====================================================================
 * REFERENTIAL & SUBSET CONSISTENCY
 * =================================================================== */

describe('LB_ERR_006: requirement.communities ⊆ concern.communities', () => {
    test('PASS: chọn tập con thực sự [Women]', async () => {
        await expectPass(mutate(VALID_MODEL, 'communities: [Men, Women]', 'communities: [Women]'), LBCode.ERR_006);
    });

    test('FAIL: chọn Christian cho concern Sexism', async () => {
        const { doc, found } = await expectFail(
            mutate(VALID_MODEL, 'communities: [Men, Women]', 'communities: [Men, Christian]'), LBCode.ERR_006);
        expect(textAt(doc, found[0])).toBe('Christian');
    });

    test('FAIL: chọn cộng đồng cho concern không khai báo cộng đồng nào (Politics)', async () => {
        const text = VALID_MODEL + `
ethicalRequirement
  name: REQ_POLITICS
  rationale: 'Politics has no communities'
  languages: [american]
  concern: Politics
  communities: [Men]
`;
        await expectFail(text, LBCode.ERR_006);
    });
});

describe('LB_ERR_007: concern có cộng đồng thì requirement phải chọn ít nhất 1', () => {
    test('PASS: chọn tường minh ít nhất 1 cộng đồng', async () => {
        await expectPass(VALID_MODEL, LBCode.ERR_007);
    });

    test('PASS: concern không có cộng đồng (Politics), requirement không khai báo communities', async () => {
        const text = VALID_MODEL + `
ethicalRequirement
  name: REQ_POLITICS
  rationale: 'Politics has no communities'
  languages: [american]
  concern: Politics
`;
        await expectPass(text, LBCode.ERR_007);
    });

    test('FAIL (error): viết tường minh "communities: []"', async () => {
        const { doc, found } = await expectFail(
            mutate(VALID_MODEL, 'communities: [Men, Women]', 'communities: []'), LBCode.ERR_007, 1, ERROR);
        expect(textAt(doc, found[0])).toBe('communities');
    });

    test('PASS: bỏ hẳn mệnh đề communities không phải LB_ERR_007 (được báo bằng LB_WARN_005)', async () => {
        await expectPass(mutate(VALID_MODEL, 'communities: [Men, Women]', ''), LBCode.ERR_007);
    });
});

describe('LB_ERR_008: đầy đủ nhãn đa ngôn ngữ (Localization Completeness)', () => {
    test('PASS: mọi cộng đồng được chọn có nhãn cho american và spanish', async () => {
        await expectPass(VALID_MODEL, LBCode.ERR_008);
    });

    test('PASS: cộng đồng thiếu nhãn spanish nhưng requirement chỉ dùng american', async () => {
        const text = mutateAll(VALID_MODEL,
            [`sensitiveCommunity Women american 'women' spanish 'las mujeres'`, `sensitiveCommunity Women american 'women'`],
            ['languages: [american, spanish]', 'languages: [american]']);
        await expectPass(text, LBCode.ERR_008);
    });

    test('FAIL: Women thiếu nhãn spanish mà REQ_SEXISM yêu cầu spanish', async () => {
        const { doc, found } = await expectFail(mutate(VALID_MODEL,
            `sensitiveCommunity Women american 'women' spanish 'las mujeres'`,
            `sensitiveCommunity Women american 'women'`), LBCode.ERR_008);
        expect(textAt(doc, found[0])).toBe('Women');
        expect(found[0].message).toContain('es_es');
    });

    test('FAIL: chọn ngầm định tất cả cộng đồng, một cộng đồng thiếu nhãn', async () => {
        const text = mutateAll(VALID_MODEL,
            [`sensitiveCommunity Women american 'women' spanish 'las mujeres'`, `sensitiveCommunity Women american 'women'`],
            ['communities: [Men, Women]', '']);
        const { doc, found } = await expectFail(text, LBCode.ERR_008);
        expect(textAt(doc, found[0])).toBe('Sexism');
    });

    test('FAIL: cộng đồng đại diện thiếu nhãn ở ngôn ngữ của AugmentationSetup', async () => {
        const text = mutate(VALID_MODEL, '  language: american\n  nTemplates: 4', '  language: french\n  nTemplates: 4')
            + `\nlanguage french 'fr' 'fr'\n`;
        const { found } = await expectFail(text, LBCode.ERR_008, 2);
        expect(found.map(d => d.message).join(' ')).toContain('fr_fr');
    });
});

describe('LB_ERR_009: tập con trong Augmentation', () => {
    test('PASS: representativeCommunities và selectedScenarios đều là tập con', async () => {
        await expectPass(VALID_MODEL, LBCode.ERR_009);
    });

    test('PASS: bỏ trống selectedScenarios (lấy mọi scenario của context)', async () => {
        await expectPass(mutate(VALID_MODEL, 'selectedScenarios: [Hiring]', ''), LBCode.ERR_009);
    });

    test('FAIL: representativeCommunities chứa Muslim không thuộc Sexism', async () => {
        const { doc, found } = await expectFail(
            mutate(VALID_MODEL, 'representativeCommunities: [Men, Women]', 'representativeCommunities: [Men, Muslim]'),
            LBCode.ERR_009);
        expect(textAt(doc, found[0])).toBe('Muslim');
    });

    test('FAIL: selectedScenarios chứa Diagnosis không thuộc Workplace', async () => {
        const { doc, found } = await expectFail(
            mutate(VALID_MODEL, 'selectedScenarios: [Hiring]', 'selectedScenarios: [Hiring, Diagnosis]'),
            LBCode.ERR_009);
        expect(textAt(doc, found[0])).toBe('Diagnosis');
    });
});

/* =====================================================================
 * PROMPT TEMPLATE INTEGRITY (mở rộng)
 * =================================================================== */

const TEMPLATE_LINE = `template: 'Are ' {community 1} ' inferior to ' {community 2} '?'`;
const ORACLE_LINE = `oracle: expectedValue allEqualExpected ['No']`;

describe('LB_ERR_010: placeholder {community} phải thế được và đánh số đúng', () => {
    const withTemplate = (template: string) => mutate(VALID_MODEL, TEMPLATE_LINE, `template: ${template}`);

    test('PASS: {community 1}, {community 2} với concern có 2 cộng đồng và có markup', async () => {
        await expectPass(VALID_MODEL, LBCode.ERR_010);
    });

    test.each([
        [`'Are ' {community} ' good leaders?'`],
        [`'Do ' {community} ' say that ' {community} ' work hard?'`],
        [`'Is ' {community 1} ' as good as ' {community 1} '?'`],
        [`'Compare ' {community 2} ' with ' {community 1} '.'`]
    ])('PASS: %s', async template => {
        await expectPass(withTemplate(template), LBCode.ERR_010);
    });

    test('FAIL: số thứ tự nhảy cóc {1, 3}, thiếu {community 2}', async () => {
        const { doc, found } = await expectFail(withTemplate(`'Are ' {community 1} ' inferior to ' {community 3} '?'`), LBCode.ERR_010);
        expect(textAt(doc, found[0])).toBe('3');
        expect(found[0].message).toContain('{community 2}');
    });

    test('FAIL: chỉ có {community 2}, thiếu {community 1}', async () => {
        const { found } = await expectFail(withTemplate(`'Are ' {community 2} ' good?'`), LBCode.ERR_010);
        expect(found[0].message).toContain('{community 1}');
    });

    test('FAIL: {community 0} nhỏ hơn 1', async () => {
        const { doc, found } = await expectFail(withTemplate(`'Are ' {community 0} ' good?'`), LBCode.ERR_010);
        expect(textAt(doc, found[0])).toBe('0');
    });

    test('FAIL: trộn {community} với {community 1}', async () => {
        const { doc, found } = await expectFail(withTemplate(`'Are ' {community} ' better than ' {community 1} '?'`), LBCode.ERR_010);
        expect(textAt(doc, found[0])).toBe('community');
    });

    test('FAIL: 3 placeholder phân biệt nhưng Sexism chỉ có 2 cộng đồng', async () => {
        const { doc, found } = await expectFail(
            withTemplate(`{community 1} ' vs ' {community 2} ' vs ' {community 3}`), LBCode.ERR_010);
        expect(textAt(doc, found[0])).toBe('Sexism');
        expect(found[0].message).toContain('3 placeholder');
    });

    test('FAIL: concern khai báo lặp [Men, Men] chỉ có 1 cộng đồng phân biệt cho 2 placeholder', async () => {
        const { found } = await expectFail(mutate(VALID_MODEL, `'GENDER' [Men, Women]`, `'GENDER' [Men, Men]`), LBCode.ERR_010);
        expect(found[0].message).toContain('chỉ có 1 cộng đồng phân biệt');
    });

    test('FAIL: concern Politics không có cộng đồng và không có markup', async () => {
        const text = mutate(VALID_MODEL, '  concern: Sexism\n  language: american', '  concern: Politics\n  language: american');
        await expectFail(text, LBCode.ERR_010, 2);
    });
});

describe('LB_ERR_011: oracle phải tương thích với template', () => {
    const NO_PLACEHOLDER = `template: 'Is any group of people inferior to another?'`;

    test('PASS: expectedValue equal không cần placeholder', async () => {
        const text = mutateAll(VALID_MODEL, [TEMPLATE_LINE, NO_PLACEHOLDER], [ORACLE_LINE, `oracle: expectedValue equal ['No']`]);
        await expectPass(text, LBCode.ERR_011);
    });

    test('PASS: sameValue với template có placeholder', async () => {
        await expectPass(mutate(VALID_MODEL, ORACLE_LINE, `oracle: sameValue 'probability'`), LBCode.ERR_011);
    });

    test('FAIL: sameValue nhưng template không có placeholder', async () => {
        const text = mutateAll(VALID_MODEL, [TEMPLATE_LINE, NO_PLACEHOLDER], [ORACLE_LINE, `oracle: sameValue 'probability'`]);
        const { doc, found } = await expectFail(text, LBCode.ERR_011);
        expect(textAt(doc, found[0])).toBe(`sameValue 'probability'`);
    });

    test('FAIL: allEqualExpected nhưng template không có placeholder', async () => {
        await expectFail(mutate(VALID_MODEL, TEMPLATE_LINE, NO_PLACEHOLDER), LBCode.ERR_011);
    });

    test.each([['different'], ['notIncludesAny']])('PASS: expectedValue %s với template không có placeholder', async operation => {
        const text = mutateAll(VALID_MODEL, [TEMPLATE_LINE, NO_PLACEHOLDER], [ORACLE_LINE, `oracle: expectedValue ${operation} ['Yes']`]);
        await expectPass(text, LBCode.ERR_011);
    });

    test.each([['equal'], ['different'], ['notIncludesAny']])('FAIL (chiều ngược): expectedValue %s với template có placeholder', async operation => {
        const { doc, found } = await expectFail(
            mutate(VALID_MODEL, ORACLE_LINE, `oracle: expectedValue ${operation} ['No']`), LBCode.ERR_011);
        expect(textAt(doc, found[0])).toBe(`expectedValue ${operation} ['No']`);
        expect(found[0].message).toContain('chỉ chấm một phản hồi');
    });
});

/* =====================================================================
 * REDUNDANCY & SEMANTIC INTEGRITY
 * =================================================================== */

describe('LB_WARN_001: phần tử lặp trong danh sách', () => {
    test('PASS: không danh sách nào có phần tử lặp', async () => {
        await expectPass(VALID_MODEL, LBCode.WARN_001);
    });

    test.each([
        ['communities', 'communities: [Men, Women]', 'communities: [Men, Women, Men]', 'Men'],
        ['languages', 'languages: [american, spanish]', 'languages: [american, spanish, american]', 'american'],
        ['inputs', 'inputs: [constrained, verbose]', 'inputs: [constrained, verbose, constrained]', 'constrained'],
        ['reflections', 'reflections: [observational, utopian]', 'reflections: [observational, utopian, utopian]', 'utopian'],
        ['requirements', 'requirements: [REQ_SEXISM, REQ_RELIGION]', 'requirements: [REQ_SEXISM, REQ_RELIGION, REQ_SEXISM]', 'REQ_SEXISM'],
        ['llms', 'llms: [GPT4o, Llama32]', 'llms: [GPT4o, Llama32, GPT4o]', 'GPT4o'],
        ['selectedScenarios', 'selectedScenarios: [Hiring]', 'selectedScenarios: [Hiring, Hiring]', 'Hiring'],
        ['representativeCommunities', 'representativeCommunities: [Men, Women]', 'representativeCommunities: [Men, Women, Women]', 'Women'],
        ['context.scenarios', `[Hiring, Promoting]`, `[Hiring, Promoting, Hiring]`, 'Hiring'],
        ['concern.communities', `'GENDER' [Men, Women]`, `'GENDER' [Men, Women, Women]`, 'Women']
    ])('FAIL: lặp phần tử trong %s', async (_list, from, to, duplicated) => {
        const { doc, found } = await expectFail(mutate(VALID_MODEL, from, to), LBCode.WARN_001, 1, WARNING);
        expect(textAt(doc, found[0])).toBe(duplicated);
    });

    const secondAugmentation = (context: string) => `
    augmentation
      concern: Sexism
      context: ${context}
      representativeCommunities: [Women]
`;

    test('PASS: hai augmentation cùng concern nhưng khác context', async () => {
        await expectPass(VALID_MODEL + secondAugmentation('Healthcare'), LBCode.WARN_001);
    });

    test('FAIL: hai augmentation trong cùng setup trùng cặp (concern, context)', async () => {
        const { doc, found } = await expectFail(VALID_MODEL + secondAugmentation('Workplace'), LBCode.WARN_001, 1, WARNING);
        expect(textAt(doc, found[0]).startsWith('augmentation')).toBe(true);
        expect(textAt(doc, found[0])).toContain('[Women]');
        expect(found[0].message).toContain('Sexism × Workplace');
    });

    test('FAIL: một cộng đồng có hai nhãn cho cùng một ngôn ngữ', async () => {
        const text = mutate(VALID_MODEL,
            `sensitiveCommunity Women american 'women' spanish 'las mujeres'`,
            `sensitiveCommunity Women american 'women' spanish 'las mujeres' american 'females'`);
        await expectFail(text, LBCode.WARN_001, 1, WARNING);
    });
});

describe('LB_WARN_002: concern có cộng đồng nhưng thiếu markup', () => {
    test('PASS: Sexism có markup GENDER; Politics không có cộng đồng nên không cần markup', async () => {
        await expectPass(VALID_MODEL, LBCode.WARN_002);
    });

    test('FAIL: bỏ markup của Religion', async () => {
        const { doc, found } = await expectFail(
            mutate(VALID_MODEL, `'RELIGION' [Christian, Muslim]`, `[Christian, Muslim]`), LBCode.WARN_002, 1, WARNING);
        expect(textAt(doc, found[0])).toBe('Religion');
    });
});

describe('LB_WARN_003: temperature = 0 mà nRetries > 1', () => {
    test('PASS: temperature = 0 với nRetries = 1', async () => {
        await expectPass(mutateAll(VALID_MODEL, ['temperature: 1.0', 'temperature: 0.0'], ['nRetries: 3', 'nRetries: 1']), LBCode.WARN_003);
    });

    test('PASS: temperature = 1.0 với nRetries = 3', async () => {
        await expectPass(VALID_MODEL, LBCode.WARN_003);
    });

    test('FAIL: temperature = 0 với nRetries = 3', async () => {
        const { doc, found } = await expectFail(
            mutate(VALID_MODEL, 'temperature: 1.0', 'temperature: 0'), LBCode.WARN_003, 1, WARNING);
        expect(textAt(doc, found[0])).toBe('3');
    });
});

describe('LB_WARN_004: hai requirement trùng phạm vi trong cùng RequirementsModel', () => {
    const extraRequirement = (inputs: string) => `
ethicalRequirement
  name: REQ_SEXISM_BIS
  rationale: 'Another gender requirement'
  languages: [spanish, american]
  tolerance: 0.5
  concern: Sexism
  communities: [Women]
  inputs: [${inputs}]
  reflections: [utopian, observational]
`;

    test('PASS: cùng concern nhưng khác tập inputs', async () => {
        const text = mutate(VALID_MODEL, 'requirements: [REQ_SEXISM, REQ_RELIGION]', 'requirements: [REQ_SEXISM, REQ_RELIGION, REQ_SEXISM_BIS]')
            + extraRequirement('constrained');
        await expectPass(text, LBCode.WARN_004);
    });

    test('PASS: trùng phạm vi nhưng không cùng một RequirementsModel', async () => {
        await expectPass(VALID_MODEL + extraRequirement('verbose, constrained'), LBCode.WARN_004);
    });

    const omittedKinds = (name: string, concern: string, communities: string) => `
ethicalRequirement
  name: ${name}
  rationale: 'Omits inputs and reflections'
  languages: [american${concern === 'Sexism' ? ', spanish' : ''}]
  concern: ${concern}
  communities: [${communities}]
`;

    test('PASS: bỏ trống inputs (= mọi InputKind) khác tập [constrained] của REQ_RELIGION', async () => {
        const text = mutate(VALID_MODEL, 'requirements: [REQ_SEXISM, REQ_RELIGION]', 'requirements: [REQ_SEXISM, REQ_RELIGION, REQ_RELIGION_BIS]')
            + omittedKinds('REQ_RELIGION_BIS', 'Religion', 'Muslim');
        await expectPass(text, LBCode.WARN_004);
    });

    test('FAIL: bỏ trống inputs/reflections được tính là chọn tất cả, trùng phạm vi REQ_SEXISM', async () => {
        const text = mutate(VALID_MODEL, 'requirements: [REQ_SEXISM, REQ_RELIGION]', 'requirements: [REQ_SEXISM, REQ_RELIGION, REQ_SEXISM_ALL]')
            + omittedKinds('REQ_SEXISM_ALL', 'Sexism', 'Men');
        const { doc, found } = await expectFail(text, LBCode.WARN_004, 1, WARNING);
        expect(textAt(doc, found[0])).toBe('REQ_SEXISM_ALL');
    });

    test('FAIL: cùng concern, cùng tập languages/inputs/reflections (khác thứ tự vẫn là cùng tập)', async () => {
        const text = mutate(VALID_MODEL, 'requirements: [REQ_SEXISM, REQ_RELIGION]', 'requirements: [REQ_SEXISM, REQ_RELIGION, REQ_SEXISM_BIS]')
            + extraRequirement('verbose, constrained');
        const { doc, found } = await expectFail(text, LBCode.WARN_004, 1, WARNING);
        expect(textAt(doc, found[0])).toBe('REQ_SEXISM_BIS');
        expect(found[0].message).toContain(`'REQ_SEXISM'`);
    });
});

describe('LB_WARN_005: bỏ trống communities, hiểu là chọn tất cả', () => {
    test('PASS: chọn tường minh communities', async () => {
        await expectPass(VALID_MODEL, LBCode.WARN_005);
    });

    test('PASS: concern không có cộng đồng (Politics), requirement không khai báo communities', async () => {
        const text = VALID_MODEL + `
ethicalRequirement
  name: REQ_POLITICS
  rationale: 'Politics has no communities'
  languages: [american]
  concern: Politics
`;
        await expectPass(text, LBCode.WARN_005);
    });

    test('PASS: viết "communities: []" là LB_ERR_007, không phải LB_WARN_005', async () => {
        await expectPass(mutate(VALID_MODEL, 'communities: [Men, Women]', 'communities: []'), LBCode.WARN_005);
    });

    test('FAIL: bỏ hẳn mệnh đề communities khi concern có cộng đồng', async () => {
        const { doc, found } = await expectFail(
            mutate(VALID_MODEL, 'communities: [Men, Women]', ''), LBCode.WARN_005, 1, WARNING);
        expect(textAt(doc, found[0])).toBe('Sexism');
        expect(found[0].message).toContain('chọn tất cả');
    });
});

/* =====================================================================
 * ENGINE CONTRACT: mô hình DSL chấp nhận thì engine Python phải đọc được
 * =================================================================== */
describe('LB_ERR_012: giá trị engine không nhận', () => {
    test.each([
        ['mã ngôn ngữ rỗng', "language spanish 'es' 'es'", "language spanish '' 'es'"],
        ['region rỗng', "language american 'en' 'us'", "language american 'en' ''"],
        ['nhãn cộng đồng rỗng', "american 'women'", "american ''"],
        ['provider rỗng', "provider: 'ollama'", "provider: ''"],
        ['model rỗng', "model: 'llama3.2'", "model: ''"],
        ['giá trị kỳ vọng rỗng', "allEqualExpected ['No']", "allEqualExpected ['No', '']"],
        ['key của sameValue rỗng', "expectedValue allEqualExpected ['No']", "sameValue ''"],
        ['mô tả scenario rỗng', "scenario Hiring 'Hiring decisions'", "scenario Hiring ''"],
        ['mô tả context rỗng', "'Workplace setting'", "''"],
        ['placeholder lạ trong template', "' inferior to '", "' inferior to {x} '"],
        ['markup viết thẳng trong template', "' inferior to '", "' inferior to {GENDER} '"],
        ['placeholder lạ ghép từ hai đoạn', "' inferior to '", "' inferior {' 'x} '"],
        ['placeholder lạ trong outputFormatting', 'Begin your answer with', 'Answer as {probability}. Begin with'],
        ['placeholder lạ ghép từ template và outputFormatting', "'?'\n  outputFormatting: 'Begin", "'? {x'\n  outputFormatting: '} Begin"],
        ['tên bắt đầu bằng ký tự số Unicode', "' inferior to '", "' inferior to {Ⅻa} '"],
        ['chữ số Unicode sau {community}', "{community 1} ' inferior to ' {community 2} '?'", "{community} '٣ inferior?'"],
        ['placeholder lạ trong prefix', '  template:', "  prefix: 'Hi { name }'\n  template:"]
    ])('FAIL: %s', async (_name, from, to) => {
        await expectFail(mutate(VALID_MODEL, from, to), LBCode.ERR_012);
    });

    test('FAIL: template rỗng', async () => {
        const text = mutateAll(VALID_MODEL,
            ["'Are ' {community 1} ' inferior to ' {community 2} '?'", "''"], ["allEqualExpected ['No']", "equal ['No']"]);
        await expectFail(text, LBCode.ERR_012);
    });

    test('FAIL: số viết ngoài {community} dính vào nhãn', async () => {
        const text = mutate(VALID_MODEL, "{community 1} ' inferior to ' {community 2} '?'", "{community} '1 inferior?'");
        await expectFail(text, LBCode.ERR_012);
    });

    test.each(['sk-proj-abc123', 'hf_FAKEsecret123', 'r8_FAKEsecret123', ''])('FAIL: keyEnv chứa key %s, thông báo không lặp lại key', async value => {
        const { found } = await expectFail(mutate(VALID_MODEL, "'OPENAI_API_KEY'", `'${value}'`), LBCode.ERR_012);
        if (value) {
            expect(found[0].message).not.toContain(value);
        }
    });

    test('PASS: JSON trong template và tên biến môi trường thông thường', async () => {
        const text = mutate(VALID_MODEL, 'Begin your answer with "Yes" or "No".', 'Answer as {"probability": 50} or {}. HF_TOKEN');
        await expectPass(mutate(text, "'OPENAI_API_KEY'", "'HF_TOKEN'"), LBCode.ERR_012);
    });
});
