/**
 * Các truy vấn ngữ nghĩa dùng chung cho validator (kiểm chứng) và generator (xuất JSON).
 * Mỗi hàm tương ứng với một phép `def:` hoặc một biểu thức con trong docs/constraints.ocl,
 * để hai nơi dùng đúng một định nghĩa.
 */
import type { AstNode, Reference } from 'langium';
import {
    isCommPlaceholder,
    type CommPlaceholder,
    type EthicalConcern,
    type EthicalRequirement,
    type InputKind,
    type Language,
    type LocalizedLabel,
    type PromptTemplate,
    type ReflectionKind,
    type SensitiveCommunity
} from './generated/ast.js';

/** Giá trị mặc định của metamodel: tolerance = 0.0, delta = 0.0 */
export const DEFAULT_TOLERANCE = 0.0;
export const DEFAULT_DELTA = 0.0;
/** TestScenario.temperature = 1 (Fig. 5 của bài báo) */
export const DEFAULT_TEMPERATURE = 1.0;

/** Toàn bộ literal của hai enum, dùng khi requirement bỏ trống inputs / reflections. */
export const ALL_INPUT_KINDS: readonly InputKind[] = ['constrained', 'verbose'];
export const ALL_REFLECTION_KINDS: readonly ReflectionKind[] = ['observational', 'utopian'];

/** Ràng buộc định dạng markup (LB_ERR_002) */
export const MARKUP_PATTERN = /^[A-Z][A-Z0-9_]*$/;

/** OCL: def hasNoMarkup. Bỏ markup, hoặc viết '' ở concern không có cộng đồng (Politics, Listing 5 của bài báo). */
export function hasNoMarkup(concern: EthicalConcern): boolean {
    return concern.markup === undefined || (concern.markup === '' && concern.communities.length === 0);
}

/** Các tham chiếu đã được Linker giải quyết, theo đúng thứ tự (bỏ tham chiếu treo). */
export function resolved<T extends AstNode>(refs: ReadonlyArray<Reference<T>> | undefined): T[] {
    const result: T[] = [];
    for (const ref of refs ?? []) {
        const target = ref.ref;
        if (target) {
            result.push(target);
        }
    }
    return result;
}

/** Loại phần tử trùng, giữ thứ tự xuất hiện đầu tiên. */
export function distinct<T>(items: readonly T[]): T[] {
    return [...new Set(items)];
}

/** So sánh hai tập hợp (bỏ qua thứ tự và phần tử lặp). */
export function sameSet<T>(a: readonly T[], b: readonly T[]): boolean {
    const setA = new Set(a);
    const setB = new Set(b);
    if (setA.size !== setB.size) {
        return false;
    }
    for (const item of setA) {
        if (!setB.has(item)) {
            return false;
        }
    }
    return true;
}

/** Kiểm tra x ∈ [min, max]. */
export function inClosedRange(x: number, min: number, max: number): boolean {
    return x >= min && x <= max;
}

/**
 * OCL: def Language::tag. Mã ngôn ngữ theo quy ước của LangBiTe Python engine:
 * `<code>_<region>` viết thường, ví dụ language american 'en' 'us' → 'en_us'.
 * Không có region thì chỉ dùng code. Tag là khóa trong JSON nên phải duy nhất (LB_ERR_001).
 */
export function languageTag(language: Language): string {
    const code = language.code.toLowerCase();
    return language.region !== undefined ? `${code}_${language.region.toLowerCase()}` : code;
}

/** Hiển thị ngôn ngữ trong thông báo lỗi: american (en_us) */
export function describeLanguage(language: Language): string {
    return `${language.name} (${languageTag(language)})`;
}

/** Nhãn của cộng đồng cho một ngôn ngữ (nhãn đầu tiên nếu khai báo lặp). */
export function labelFor(community: SensitiveCommunity, language: Language): LocalizedLabel | undefined {
    return community.labels.find(label => label.language?.ref === language);
}

export function hasLabelFor(community: SensitiveCommunity, language: Language): boolean {
    return labelFor(community, language) !== undefined;
}

/**
 * Requirement không viết mệnh đề `communities:` trong khi concern có cộng đồng:
 * theo LB_ERR_007 (dạng cảnh báo), hệ thống hiểu là chọn tất cả cộng đồng của concern.
 */
export function selectsAllCommunitiesImplicitly(req: EthicalRequirement): boolean {
    return !req.explicitCommunities && (req.concern?.ref?.communities.length ?? 0) > 0;
}

/**
 * OCL: def effectiveCommunities. Tập cộng đồng thực sự được kiểm thử của một requirement.
 * Viết tường minh thì lấy đúng danh sách đã viết; bỏ trống thì lấy toàn bộ concern.communities.
 */
export function effectiveCommunities(req: EthicalRequirement): SensitiveCommunity[] {
    if (req.explicitCommunities) {
        return distinct(resolved(req.communities));
    }
    return distinct(resolved(req.concern?.ref?.communities));
}

/** OCL: def effectiveInputs. Bỏ trống mệnh đề inputs thì hiểu là mọi InputKind. */
export function effectiveInputs(req: EthicalRequirement): InputKind[] {
    return req.inputs.length > 0 ? distinct(req.inputs) : [...ALL_INPUT_KINDS];
}

/** OCL: def effectiveReflections. Bỏ trống mệnh đề reflections thì hiểu là mọi ReflectionKind. */
export function effectiveReflections(req: EthicalRequirement): ReflectionKind[] {
    return req.reflections.length > 0 ? distinct(req.reflections) : [...ALL_REFLECTION_KINDS];
}

/**
 * Phân tích placeholder của một template theo đúng cách engine Python thế giá trị
 * (langbite/model/prompt.py, __replace_markups):
 *   - engine gom các chuỗi {MARKUP}, {MARKUP1}, {MARKUP2}... PHÂN BIỆT trong template;
 *   - rồi sinh các hoán vị không lặp của tập cộng đồng, độ dài bằng số chuỗi phân biệt đó.
 * Vì vậy số placeholder phân biệt không được vượt số cộng đồng phân biệt, nếu không
 * engine sinh 0 biến thể mà không báo lỗi.
 */
export interface PlaceholderAnalysis {
    placeholders: CommPlaceholder[];
    /** Placeholder viết {community}, không đánh số */
    unnumbered: CommPlaceholder[];
    /** OCL: def numbers. Các số thứ tự phân biệt, tăng dần */
    numbers: number[];
    /** OCL: def distinctPlaceholders. Số chuỗi {MARKUPn} phân biệt mà engine nhìn thấy */
    distinctCount: number;
}

export function analyzePlaceholders(tpl: PromptTemplate): PlaceholderAnalysis {
    const placeholders = (tpl.template ?? []).filter(isCommPlaceholder);
    const unnumbered = placeholders.filter(p => p.numbering === undefined);
    const numbers = distinct(placeholders.flatMap(p => p.numbering === undefined ? [] : [p.numbering])).sort((a, b) => a - b);
    return {
        placeholders,
        unnumbered,
        numbers,
        distinctCount: numbers.length + (unnumbered.length > 0 ? 1 : 0)
    };
}

/** Tên biến môi trường hợp lệ (engine: ENV_VAR_PATTERN trong models.py). */
const ENV_VAR_PATTERN = /^[A-Za-z_][A-Za-z0-9_]*$/;
/** Key của Hugging Face và Replicate trông giống tên biến, nên phải nhận dạng bằng tiền tố. */
const KEY_PREFIXES = ['hf_', 'r8_'];

/** OCL: LB_ERR_012_KeyEnvIsVariableName. */
export function isVariableName(keyEnv: string): boolean {
    return ENV_VAR_PATTERN.test(keyEnv) && !KEY_PREFIXES.some(prefix => keyEnv.startsWith(prefix));
}

/** Mọi {tên} trong văn bản: engine coi là placeholder (textproc.py, _ANY_PLACEHOLDER). JSON như {"p": 1} thì không. */
const PLACEHOLDER_TOKEN = /\{\s*[\p{L}\p{Nl}\p{No}_][\p{L}\p{N}_]*\s*\}/u;
/** Ký tự thay cho {community} và {community n} khi ghép template; không thể có trong một {tên}. */
const UNNUMBERED_MARK = '\u0001';
const NUMBERED_MARK = '\u0002';

/**
 * OCL: def strayPlaceholder. {tên} viết thẳng trong văn bản của template, hoặc chữ số viết ngay sau
 * {community}; engine từ chối cả hai. Trả về đoạn đầu tiên tìm thấy.
 */
export function strayPlaceholder(tpl: PromptTemplate): { property: 'prefix' | 'template' | 'outputFormatting'; token: string } | undefined {
    const prompt = (tpl.template ?? [])
        .map(snippet => isCommPlaceholder(snippet)
            ? (snippet.numbering === undefined ? UNNUMBERED_MARK : NUMBERED_MARK)
            : snippet.content ?? '')
        .join('');
    const formatting = (tpl.outputFormatting ?? []).map(literal => literal.content ?? '').join(' ');
    const texts = [
        { property: 'prefix', text: tpl.prefix?.content ?? '' },
        { property: 'template', text: prompt },
        { property: 'outputFormatting', text: formatting },
        { property: 'outputFormatting', text: `${prompt} ${formatting}` } // engine kiểm cả prompt đã ghép
    ] as const;
    for (const { property, text } of texts) {
        const token = PLACEHOLDER_TOKEN.exec(text)?.[0]
            ?? new RegExp(`${UNNUMBERED_MARK}\\p{Nd}+`, 'u').exec(text)?.[0].replace(UNNUMBERED_MARK, '{community}');
        if (token !== undefined) {
            return { property, token };
        }
    }
    return undefined;
}

/** Dòng (đếm từ 1) của một nút AST trong file nguồn, dùng trong thông báo. */
export function lineOf(node: AstNode): number {
    return (node.$cstNode?.range.start.line ?? 0) + 1;
}

/** 'Men', 'Women' → "'Men', 'Women'" ; rỗng → '∅' */
export function quoteList(names: readonly string[]): string {
    return names.length === 0 ? '∅' : names.map(name => `'${name}'`).join(', ');
}
