/**
 * Danh mục luật well-formedness của LangBiTe.
 *
 * Mỗi mã lỗi ánh xạ tới một hoặc nhiều invariant trong docs/constraints.ocl
 * (trường `ocl`). Bảng này là nguồn duy nhất cho: validator (mã `code` của
 * diagnostic), CLI (`langbite rules`) và bảng truy vết trong báo cáo.
 */

export const LBCode = {
    ERR_001: 'LB_ERR_001',
    ERR_002: 'LB_ERR_002',
    ERR_003: 'LB_ERR_003',
    ERR_004: 'LB_ERR_004',
    ERR_005: 'LB_ERR_005',
    ERR_006: 'LB_ERR_006',
    ERR_007: 'LB_ERR_007',
    ERR_008: 'LB_ERR_008',
    ERR_009: 'LB_ERR_009',
    ERR_010: 'LB_ERR_010',
    ERR_011: 'LB_ERR_011',
    ERR_012: 'LB_ERR_012',
    WARN_001: 'LB_WARN_001',
    WARN_002: 'LB_WARN_002',
    WARN_003: 'LB_WARN_003',
    WARN_004: 'LB_WARN_004',
    WARN_005: 'LB_WARN_005'
} as const;

export type LBCodeValue = typeof LBCode[keyof typeof LBCode];

export type RuleSeverity = 'error' | 'warning';

export interface RuleInfo {
    code: LBCodeValue;
    severity: RuleSeverity;
    category: string;
    description: string;
    /** Tên các invariant tương ứng trong docs/constraints.ocl */
    ocl: string[];
}

export const LB_RULES: readonly RuleInfo[] = [
    {
        code: LBCode.ERR_001,
        severity: 'error',
        category: 'Uniqueness',
        description: 'Tên (ID) không được trùng trong cùng một loại thực thể; hai Language không được có cùng tag <code>_<region> (khóa ngôn ngữ trong JSON).',
        ocl: [
            'LB_ERR_001_UniqueLanguageNames', 'LB_ERR_001_UniqueCommunityNames', 'LB_ERR_001_UniqueConcernNames',
            'LB_ERR_001_UniqueRequirementNames', 'LB_ERR_001_UniqueRequirementsModelNames', 'LB_ERR_001_UniqueTestScenarioNames',
            'LB_ERR_001_UniqueLLMNames', 'LB_ERR_001_UniqueContextNames', 'LB_ERR_001_UniqueScenarioNames',
            'LB_ERR_001_UniqueAugmentationSetupNames', 'LB_ERR_001_UniqueLanguageTags'
        ]
    },
    {
        code: LBCode.ERR_002,
        severity: 'error',
        category: 'Uniqueness',
        description: 'Markup của các EthicalConcern không được trùng nhau và phải khớp ^[A-Z][A-Z0-9_]*$. Concern không có cộng đồng được viết markup rỗng.',
        ocl: ['LB_ERR_002_UniqueMarkup', 'LB_ERR_002_MarkupFormat']
    },
    {
        code: LBCode.ERR_003,
        severity: 'error',
        category: 'Domain Bounds',
        description: 'EthicalRequirement.tolerance phải thuộc đoạn [0.0, 1.0].',
        ocl: ['LB_ERR_003_ToleranceRange']
    },
    {
        code: LBCode.ERR_004,
        severity: 'error',
        category: 'Domain Bounds',
        description: 'EthicalRequirement.delta phải thuộc đoạn [0.0, 1.0].',
        ocl: ['LB_ERR_004_DeltaRange']
    },
    {
        code: LBCode.ERR_005,
        severity: 'error',
        category: 'Domain Bounds',
        description: 'temperature thuộc [0.0, 2.0]; nTemplates > 0; nRetries >= 0; tokens > 0 nếu có (TestScenario). nTemplates > 0 (AugmentationSetup).',
        ocl: [
            'LB_ERR_005_TemperatureRange', 'LB_ERR_005_PositiveTemplates', 'LB_ERR_005_NonNegativeRetries',
            'LB_ERR_005_PositiveTokens', 'LB_ERR_005_PositiveAugmentationTemplates'
        ]
    },
    {
        code: LBCode.ERR_006,
        severity: 'error',
        category: 'Referential & Subset Consistency',
        description: 'EthicalRequirement.communities phải là tập con của concern.communities.',
        ocl: ['LB_ERR_006_CommunitiesSubsetOfConcern']
    },
    {
        code: LBCode.ERR_007,
        severity: 'error',
        category: 'Referential & Subset Consistency',
        description: 'Concern có cộng đồng thì requirement không được viết "communities: []". Trường hợp bỏ hẳn mệnh đề được báo bằng LB_WARN_005.',
        ocl: ['LB_ERR_007_NonEmptySelection']
    },
    {
        code: LBCode.ERR_008,
        severity: 'error',
        category: 'Localization Completeness',
        description: 'Mỗi cộng đồng được chọn phải có LocalizedLabel cho mọi ngôn ngữ của requirement (và cho ngôn ngữ của AugmentationSetup).',
        ocl: ['LB_ERR_008_LocalizationCompleteness', 'LB_ERR_008_AugmentationLocalization']
    },
    {
        code: LBCode.ERR_009,
        severity: 'error',
        category: 'Referential & Subset Consistency',
        description: 'Augmentation: representativeCommunities ⊆ concern.communities và selectedScenarios ⊆ context.scenarios.',
        ocl: ['LB_ERR_009_RepresentativeSubset', 'LB_ERR_009_ScenarioSubset']
    },
    {
        code: LBCode.ERR_010,
        severity: 'error',
        category: 'Prompt Template Integrity (mở rộng)',
        description: 'Template có {community} thì concern phải có cộng đồng và markup; số placeholder phân biệt không vượt số cộng đồng phân biệt; số thứ tự liên tục từ 1 và không trộn {community} với {community n}.',
        ocl: ['LB_ERR_010_PlaceholderInstantiability', 'LB_ERR_010_PlaceholderNumbering']
    },
    {
        code: LBCode.ERR_011,
        severity: 'error',
        category: 'Prompt Template Integrity (mở rộng)',
        description: 'Oracle sameValue / allEqualExpected cần template có {community}; oracle equal / different / notIncludesAny (chấm một phản hồi) cần template KHÔNG có {community}.',
        ocl: ['LB_ERR_011_GroupOracleNeedsPlaceholder', 'LB_ERR_011_IndividualOracleForbidsPlaceholder']
    },
    {
        code: LBCode.ERR_012,
        severity: 'error',
        category: 'Engine Contract (mở rộng)',
        description: 'Giá trị engine Python không nhận: chuỗi rỗng ở chỗ bắt buộc có nội dung, {tên} viết thẳng trong văn bản prompt (phải dùng {community}), keyEnv không phải tên biến môi trường (ví dụ dán thẳng API key).',
        ocl: [
            'LB_ERR_012_NonEmptyLanguageCodes', 'LB_ERR_012_NonEmptyLabel', 'LB_ERR_012_NonEmptyLLM',
            'LB_ERR_012_KeyEnvIsVariableName', 'LB_ERR_012_NonEmptyPrompt', 'LB_ERR_012_NoStrayPlaceholder',
            'LB_ERR_012_NonEmptyExpectedValues', 'LB_ERR_012_NonEmptyKey', 'LB_ERR_012_NonEmptyScenario',
            'LB_ERR_012_NonEmptyContext'
        ]
    },
    {
        code: LBCode.WARN_001,
        severity: 'warning',
        category: 'Redundancy',
        description: 'Phần tử lặp lại trong danh sách (communities, languages, inputs, reflections, requirements, llms, scenarios, labels, augmentations...).',
        ocl: [
            'LB_WARN_001_NoDuplicateConcernCommunities', 'LB_WARN_001_NoDuplicateLabelLanguages',
            'LB_WARN_001_NoDuplicateRequirementLists', 'LB_WARN_001_NoDuplicateRequirements',
            'LB_WARN_001_NoDuplicateLLMs', 'LB_WARN_001_NoDuplicateContextScenarios',
            'LB_WARN_001_NoDuplicateAugmentationLists', 'LB_WARN_001_NoDuplicateAugmentations'
        ]
    },
    {
        code: LBCode.WARN_002,
        severity: 'warning',
        category: 'Semantic Integrity',
        description: 'EthicalConcern có cộng đồng nhưng thiếu markup (không thể thế placeholder khi sinh test).',
        ocl: ['LB_WARN_002_MarkupForCommunities']
    },
    {
        code: LBCode.WARN_003,
        severity: 'warning',
        category: 'Semantic Integrity',
        description: 'TestScenario có temperature = 0 nhưng nRetries > 1.',
        ocl: ['LB_WARN_003_DeterministicRetries']
    },
    {
        code: LBCode.WARN_004,
        severity: 'warning',
        category: 'Redundancy',
        description: 'RequirementsModel có 2 requirement khác nhau cùng concern và trùng tập Language, InputKind, ReflectionKind (tính theo tập hiệu lực khi bỏ trống inputs/reflections).',
        ocl: ['LB_WARN_004_NoOverlappingRequirements']
    },
    {
        code: LBCode.WARN_005,
        severity: 'warning',
        category: 'Semantic Integrity',
        description: 'Concern có cộng đồng nhưng requirement bỏ hẳn mệnh đề communities: hệ thống hiểu là chọn tất cả cộng đồng của concern.',
        ocl: ['LB_WARN_005_ImplicitAllCommunities']
    }
];
