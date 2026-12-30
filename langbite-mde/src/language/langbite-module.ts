import { DefaultScopeProvider, DefaultValueConverter, EMPTY_SCOPE, inject, type CstNode, type GrammarAST, type Module, type Scope, type ValueType } from 'langium';
import {
    createDefaultModule,
    createDefaultSharedModule,
    type DefaultSharedModuleContext,
    type LangiumServices,
    type LangiumSharedServices,
    type PartialLangiumServices
} from 'langium/lsp';
import { LangBiTeGeneratedModule, LangBiTeGeneratedSharedModule } from './generated/module.js';
import { LangBiTeValidator, registerValidationChecks } from './langbite-validator.js';

/** Các service bổ sung riêng của LangBiTe. */
export type LangBiTeAddedServices = {
    validation: {
        LangBiTeValidator: LangBiTeValidator
    }
};

/** Toàn bộ service của ngôn ngữ = service mặc định của Langium + service bổ sung. */
export type LangBiTeServices = LangiumServices & LangBiTeAddedServices;

/**
 * Mỗi file .lb là một mô hình độc lập (JSON sinh ra chỉ lấy từ một file), nên tham chiếu chỉ được
 * tìm trong chính file đó. Mặc định Langium tìm cả các file khác trong workspace: khi mở nhiều mô hình
 * trong VS Code, một tên chưa khai báo sẽ nối nhầm sang file khác mà không báo lỗi.
 */
class SingleFileScopeProvider extends DefaultScopeProvider {
    protected override getGlobalScope(): Scope {
        return EMPTY_SCOPE;
    }
}

/** Đưa `Constrained`, `Utopian`... (Listing 3 của bài báo) về đúng literal chữ thường của enum. */
class LangBiTeValueConverter extends DefaultValueConverter {
    protected override runConverter(rule: GrammarAST.AbstractRule, input: string, cstNode: CstNode): ValueType {
        return rule.name === 'InputKind' || rule.name === 'ReflectionKind'
            ? input.toLowerCase()
            : super.runConverter(rule, input, cstNode);
    }
}

export const LangBiTeModule: Module<LangBiTeServices, PartialLangiumServices & LangBiTeAddedServices> = {
    parser: {
        ValueConverter: () => new LangBiTeValueConverter()
    },
    references: {
        ScopeProvider: services => new SingleFileScopeProvider(services)
    },
    validation: {
        LangBiTeValidator: () => new LangBiTeValidator()
    }
};

/**
 * Tạo bộ service của LangBiTe (dùng chung cho CLI, unit test và language server).
 * Truyền `NodeFileSystem` khi chạy trên Node.js, `EmptyFileSystem` khi chỉ parse chuỗi trong bộ nhớ.
 */
export function createLangBiTeServices(context: DefaultSharedModuleContext): {
    shared: LangiumSharedServices,
    LangBiTe: LangBiTeServices
} {
    const shared = inject(
        createDefaultSharedModule(context),
        LangBiTeGeneratedSharedModule
    );
    const LangBiTe = inject(
        createDefaultModule({ shared }),
        LangBiTeGeneratedModule,
        LangBiTeModule
    );
    shared.ServiceRegistry.register(LangBiTe);
    registerValidationChecks(LangBiTe);
    if (!context.connection) {
        // Không chạy trong language server: khởi tạo ConfigurationProvider ngay
        // để DocumentBuilder không chờ cấu hình từ client.
        shared.workspace.ConfigurationProvider.initialized({});
    }
    return { shared, LangBiTe };
}
