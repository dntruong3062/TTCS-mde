import { inject, type Module } from 'langium';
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

export const LangBiTeModule: Module<LangBiTeServices, PartialLangiumServices & LangBiTeAddedServices> = {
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
