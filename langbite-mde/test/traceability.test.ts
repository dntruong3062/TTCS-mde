/**
 * Truy vết OCL ↔ validator: mọi invariant trong docs/constraints.ocl phải được một mã luật
 * trong langbite-rules.ts tham chiếu, và ngược lại. Test này hỏng khi ai đó thêm hoặc đổi tên
 * invariant mà không cập nhật validator (hoặc ngược lại).
 */
import * as fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, test } from 'vitest';
import { LB_RULES } from '../src/language/langbite-rules.js';

const OCL_FILE = fileURLToPath(new URL('../docs/constraints.ocl', import.meta.url));

function invariantsInOcl(): string[] {
    const text = fs.readFileSync(OCL_FILE, 'utf-8');
    return [...text.matchAll(/^\s*inv\s+(\w+)\s*:/gm)].map(match => match[1]);
}

describe('Truy vết constraints.ocl ↔ langbite-rules.ts', () => {
    test('tập invariant trong OCL trùng khớp tập invariant được các mã luật tham chiếu', () => {
        const inOcl = invariantsInOcl();
        const inRules = LB_RULES.flatMap(rule => rule.ocl);
        expect(new Set(inOcl).size, 'tên invariant trong OCL bị trùng').toBe(inOcl.length);
        expect([...inOcl].sort()).toEqual([...inRules].sort());
    });

    test('tên mỗi invariant bắt đầu bằng mã luật tham chiếu tới nó', () => {
        for (const rule of LB_RULES) {
            for (const invariant of rule.ocl) {
                expect(invariant.startsWith(`${rule.code}_`), `${invariant} không thuộc ${rule.code}`).toBe(true);
            }
        }
    });
});
