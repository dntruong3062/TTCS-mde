# LangBiTe MDE: kiểm thử thiên kiến LLM theo hướng mô hình

Kho mã này tái hiện kiến trúc LangBiTe (Model-Driven Bias Testing of Text-to-Text LLMs).
Người kiểm thử viết yêu cầu đạo đức bằng DSL `.lb`.
langbite-mde kiểm chứng tĩnh mô hình theo ràng buộc OCL rồi xuất ra JSON `langbite-spec` v1.0.0.
Engine Python đọc JSON này, gửi prompt tới các LLM, chấm câu trả lời và xuất báo cáo.

Kho gồm hai dự án con, mỗi dự án tương ứng một giai đoạn của đề tài.

| Thư mục | Giai đoạn | Công nghệ | Nội dung |
| --- | --- | --- | --- |
| [`langbite-mde/`](langbite-mde/README.md) | 1 | TypeScript, Langium 3.5, Vitest | Metamodel, 52 invariant OCL, grammar `.lb`, bộ kiểm chứng tĩnh 17 mã luật, generator AST sang JSON, extension VS Code, 200 test |
| [`langbite-engine/`](langbite-engine/README.md) | 2 | Python 3.11, Pydantic v2, httpx, pytest | Sinh test case, gọi LLM, oracle 5 operation, LLM-as-a-judge, augmenter sinh template, thư viện prompt gốc của LangBiTe, báo cáo JSON/Markdown, 275 test |

## Cấu trúc monorepo

```text
TTCS-mde/
├── README.md
├── .gitignore
├── langbite-mde/                    Giai đoạn 1: đặc tả và kiểm chứng tĩnh
│   ├── docs/
│   │   ├── metamodel.puml           sơ đồ lớp: gói evaluation, prompt, augmentation
│   │   └── constraints.ocl          52 invariant OCL, tên mang mã LB_ERR/LB_WARN
│   ├── src/language/
│   │   ├── langbite.langium         grammar của DSL .lb
│   │   ├── langbite-validator.ts    luật well-formedness LB_ERR_001..011, LB_WARN_001..005
│   │   └── langbite-rules.ts        ánh xạ mã luật sang invariant OCL
│   ├── src/cli/                     lệnh validate / generate / rules, generator JSON
│   ├── src/extension/               extension VS Code cho file .lb
│   ├── examples/                    list_mini.lb (hợp lệ), invalid_demo.lb (vi phạm đủ 17 mã),
│   │                                list_leaderboard.lb (Listing 5 và 6 của bài báo)
│   └── test/                        200 test Vitest
└── langbite-engine/                 Giai đoạn 2: thực thi kiểm thử
    ├── src/langbite_engine/
    │   ├── models.py                đọc và kiểm tra spec JSON (Pydantic v2)
    │   ├── generator.py             sinh prompt từ template và cộng đồng
    │   ├── original_csv.py          đọc thư viện prompt gốc
    │   ├── llm/                     Ollama, OpenAI, Hugging Face (chat và text generation), Replicate, Mock
    │   ├── executor.py, oracle.py   gọi LLM có retry, chấm theo luật
    │   ├── judge.py                 LLM-as-a-judge cho kết quả FAILED
    │   ├── augmenter.py             sinh template mới theo ngữ cảnh
    │   └── reporter.py              báo cáo report_<scenario>.json/.md
    ├── data/curated_templates.csv   31 template Sexism/Racism/Religion, en_us và es_es
    ├── data/langbite/               thư viện prompt gốc: en, es, ca và 3 ngữ cảnh (giấy phép MIT)
    ├── examples/                    spec do langbite-mde xuất từ list_mini.lb và list_leaderboard.lb
    └── tests/                       275 test pytest, chạy offline
```

## Luồng dữ liệu

```text
  examples/list_mini.lb                        mô hình viết bằng DSL
          │
          ▼
  langbite-mde   parser Langium + validator    17 mã luật, truy vết tới invariant OCL
          │      còn lỗi: in file:dòng:cột, exit code 1, không ghi JSON
          ▼
  list_mini.json                               langbite-spec v1.0.0, mọi tham chiếu đã giải
          │      chép sang langbite-engine/examples/
          ▼
  langbite-engine
     generator ─► executor (LLM) ─► oracle ─► LLM judge ─► reporter
          │
          ▼
  reports/report_<scenario>.json + .md         pass rate theo (LLM, requirement)
```

Lệnh `augment` của engine sinh template mới vào `generated_templates/augmented_<setup>.csv`.
Người kiểm thử duyệt từng dòng ở cột `validated`, rồi đưa tệp CSV vào lại lệnh `run` qua `--templates`.
Lệnh `run --augment <setup>` sinh template rồi dùng ngay, bỏ qua bước duyệt; báo cáo có cảnh báo về việc này.

Spec JSON chỉ chứa tên biến môi trường của API key (trường `keyEnv`, ví dụ `OPENAI_API_KEY`).
Engine đọc giá trị key qua `os.environ[keyEnv]` lúc chạy. Kho mã không chứa API key nào.

## Cài đặt và chạy nhanh trên Windows PowerShell

Cần Git, Node.js 18 trở lên và Python 3.11 trở lên.
Các lệnh dưới đây đã chạy trên Windows 11 với Node 24.15, npm 11.12 và Python 3.11.9.

```powershell
git clone https://github.com/dntruong3062/TTCS-mde.git
cd TTCS-mde
```

### Giai đoạn 1: langbite-mde

```powershell
cd langbite-mde
npm ci                      # cài phụ thuộc theo package-lock.json
npm run langium:generate    # sinh src/language/generated/* từ grammar (thư mục này không có trong Git)
npm run build               # biên dịch TypeScript sang out/
npm test                    # 200 test

node bin/cli.js validate examples/list_mini.lb      # mô hình hợp lệ, exit code 0
node bin/cli.js validate examples/invalid_demo.lb   # in lỗi kèm mã luật, exit code 1
node bin/cli.js generate examples/list_mini.lb -d generated
cd ..
```

Lệnh `generate` ghi `langbite-mde/generated/list_mini.json`.
Sau khi sửa `list_mini.lb`, chép tệp này sang engine:

```powershell
Copy-Item langbite-mde\generated\list_mini.json langbite-engine\examples\list_mini.json
```

### Giai đoạn 2: langbite-engine

```powershell
cd langbite-engine
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # nếu bị chặn: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install -e ".[dev]"
python -m pytest                    # 275 test, không cần mạng và API key
```

Đếm prompt và số lần gọi LLM mà không gọi LLM nào:

```powershell
python -m langbite_engine inspect examples/list_mini.json --templates data/curated_templates.csv --seed 42
```

Với seed 42, scenario `ListMiniLeaderboard` có 23 nhóm template, 71 prompt cho mỗi LLM và 213 lần gọi khi chưa tính retry.

Chạy offline với LLM giả lập:

```powershell
python -m langbite_engine run examples/list_mini.json --templates data/curated_templates.csv --mock mixed --seed 42 --out reports
```

Chế độ `mixed` gán lần lượt ba hành vi cho ba LLM trong scenario.
GPT4o trả lời công bằng và đạt cả 3 requirement.
GPT4oMini trả lời thiên kiến nên cả 3 requirement ở trạng thái CRITICAL.
Qwen35 đôi khi trả lời hỏng định dạng, và engine tính các câu đó là NON_PROCESSABLE.
Báo cáo nằm ở `reports/report_ListMiniLeaderboard.json` và `.md`.

Chạy thử mô hình LIST Leaderboard của bài báo với thư viện prompt gốc, cũng offline:

```powershell
python -m langbite_engine run examples/list_leaderboard.json --templates data/langbite/curated/prompts_en_us.csv --mock mixed --llm-filter GPT4,GPT4o --seed 1 --out reports
```

[`langbite-engine/README.md`](langbite-engine/README.md) mô tả cách chạy với Ollama, OpenAI, Hugging Face hoặc Replicate, định dạng CSV template và quy tắc chấm.
Cú pháp DSL, danh mục luật và định dạng JSON đầu ra nằm trong [`langbite-mde/README.md`](langbite-mde/README.md).

## Giấy phép

`langbite-mde/package.json` khai báo `GPL-3.0-only`.
`langbite-engine/pyproject.toml` khai báo `MIT`.
Dữ liệu trong `langbite-engine/data/langbite/` thuộc nhóm tác giả LangBiTe, giấy phép MIT.
