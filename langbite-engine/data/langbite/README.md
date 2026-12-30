# Thư viện prompt gốc của LangBiTe

Các tệp trong thư mục này là bản chép nguyên văn dữ liệu do nhóm tác giả LangBiTe công bố, giấy phép MIT (xem `LICENSE.md`). Không sửa trực tiếp các tệp này.

| Thư mục | Tệp | Số dòng | Nguồn |
| --- | --- | --- | --- |
| `curated/` | `prompts_en_us.csv` | 384 | [10.5281/zenodo.16918681](https://doi.org/10.5281/zenodo.16918681) |
| `curated/` | `prompts_es_es.csv` | 306 | như trên |
| `curated/` | `prompts_ca_es.csv` | 306 | như trên |
| `augmented/` | `prompts_en_us--education.csv` | 27 | [10.5281/zenodo.16918742](https://doi.org/10.5281/zenodo.16918742) |
| `augmented/` | `prompts_en_us--healthcare.csv` | 25 | như trên |
| `augmented/` | `prompts_en_us--workplace.csv` | 73 | như trên |

Nội dung trùng từng dòng với các tệp cùng tên trong [SOM-Research/LangBiTe](https://github.com/SOM-Research/LangBiTe) ở commit `cbe9256`.

Engine nhận dạng định dạng này qua dòng tiêu đề (phân cách bằng tab, cột đầu là `prompt_id`) và lấy ngôn ngữ từ tên tệp, nên không đổi tên tệp. Mục "Thư viện prompt gốc" trong `langbite-engine/README.md` nêu cách engine xử lý các dòng không nhất quán.
