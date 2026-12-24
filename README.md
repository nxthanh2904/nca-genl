# Ôn tập NVIDIA NCA-GENL

Bộ tài liệu tiếng Việt giúp bạn học về **AI tạo sinh và mô hình ngôn ngữ lớn (LLM)** để ôn chứng chỉ **NVIDIA Certified Associate – Generative AI and LLMs (NCA-GENL)**.

Phù hợp với lập trình viên và người học AI muốn hiểu khái niệm qua giải thích, bảng so sánh, sơ đồ và ví dụ code.

## Bắt đầu học

1. Đọc các module bên dưới theo thứ tự để xây dựng nền tảng; nếu đã có kiến thức, chọn chủ đề cần ôn.
2. Làm câu hỏi trong [Cẩm nang ôn thi](./docs/exams/NCA_GENL_Exam_Guide_and_Tips.md), ghi lại lỗi sai và đọc lại phần chưa hiểu.
3. Mở [index.html](./index.html) bằng trình duyệt để học và thi thử tương tác. Cần Internet để tải thư viện và font hiển thị.

Khi sao chép hoặc chia sẻ trang học, giữ `index.html` cùng thư mục `assets/` và `docs/` để tải được giao diện, dữ liệu và các file đề luyện tập.

## Cấu trúc thư mục

```text
NCA-GENL/
├── README.md                 # Tổng quan và danh mục tài liệu
├── AGENTS.md                 # Hướng dẫn bảo trì repository
├── index.html                # Mở trang học trực tiếp
├── docs/
│   ├── modules/              # 13 module: 11 module nền tảng + 2 module thực hành bổ sung
│   ├── exams/                # Cẩm nang, đề 01–12 và references/ (câu hỏi tham khảo)
│   └── reviews/              # Lịch sử rà soát tài liệu
├── assets/
│   ├── css/                  # Giao diện trang học
│   ├── images/               # Hình SVG minh họa lưu trong repo
│   └── js/                   # Logic, dữ liệu nhúng và bản dịch lời giải
└── scripts/                  # Script đồng bộ dữ liệu
```

### Bảo trì trang học

- `index.html`: khung HTML và liên kết thư viện.
- `assets/css/styles.css`: giao diện, theme và responsive.
- `assets/js/docs-data.js`: nội dung Markdown và metadata tài liệu trong `DOCS_DATA`.
- `assets/js/quiz-data.js`: flashcard và dữ liệu các bộ Practice Exam 01–12.
- `assets/js/practice-translations.js`: giải thích tiếng Việt cho các bộ Practice Exam.
- `assets/js/reference-data.js`: ngân hàng 50 câu tham khảo song ngữ và bản dịch tiếng Anh của 30 câu tham khảo luyện nhanh.
- `assets/js/app.js`: render tài liệu, sơ đồ tư duy, điều hướng, tìm kiếm, tiến độ và thi thử.

Sau khi sửa Markdown, chạy script từ thư mục repository để đồng bộ nội dung vào trang học; script giữ nguyên metadata và thứ tự tài liệu:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ./scripts/sync-docs.ps1
```

Kiểm tra đồng bộ mà không ghi file:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ./scripts/sync-docs.ps1 -Check
```

Trang vẫn mở trực tiếp bằng trình duyệt, không cần build hoặc máy chủ web.

## Tài liệu

| Module | Nội dung chính |
| :--- | :--- |
| [01 · Hạ tầng AI](./docs/modules/Module_01_AI_Infrastructure.md) | CPU, GPU, bộ nhớ và hệ thống tính toán AI |
| [02 · Nền tảng AI/ML](./docs/modules/Module_02_AIML_Fundamentals.md) | Các cách học máy, thuật toán và khái niệm cơ bản |
| [03 · Generative AI và LLM](./docs/modules/Module_03_Generative_AI_and_LLM.md) | Mô hình tạo sinh và quá trình phát triển LLM |
| [04 · Kiến trúc Transformer](./docs/modules/Module_04_Transformer_Architecture.md) | Token, attention và cách mô hình sinh văn bản |
| [05 · Chọn và đánh giá mô hình](./docs/modules/Module_05_Model_Selection.md) | Chọn mô hình phù hợp, đọc benchmark và chỉ số đánh giá |
| [06 · Tùy biến mô hình](./docs/modules/Module_06_Model_Customization.md) | Viết prompt, RAG, fine-tuning và tích hợp Python |
| [07 · Huấn luyện và triển khai](./docs/modules/Module_07_Model_Training_and_Lifecycle.md) | Xử lý dữ liệu, huấn luyện, tối ưu và giám sát mô hình |
| [08 · Hệ sinh thái NVIDIA](./docs/modules/Module_08_NVIDIA_Ecosystem.md) | Phần cứng và công cụ NVIDIA cho phát triển AI |
| [09 · AI có trách nhiệm](./docs/modules/Module_09_Ethical_AI.md) | Sai lệch, bảo mật, quyền riêng tư và độ tin cậy |
| [10 · Kiến thức bổ trợ](./docs/modules/Module_10_Additional_Topics.md) | Cơ chế học sâu, mô hình ảnh và công cụ liên quan |
| [11 · Thực nghiệm và trực quan hóa](./docs/modules/Module_11_Experiment_Design_and_Data_Visualization.md) | Thiết kế thí nghiệm, đọc biểu đồ và tránh rò rỉ dữ liệu |
| [12 · Python cho AI và dữ liệu](./docs/modules/Module_12_Python_for_AI_and_Data_Science.md) | NumPy shape, Pandas, Pipeline, PyTorch autograd, DataLoader và tích hợp |
| [13 · Thiết kế và chẩn đoán hệ thống AI](./docs/modules/Module_13_AI_System_Design_and_Troubleshooting.md) | Tình huống GPU, RAG, latency, OOM, drift và rollout/rollback |

Module 12–13 là tài liệu thực hành bổ sung của repository, không phải phân chia module chính thức của NVIDIA. Các module đã được bổ sung ví dụ tính tay, tình huống và 17 hình minh họa SVG cục bộ. Xem [kết quả đối chiếu gap analysis ngày 2026-12-07](./docs/reviews/NCA_GENL_GAP_ANALYSIS_RESOLUTION.md) để biết phần đã có, phần bổ sung và giới hạn rà soát.

Đợt rà soát tiếp theo bổ sung ví dụ ngay trong phần lý thuyết cũ; xem [báo cáo theo từng chương](./docs/reviews/NCA_GENL_CHAPTER_CLARITY_REVIEW.md).

**Luyện thi:** [Cẩm nang ôn thi và mẹo làm bài](./docs/exams/NCA_GENL_Exam_Guide_and_Tips.md) gồm chiến thuật và bảng tra cứu nhanh. Bộ 30 + 50 câu cũ được tách thành **câu hỏi tham khảo**. Ngân hàng luyện tập chính gồm các đề 01–05 và 08–12.

| Đề luyện tập | Thời gian thi thử trên trang | File dữ liệu |
| :--- | :--- | :--- |
| [Practice Exam 01 · 50 câu](./docs/exams/nca-genl-practice-01.md) | 60 phút | [JSON](./docs/exams/nca-genl-practice-01.json) |
| [Practice Exam 02 · 25 câu](./docs/exams/nca-genl-practice-02.md) | 30 phút | [JSON](./docs/exams/nca-genl-practice-02.json) |
| [Practice Exam 03 · 25 câu](./docs/exams/nca-genl-practice-03.md) | 30 phút | [JSON](./docs/exams/nca-genl-practice-03.json) |
| [Practice Exam 04 · 25 câu song ngữ](./docs/exams/nca-genl-practice-04.md) | 30 phút | [JSON](./docs/exams/nca-genl-practice-04.json) |
| [Practice Exam 05 · 40 câu song ngữ](./docs/exams/nca-genl-practice-05.md) | 48 phút | [JSON](./docs/exams/nca-genl-practice-05.json) |
| [Practice Exam 06 · 50 câu tổng hợp từ đề 01–04](./docs/exams/nca-genl-practice-06.md) | 60 phút | [JSON](./docs/exams/nca-genl-practice-06.json) |
| [Practice Exam 07 · 50 câu tổng hợp từ đề 01–04](./docs/exams/nca-genl-practice-07.md) | 60 phút | [JSON](./docs/exams/nca-genl-practice-07.json) |
| [Practice Exam 08 · 55 câu tình huống song ngữ từ transcript video](./docs/exams/nca-genl-practice-08.md) | 60 phút | [JSON](./docs/exams/nca-genl-practice-08.json) |
| [Practice Exam 09 · 55 câu song ngữ về AI trong y tế và khoa học sự sống](./docs/exams/nca-genl-practice-09.md) | 60 phút | [JSON](./docs/exams/nca-genl-practice-09.json) |
| [Practice Exam 10 · 50 câu song ngữ, gồm 10 câu nhiều đáp án](./docs/exams/nca-genl-practice-10.md) | 60 phút | [JSON](./docs/exams/nca-genl-practice-10.json) |
| [Practice Exam 11 · 50 câu song ngữ, gồm 10 câu nhiều đáp án](./docs/exams/nca-genl-practice-11.md) | 60 phút | [JSON](./docs/exams/nca-genl-practice-11.json) |
| [Practice Exam 12 · 55 câu song ngữ về AI trong báo chí và xuất bản](./docs/exams/nca-genl-practice-12.md) | 60 phút | [JSON](./docs/exams/nca-genl-practice-12.json) |

Đề 06–07 dùng tiếng Anh, ẩn đáp án đến khi nộp bài trên trang; lời giải có tiếng Anh và tiếng Việt. Mỗi đề có **15 câu Core ML/AI, 7 câu Data Analysis, 11 câu Experimentation, 12 câu Software Development và 5 câu Trustworthy AI**, tương ứng tỷ trọng **30% / 14% / 22% / 24% / 10%** trên [trang chứng chỉ NVIDIA](https://www.nvidia.com/en-us/learn/certification/generative-ai-llm-associate/) (đối chiếu 2026-12-02; NVIDIA công bố 50–60 câu trắc nghiệm trong 1 giờ). Đây là đề luyện tập độc lập; mốc tự luyện 70% và cách chấm không đại diện cho quy tắc chấm thi NVIDIA.

Hai đề tổng hợp không dùng chung ID câu nguồn; chúng có thể cùng kiểm tra một khái niệm. Mỗi câu lưu `sourceId`, `sourceExam` và `sourceFile` để truy ngược về đề 01–04. Các câu tổng hợp không được cộng lại vào ngân hàng chung để tránh lặp câu nguồn.

Đề 08 giữ thứ tự 55 câu của bản chép lời [video Practice Exam 1](https://www.youtube.com/watch?v=009gsmDn99U), chuẩn hóa tên công cụ và hiệu chỉnh giả định/lời giải. Câu hỏi, lựa chọn và lời giải có đủ EN/VI; dùng nút dịch trên từng câu để đổi ngôn ngữ. Mỗi câu có mốc video đối chiếu; số câu theo 5 miền là **16 / 8 / 12 / 13 / 6**, xấp xỉ tỷ trọng chính thức. Mốc **39/55** chỉ là mục tiêu tự luyện. Mở trang và chọn **Practice Exam 08** để làm bài; đáp án ẩn đến khi nộp.

Đề 09 bóc tách 55 câu của video Practice Exam 2 — Core Concept Learning, loại nội dung giao diện YouTube và gợi ý không liên quan. Có đủ câu hỏi, lựa chọn, lời giải EN/VI và nút dịch từng câu như đề 08; phân bố 5 miền **16 / 8 / 12 / 13 / 6**, thời gian **60 phút**. Tình huống y tế chỉ minh họa kiến thức AI; xem nguồn và hiệu chỉnh trong [đề 09](./docs/exams/nca-genl-practice-09.md).

Đề 10 lấy từ JSON v2, gồm **40 câu một đáp án** và **10 câu nhiều đáp án**. Số câu theo 5 miền lần lượt là **15 / 7 / 11 / 12 / 5**. Mở trang học tập và chọn **Practice Exam 10** để thi thử hoặc chọn đề 10 trong bộ lọc của ngân hàng để luyện từng câu.

Đề 11 lấy từ JSON do người dùng cung cấp, gồm **40 câu một đáp án** và **10 câu nhiều đáp án**. Số câu theo 5 miền lần lượt là **15 / 7 / 11 / 12 / 5**. Mở trang học tập và chọn **Practice Exam 11** để thi thử hoặc chọn đề 11 trong bộ lọc của ngân hàng để luyện từng câu.

Đề 12 biên soạn từ bản chép lời **Practice Exam 7** của Core Concept Learning. Đề có **55 câu một đáp án**, phân bố theo 5 miền **16 / 8 / 12 / 13 / 6**. Mỗi câu có mốc video và lời giải Anh–Việt. Chọn **Practice Exam 12** để thi thử trong 60 phút hoặc lọc theo đề 12 trong ngân hàng để luyện từng câu.

**Câu hỏi tham khảo bổ sung** (mục riêng trên trang, không dùng để tạo đề 06–07):

- [30 câu tham khảo luyện nhanh](./docs/exams/references/nca-genl-reference-30.md).
- [50 câu tham khảo Blueprint và lời giải](./docs/exams/references/nca-genl-reference-50.md).

## Thông tin và nguồn tham khảo

- [Trang chứng chỉ chính thức của NVIDIA](https://www.nvidia.com/en-us/learn/certification/generative-ai-llm-associate/): xem yêu cầu, nội dung và thông tin kỳ thi trước khi đăng ký.
- Các module có nguồn tham khảo kỹ thuật để đọc sâu hơn; tài liệu gồm cả nội dung ôn thi và kiến thức mở rộng.
- [Lịch sử rà soát tài liệu](./docs/reviews/NCA_GENL_REPOSITORY_REVIEW.md): các điểm đã kiểm tra và chỉnh sửa.
