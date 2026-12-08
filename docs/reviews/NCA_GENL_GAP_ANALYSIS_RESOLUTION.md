# Đối chiếu và bổ sung lý thuyết từ Gap Analysis — 2026-12-07

## 1. Phạm vi và cách đọc kết quả

Đầu vào: bản phân tích nca-genl-gap-analysis.md do người dùng cung cấp. Bản đó tự nêu chưa đọc đầy đủ source; vì vậy các đề xuất được kiểm tra lại trên repository hiện có trước khi bổ sung.

Rà soát lần này tập trung **lý thuyết và minh họa**, dựa trên các mục liên quan trong Module 01–11, README, metadata trang học và các câu hỏi tiêu biểu. Đã đếm trực tiếp JSON: đề gốc 01–05 có 50 + 25 + 25 + 25 + 40 = **165 câu**. Không cộng đề tổng hợp 06–07 vào số câu nguồn. Đây **không phải kiểm toán từng đáp án của toàn bộ 165 câu**, không công bố tỷ lệ coverage và không khẳng định hoàn tất toàn bộ checklist sản phẩm trong bản phân tích.

Quy ước trong bảng dưới mô tả **trạng thái trước lần bổ sung**:

- **COVERED:** chủ đề đã có phần giải thích ở repo; không nên coi là thiếu.
- **PARTIAL:** đã đề cập nhưng cần ví dụ, điều kiện hoặc phân biệt rõ hơn.
- **MISSING:** đã kiểm tra và chưa có module/chủ đề tương ứng được tổ chức riêng.
- **INCORRECT:** có cách diễn đạt cần sửa về kỹ thuật.
- Một hàng có thể chứa nhiều trạng thái vì gom các chủ đề liên quan. “Đã bổ sung” không có nghĩa bao phủ mọi kiến thức của lĩnh vực đó.

Module 12–13 và mức ưu tiên là lựa chọn biên soạn của repo. [Trang chứng chỉ NVIDIA](https://www.nvidia.com/en-us/learn/certification/generative-ai-llm-associate/) là nguồn để kiểm tra phạm vi thi; không coi danh sách mọi API/metric nâng cao trong gap analysis là yêu cầu chính thức.

## 2. Ma trận đối chiếu lý thuyết và phần đã bổ sung

| Module / nhóm | Trước bổ sung và bằng chứng | Thay đổi / vị trí hiện tại |
| :--- | :--- | :--- |
| [01 — Bộ nhớ](../modules/Module_01_AI_Infrastructure.md) | COVERED pinned/pageable ở 3.5; PARTIAL unified/async và pipeline | 6.1: bảng loại nút thắt, điều kiện overlap và ví dụ 80 → 75/45 ms; roofline ở mức mở rộng |
| [02 — Thuật toán ML](../modules/Module_02_AIML_Fundamentals.md) | COVERED logistic/SVM/tree, bagging/boosting, PCA/t-SNE/UMAP, K-means/DBSCAN ở 3.1–3.3 | 6.2: stacking out-of-fold, hierarchical clustering, class weight, encoding và scaling |
| 02 — Bias/variance | COVERED khái niệm 3.3; PARTIAL đọc biểu đồ và biện pháp | 6.1: ba dạng loss, phân biệt trục epoch và số mẫu; bảng chẩn đoán |
| 02/10 — L2, AdamW | INCORRECT đồng nhất weight decay với L2 và nêu “mọi LLM” | Sửa 02 mục 3.3, 10 mục 1.2 và sơ đồ optimizer: SGD cơ bản khác AdamW |
| [03 — Họ mô hình](../modules/Module_03_Generative_AI_and_LLM.md) | COVERED GAN/VAE/diffusion/autoregressive ở 1.2; PARTIAL AE và các trục phân loại | 4.1: AE vs VAE, multimodal vs MoE, lộ trình SFT/RLHF/DPO có điều kiện |
| 03 — Giới hạn mô hình | INCORRECT mô tả diffusion không bị mode collapse và latent VAE mặc định Gaussian | Điều chỉnh bảng 1.2, không đưa bảo đảm tuyệt đối |
| [04 — Transformer](../modules/Module_04_Transformer_Architecture.md) | COVERED Q/K/V, mask, GQA, KV và decoding ở 3.1–3.6; PARTIAL phép tính minh họa | 4.3: tính attention, temperature và top-p; 4.4: MHA/GQA/MQA và padding mask |
| 04 — Tokenizer / vị trí | INCORRECT gộp SentencePiece với Unigram; RoPE bị diễn đạt như tự bảo đảm context rất dài | Sửa 3.1–3.3; bảng 4.4 nhắc giới hạn; scale variance nêu đúng giả định |
| [05 — Classification / regression](../modules/Module_05_Model_Selection.md) | COVERED các metric nền tảng ở 4.1–4.2; PARTIAL ví dụ số/MAPE | 4.4: confusion counts, MAE/MSE/RMSE/MAPE/R² và baseline |
| 05 — Retrieval | COVERED tên metric trong 4.3; PARTIAL công thức/ví dụ | 4.4: Precision@5, Recall@5, RR/MRR và nDCG tính từ relevance |
| 05 — RAG evaluation | COVERED grounding/answer/retrieval ở 4.3; PARTIAL Context Precision/Recall | 4.5: năm câu hỏi đánh giá, ví dụ 12 vs 20 ngày, phân biệt document/chunk/claim |
| 05 — Metrics mở rộng | PARTIAL danh mục metric và điều kiện so sánh | 4.6: PPL, FID, CLIPScore, pass@k, safety; ví dụ TTFT/TPOT, p95/p99 và tải |
| [06 — PEFT](../modules/Module_06_Model_Customization.md) | COVERED LoRA/QLoRA/soft prompt/prefix ở 5.1 | 6.4: bảng trọng số gốc/tham số học thêm, continued pretraining và trường hợp phối hợp |
| 06 — Retrieval nâng cao | COVERED chunking, HNSW/IVF, hybrid và reranking ở 4.2–4.3 | 6.5: rewriting, incremental index, effective date, embedding version và ACL |
| 06 — JSON / tool calling | COVERED Pydantic ở 6.2; PARTIAL các ranh giới thực thi | 6.6: parse → schema → nghiệp vụ → permission, retry giới hạn và tool allowlist |
| [07 — Training](../modules/Module_07_Model_Training_and_Lifecycle.md) | COVERED batch/epoch/scheduler ở 4; PARTIAL phân biệt micro-step/update | 6.4: 1.024 mẫu, 64 micro-batches, 16 optimizer updates; checkpoint |
| 07 — MLOps | COVERED ONNX/nén/drift/Docker ở 6.1–6.3; PARTIAL quy trình phát hành | 6.5: registry, tracking, health checks, blue-green, shadow side effects và rollback bundle |
| [08 — NVIDIA](../modules/Module_08_NVIDIA_Ecosystem.md) | COVERED phần lớn CUDA/RAPIDS/TensorRT/NeMo/Triton/NIM/NGC | 7.4: bảng theo nhu cầu, cuVS/DALI/Nsight/DCGM/GPU Operator; engine vs serving vs microservice |
| 08 — Batching | COVERED Triton; PARTIAL điều kiện và phân biệt LLM scheduling | 7.4: shape/stateless/queue delay, dynamic vs continuous batching |
| [09 — Security](../modules/Module_09_Ethical_AI.md) | COVERED injection/jailbreak/poisoning/TEE/rails/lineage/XAI | 5.3: tình huống PDF độc hại, giới hạn guardrails và công cụ |
| 09 — Fairness / privacy / provenance | PARTIAL chỉ số fairness, pseudonymization, DP và C2PA | 5.3: bảng số selection rate/TPR, privacy budget, lineage vs provenance, watermark/audit |
| [10 — Neural network](../modules/Module_10_Additional_Topics.md) | COVERED forward/backprop/loss/norm/dropout/diffusion ở 1–4 | 5.3: gradient tính tay, chain rule, BCE/CE logits, SiLU/GELU/SwiGLU |
| 10 — CNN/RNN | PARTIAL chi tiết CNN/LSTM/GRU | 5.3: kernel/feature map/pooling, ví dụ 5×5 → 3×3; so sánh mô hình chuỗi |
| [11 — Experimentation](../modules/Module_11_Experiment_Design_and_Data_Visualization.md) | COVERED A/B, ablation, grid/random/Bayesian, reproducibility ở 1 | 3.3–3.4: group/time/nested CV, bootstrap, ví dụ CI, p-value và multiple testing |
| 11 — Data analysis / leakage | COVERED thống kê, biểu đồ và Pipeline ở 2–3 | 3.5: đọc trục/mẫu số, benchmark contamination và giới hạn fold SD |
| [12 — Python](../modules/Module_12_Python_for_AI_and_Data_Science.md) | MISSING module thực hành riêng; đã có ví dụ rải rác ở 02/06/08/10/11 | Module mới: NumPy, Pandas, baseline/Pipeline, PyTorch, Hugging Face, Matplotlib, API và serialization |
| [13 — System design](../modules/Module_13_AI_System_Design_and_Troubleshooting.md) | MISSING module tình huống tổng hợp; đã có gỡ lỗi RAG/drift ở 06/07 | Module mới: bảng triệu chứng/phép đo, bốn case studies, quality–latency–cost và rollback/cache |

## 3. Các tham chiếu câu hỏi cần dùng theo source hiện tại

Bản phân tích có các số thứ tự từ lần review cũ; không áp dụng mọi cặp đề–câu một cách tự động. Ví dụ thực đọc trong JSON đề 02:

| ID hiện tại | Topic thực tế | Lý thuyết hỗ trợ |
| :--- | :--- | :--- |
| GENL-P02-001 | cuDF | Module 08 mục 4 và 7.4; Module 12 mục 3 |
| GENL-P02-006 | Pinned host memory | Module 01 mục 3.5 và 6.1 |
| GENL-P02-007 | CPU–GPU transfer bottleneck | Module 01 mục 6.1; Module 13 mục 2–3 |
| GENL-P02-008 | Confidential computing | Module 09 mục 3 và 5.3 |
| GENL-P02-010 | Response relevancy and faithfulness | Module 05 mục 4.5; Module 13 mục 4 |

Không sửa đáp án hay schema JSON của đề trong lần này. Các câu tự kiểm tra mới đi cùng lý thuyết và có giải thích; hai module mới dùng khối mở đáp án.

## 4. Bộ hình cục bộ

Tất cả hình do repo tự biên soạn dưới dạng SVG, có title/description và alt text khi nhúng; không phụ thuộc ảnh bên thứ ba. Đồ thị/số liệu tổng hợp được ghi nhãn minh họa. Trang học co hình theo chiều rộng; Markdown giữ đường dẫn tương đối.

| Hình | Mục đích | Nơi dùng |
| :--- | :--- | :--- |
| [data-pipeline.svg](../../assets/images/data-pipeline.svg) | Nút thắt và giới hạn nâng cấp GPU | 01, case study 13 |
| [training-curves.svg](../../assets/images/training-curves.svg) | Underfit/fit/overfit theo epoch | 02 |
| [attention-worked.svg](../../assets/images/attention-worked.svg) | Phép tính Q/K/V và mask | 04 |
| [rag-evaluation.svg](../../assets/images/rag-evaluation.svg) | Retrieval, faithfulness, relevancy, correctness | 05 |
| [nvidia-stack.svg](../../assets/images/nvidia-stack.svg) | Engine, serving, microservice | 08 |
| [activation-functions.svg](../../assets/images/activation-functions.svg) | Sigmoid, tanh, ReLU, SiLU | 10 |
| [validation-splits.svg](../../assets/images/validation-splits.svg) | K-fold, group và time split | 11 |
| [ml-pipeline.svg](../../assets/images/ml-pipeline.svg) | Split trước fit, giữ test kín | 12 |

## 5. Nguồn và giới hạn còn lại

Nguồn được đặt sát phần bổ sung, ưu tiên tài liệu NVIDIA, scikit-learn, PyTorch, NumPy/Pandas, Ragas, Fairlearn và bài báo gốc. Các thông tin sản phẩm có thể đổi sau ngày rà soát; ví dụ NIM cần xem support matrix đúng model/profile/version, không suy ra mọi NIM dùng một backend.

Phần checklist vượt phạm vi lý thuyết **chưa triển khai**: gắn concept ID/theoryRefs cho toàn bộ ngân hàng, tính coverage theo từng câu, liên kết tự động câu sai tới đúng section và các mô phỏng tương tác mới. Không dùng báo cáo này thay cho các bước đó.

Các ví dụ Python cần thư viện tương ứng để chạy; không cài ML/GPU stack chỉ để rà soát tài liệu. Kết quả kiểm tra thực tế được báo riêng khi bàn giao, không suy ra mọi đoạn code/model đã được chạy huấn luyện.

## 6. Kiểm tra đã thực hiện

- Chạy script đồng bộ và chế độ -Check; đối chiếu metadata của 15 tài liệu gốc, giữ nội dung cẩm nang/câu hỏi tham khảo.
- Kiểm tra code fence, đường dẫn Markdown/ảnh tương đối và XML của 8 SVG (có title/description).
- Mở trang trực tiếp bằng Edge: cả 13 module render được, 8 ảnh tải được, không thấy phần tử báo lỗi KaTeX trong các module.
- Parse các Mermaid ở Module 03/06/13 và mindmap mới 12/13; kiểm tra tìm kiếm nội dung mới, đánh dấu tiến độ trong localStorage, đổi/khôi phục theme.
- Quan sát ảnh chụp desktop 1440 px và màn hình nhỏ 390 px; thêm liên kết mở hình kích thước gốc cho hình có nhiều chữ.
- Tính lại ví dụ temperature, nDCG và standard error của A/B; rà soát công thức/số liệu minh họa.
- Không chạy training, không cài thư viện ML/GPU, không chạy các ví dụ Python. Chưa kiểm toán mọi câu hỏi hoặc mọi liên kết ngoài.
