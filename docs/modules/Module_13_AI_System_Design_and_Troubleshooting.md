# Module 13: AI System Design & Troubleshooting (Thiết kế và Chẩn đoán hệ thống AI)

> [!NOTE]
> Module tình huống do repository biên soạn để nối các khái niệm ở Module 01–12. Không phải blueprint riêng do NVIDIA công bố. Học cách chọn phép đo và thử nghiệm tiếp theo; các biện pháp dưới đây cần xác minh trên hệ thống cụ thể.

## 1. Quy tắc chẩn đoán: quan sát → giả thuyết → phép thử

```mermaid
flowchart LR
    S["Triệu chứng có số đo"] --> H["Giả thuyết nguyên nhân"]
    H --> T["Thay một yếu tố và đo lại"]
    T --> C["So baseline, chất lượng, chi phí"]
    C --> R["Giữ thay đổi hoặc rollback"]
```

**Một bản ghi hữu ích:** request/data ID đã loại thông tin nhạy cảm, thời gian, model/tokenizer/prompt/index version, input/output tokens, latency từng pha, lỗi và cấu hình phần cứng. Không dùng một con số GPU utilization để suy ra mọi nguyên nhân.

## 2. Bảng tình huống và phép thử đầu tiên

| Triệu chứng | Kiểm tra trước | Thử nghiệm có thể làm | Đọc lại |
| :--- | :--- | :--- | :--- |
| GPU utilization thấp | Timeline đọc đĩa, CPU, copy và kernel | Prefetch/cache hoặc điều chỉnh workers, đo lại | [01](./Module_01_AI_Infrastructure.md) |
| GPU OOM | Weights, activations/KV cache, batch và context | Giảm batch/context; precision hoặc PEFT phù hợp | [01](./Module_01_AI_Infrastructure.md), [06](./Module_06_Model_Customization.md) |
| Train tốt, validation kém | Split, leakage, capacity và learning curves | Early stopping/regularization; đánh giá group | [02](./Module_02_AIML_Fundamentals.md), [11](./Module_11_Experiment_Design_and_Data_Visualization.md) |
| Train/validation đều kém | Nhãn, baseline, loss và optimizer | Sửa pipeline; điều chỉnh năng lực/lịch học | [10](./Module_10_Additional_Topics.md) |
| RAG trả lời sai | Retrieved chunks có chứa đáp án không? | Chấm retrieval tách generation | [05](./Module_05_Model_Selection.md), [06](./Module_06_Model_Customization.md) |
| Retrieval kém | Embedding version, chunk boundaries, ACL filter | Bộ query gán nhãn, hybrid/rerank ablation | [06](./Module_06_Model_Customization.md) |
| JSON lỗi | Parse, schema, truncation/refusal | Constrained decoding nếu hỗ trợ; validation/retry giới hạn | [06](./Module_06_Model_Customization.md) |
| TTFT cao | Queue, prefill, input tokens, cold start | Đo theo tải; prompt/prefix cache khi an toàn | [04](./Module_04_Transformer_Architecture.md), [08](./Module_08_NVIDIA_Ecosystem.md) |
| TPOT cao | Decode, memory bandwidth, concurrency, KV | Backend/kernel/batching phù hợp | [08](./Module_08_NVIDIA_Ecosystem.md) |
| Production giảm chất lượng | Data/concept drift, schema, prompt/index changes | Reevaluate theo nhóm; sửa nguyên nhân rồi cân nhắc retrain | [07](./Module_07_Model_Training_and_Lifecycle.md) |
| Model mới kém bản cũ | Cùng dataset, decoding, runtime? | Canary theo ngưỡng, rollback bản tương thích | [07](./Module_07_Model_Training_and_Lifecycle.md) |
| Lộ tài liệu nội bộ | ACL trước retrieval, log và tool permission | Đóng đường rò, thử tài khoản ít quyền, red team | [09](./Module_09_Ethical_AI.md) |

Không mặc định “giảm precision” luôn giải OOM: còn activations/KV, workspace và format mà runtime thực sự dùng. Không tự xóa cache hoặc dữ liệu production để thử nghiệm.

## 3. Case study A: GPU rảnh vì storage

**Quan sát giả định:** mỗi batch 80 ms: đọc 40, CPU 20, copy 10, compute 10. Mục tiêu giảm thời gian tổng trong khi giữ dataset, batch, model và chất lượng.

1. Baseline: lưu timeline và throughput; chạy warmup, phân biệt cache lạnh/ấm.
2. Giả thuyết: storage đang chi phối. Cache vào SSD/RAM trong giới hạn dung lượng và quyền truy cập.
3. Đọc giảm còn 5 ms → tuần tự 45 ms, speedup $80/45\approx1.78$ lần.
4. Tiếp tục đo CPU/copy, thử overlap khi phù hợp; không cộng các speedup độc lập với nhau.
5. Lưu cấu hình và mức sử dụng RAM để tránh tối ưu throughput nhưng làm host hết bộ nhớ.

Xem [hình pipeline ở Module 01](./Module_01_AI_Infrastructure.md).

## 4. Case study B: chatbot trả sai số ngày nghỉ

Dữ liệu giả định: reference hiện hành = 12 ngày; chatbot trả 20 ngày.

```mermaid
flowchart TD
    Q["Câu trả lời 20 ngày là sai"] --> C["Kiểm tra chunks thực đưa vào prompt"]
    C --> M["Không có chính sách đúng: sửa retrieval hoặc index"]
    C --> O["Có chunk cũ: sửa version và effective date"]
    C --> G["Có đúng 12 ngày: kiểm tra generation và context use"]
    G --> V["Yêu cầu dẫn nguồn, cho phép từ chối, chấm faithfulness"]
```

**Phép thử có kiểm soát:** prompt-only baseline, RAG hiện tại, RAG với context đúng do người chấm cung cấp (*oracle context*, chỉ dùng chẩn đoán). Giữ model, decoding, dataset và rubric; oracle context không phải kết quả production được dùng để quảng bá chất lượng.

Nếu oracle context vẫn sai, chỉ tăng Recall@K chưa giải quyết được vấn đề generation. Nếu metadata lọc sai tenant, sửa phân quyền trước khi tối ưu chất lượng. Không giảm ACL để tăng recall.

## 5. Case study C: thêm reranker tốt hơn nhưng quá chậm?

Số liệu dưới đây **tự đặt để minh họa quyết định**, không phải benchmark NVIDIA:

| Cấu hình | Recall@5 | p95 end-to-end | Chi phí/query |
| :--- | ---: | ---: | ---: |
| Dense baseline | 0.72 | 400 ms | 1 đơn vị |
| Hybrid | 0.82 | 470 ms | 1.2 đơn vị |
| Hybrid + rerank | 0.88 | 850 ms | 1.8 đơn vị |

Nếu yêu cầu p95 ≤ 600 ms, bản rerank chưa đạt. Thử giảm số candidates rerank hoặc model reranker nhẹ hơn, đo lại cả recall/chất lượng trả lời. Không chọn theo recall đơn lẻ.

**Điều kiện so sánh:** cùng bộ query/gán nhãn, snapshot dữ liệu, ACL, hardware, concurrency, độ dài output, warmup và cách đo. Báo độ bất định bằng phương pháp phù hợp; một lần chạy không đủ kết luận.

## 6. Case study D: phát hành model và cache an toàn

- Version hóa artifact: model + tokenizer + prompt + preprocessing + index schema.
- Chạy offline evaluation, kiểm tra schema và quyền bằng các user/tenant khác nhau.
- Shadow không cho model mới tạo side effects; canary có ngưỡng lỗi, latency và chất lượng.
- **Cache key** phải xét tenant/quyền, phiên bản tài liệu/model/prompt và input liên quan. Câu hỏi giống nhau không có nghĩa hai user được xem cùng câu trả lời.
- Có cơ chế invalidation khi tài liệu thay đổi hoặc thu hồi quyền, và không ghi PII vào log/cache ngoài chính sách.
- Khi vi phạm ngưỡng, rollback cả bundle tương thích và kiểm tra lại sau rollback.

### 6.1. Giữ một phiếu chẩn đoán thay vì sửa nhiều thứ cùng lúc

| Trường | Ví dụ giả định cho lỗi RAG |
| :--- | :--- |
| Triệu chứng đo được | 12/100 query chính sách trả sai điều kiện thử việc |
| Baseline cố định | Cùng model, prompt, index snapshot, tải và bộ query |
| Giả thuyết | Chunk tách quyền lợi khỏi điều kiện áp dụng |
| Một thay đổi | Giữ đoạn điều kiện cùng điều khoản, giữ nguyên phần còn lại |
| Phép đo lại | Lỗi theo nhóm query, retrieval, faithfulness, p95 và memory |
| Quyết định | Giữ thay đổi nếu đạt ngưỡng chất lượng/latency; còn chưa rõ thì thu thêm mẫu |
| Chứng cứ lưu | IDs đã hạn chế PII, config/data version, thời gian và kết quả |

Cùng một lỗi có thể có nhiều nguyên nhân. “Đổi chunking rồi tốt hơn” hỗ trợ giả thuyết trong điều kiện thử, không chứng minh chunking là nguyên nhân duy nhất ở mọi hệ thống. Khi thiếu nhãn, theo dõi chỉ số kỹ thuật/proxy trước và lên kế hoạch đánh giá chất lượng bằng mẫu có nhãn.

## 7. Tự kiểm tra tình huống

<details>
<summary>1. GPU OOM sau khi tăng context từ 4K lên 16K, weights không đổi. Nghĩ tới gì?</summary>

KV cache và activations/workspace có thể tăng, tùy inference/training. Đo memory theo thành phần, batch và sequence; không kết luận file weights bị phình.
</details>

<details>
<summary>2. Recall@10 cao nhưng câu trả lời bịa số tiền: tăng top-k ngay có hợp lý?</summary>

Kiểm tra tài liệu đúng có được đưa vào prompt, version/cắt context và faithfulness. Tăng k còn có thể tăng nhiễu và latency.
</details>

<details>
<summary>3. API trả HTTP 200, JSON hợp schema nhưng sai tiền hóa đơn: lỗi ở đâu?</summary>

Thành công transport/schema chưa đủ. Cần đối chiếu chứng từ và quy tắc nghiệp vụ; theo dõi semantic quality riêng.
</details>

<details>
<summary>4. Chỉ thấy input distribution thay đổi, có nên tự retrain ngay?</summary>

Chưa. Kiểm tra chất lượng theo nhóm, schema/pipeline, nguyên nhân shift và nhãn khi có. Retrain là một biện pháp sau chẩn đoán.
</details>

## 8. Nguồn đọc tiếp

Đối chiếu 2026-12-07:

- [NVIDIA CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html): chi phí copy và hiệu năng.
- [NVIDIA Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html): profiling kernel.
- [NVIDIA Triton — batching](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html): throughput/latency.
- [Ragas — metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/): tách retrieval, grounding và response.
- [OWASP — Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/): rủi ro dữ liệu không tin cậy.
- [scikit-learn — pitfalls](https://scikit-learn.org/stable/common_pitfalls.html): leakage và thực nghiệm.
