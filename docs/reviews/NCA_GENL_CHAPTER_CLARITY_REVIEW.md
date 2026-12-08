# Rà soát độ rõ ràng của từng chương — 2026-12-07

## Phạm vi

Đây là vòng rà soát tiếp theo sau [đợt bổ sung gap analysis](./NCA_GENL_GAP_ANALYSIS_RESOLUTION.md), tập trung vào **phần lý thuyết đã có**. Đã rà các nhóm nội dung nền tảng của Module 01–11 và kiểm tra lại ví dụ ở Module 12–13 để tránh giải thích khó hiểu, khẳng định thiếu điều kiện hoặc minh họa không khớp.

Không thay toàn bộ chương hoặc thêm framework. Giữ các sơ đồ/đề luyện tập có sẵn; sửa và bổ sung tại mục liên quan. Đây là rà soát có mục tiêu, không chứng nhận mọi câu chữ, thông số sản phẩm và đáp án trong repo đã được kiểm toán.

## Kết quả theo chương

| Chương | Phần được đối chiếu | Điều chỉnh / ví dụ bổ sung |
| :--- | :--- | :--- |
| [01 — Infrastructure](../modules/Module_01_AI_Infrastructure.md) | CPU/GPU, warp, Tensor Cores, dtype, memory budget, parallelism | Bỏ mô tả CPU chỉ SISD và MMA luôn một chu kỳ, bỏ speedup cố định. Phân biệt TF32 compute/storage và NF4/INT4; sửa GB/GiB và bảng dtype đứt. Thêm hình DP/TP/PP, ví dụ gradient hai GPU. |
| [02 — AI/ML](../modules/Module_02_AIML_Fundamentals.md) | Nhánh học máy, thuật toán, algorithm/model/inference | Cùng dữ liệu khách hàng đặt bốn bài toán; thêm self-supervised/semi-supervised, metric phù hợp. Làm rõ model không tự thích ứng khi inference. |
| [03 — GenAI/LLM](../modules/Module_03_Generative_AI_and_LLM.md) | Foundation model, scaling, pretraining/SFT/alignment và biểu diễn ngôn ngữ | Sửa định nghĩa FM không bắt buộc ngưỡng tỷ tham số hoặc chỉ dữ liệu không nhãn. Điều kiện hóa Chinchilla/emergence và ngân sách train. Thêm target shift/teacher forcing/causal mask với chuỗi token nhỏ. |
| [04 — Transformer](../modules/Module_04_Transformer_Architecture.md) | Token IDs/embedding, position, attention/FFN và normalization | ID trong sơ đồ ghi rõ giả định, RoPE ở Q/K. RMSNorm không trừ mean, FFN không phải nơi duy nhất chứa tri thức. Thêm embedding table, theo shape, LayerNorm vs RMSNorm với [1,3], pre-norm vs post-norm. |
| [05 — Evaluation](../modules/Module_05_Model_Selection.md) | Chọn model, SLM/LLM, open weights/API, confusion matrix | Bỏ latency/throughput/chi phí cố định từ số tham số. Thêm hình confusion matrix cùng bộ 100 giao dịch đã có; chi phí FN/FP theo threshold, macro/micro/weighted metrics. |
| [06 — Customization](../modules/Module_06_Model_Customization.md) | Prompting, RAG hai pha, chunking/retriever/reranker | Điều kiện hóa hallucination của RAG; phân biệt DB với FAISS/cuVS libraries. Thêm hình chunk mất điều kiện, query mã hợp đồng, hạn chế reranker và gộp score hybrid. |
| [07 — Lifecycle](../modules/Module_07_Model_Training_and_Lifecycle.md) | EDA, missing data, scaling, NLP preprocessing, train/deploy | Không mặc định dropna ít dòng là không chệch hoặc luôn xóa “not”; nhắc StandardScaler nhạy outliers. Thêm hình artifact theo vòng đời, baseline ticket và ví dụ quantization có sai số. |
| [08 — NVIDIA](../modules/Module_08_NVIDIA_Ecosystem.md) | RAPIDS, TensorRT engine, batching, paged cache, ONNX | Điều kiện hóa drop-in, speedup và fragmentation; engine compatibility có chế độ được hỗ trợ. Thêm bảng artifact và ví dụ dynamic-shape batch 1–8 không tự nhận batch 16. |
| [09 — Responsible AI](../modules/Module_09_Ethical_AI.md) | Guardrails, embedding filter, XAI và quyền truy cập | Thêm hình ranh giới authentication/ACL/context/tools/output và request hợp lệ bị chặn nhầm. XAI không tự chứng nhận tuân thủ; SHAP không mặc định là phần trăm hay luôn chính xác. |
| [10 — Deep learning/NLP](../modules/Module_10_Additional_Topics.md) | Norm, diffusion, VAE/CFG, CNN, NER/summarization | Sửa ảnh latent 1024²/512² và giới hạn nén; không bảo đảm ảnh luôn đúng prompt. Thêm convolution 3×3/kernel 2×2 và pooling. NER chỉ xuất entity spans, không tự suy intent/chuẩn hóa ngày/tạo lịch. |
| [11 — Experiment/Data](../modules/Module_11_Experiment_Design_and_Data_Visualization.md) | Thống kê, missingness, biểu đồ và chia tập | Sửa sơ đồ râu boxplot khác min/max. Thêm bộ chín số với Q1/median/Q3/fences/whiskers/outlier; nhắc sample size và missing indicator không tự giải quyết MNAR. |
| [12 — Python](../modules/Module_12_Python_for_AI_and_Data_Science.md) | NumPy broadcasting và ví dụ pipeline/tensor | Thêm bảng phép trừ (2,1) với (2,) tạo (2,2), MSE sai/đúng và assert shape; giữ ví dụ scikit-learn/PyTorch đã đủ cụ thể. |
| [13 — Troubleshooting](../modules/Module_13_AI_System_Design_and_Troubleshooting.md) | Đo, giả thuyết, thử nghiệm và vận hành | Thêm phiếu chẩn đoán có baseline, một thay đổi, metrics và evidence; phân biệt hỗ trợ giả thuyết với chứng minh nguyên nhân duy nhất. |

Các thuật toán/công cụ nâng cao vẫn là kiến thức mở rộng theo điều kiện nêu tại chương, không suy ra là yêu cầu thi chính thức.

## Hình minh họa mới

Chín SVG do repository biên soạn, có title/description và alt text; số liệu giả định được gắn nhãn. Không dùng ảnh bên ngoài hoặc thêm dependency.

| Hình | Nội dung |
| :--- | :--- |
| [parallelism-basics.svg](../../assets/images/parallelism-basics.svg) | Chia dữ liệu, tensor hoặc tầng giữa GPU |
| [learning-tasks.svg](../../assets/images/learning-tasks.svg) | Phân loại/hồi quy/phân cụm/RL |
| [training-inference.svg](../../assets/images/training-inference.svg) | Target dịch một vị trí và autoregressive inference |
| [confusion-matrix.svg](../../assets/images/confusion-matrix.svg) | Trục, positive class, TP/FN/FP/TN |
| [rag-chunking.svg](../../assets/images/rag-chunking.svg) | Quyền lợi phải đi cùng điều kiện |
| [ml-lifecycle.svg](../../assets/images/ml-lifecycle.svg) | Artifacts và feedback qua vòng đời |
| [security-boundaries.svg](../../assets/images/security-boundaries.svg) | Các ranh giới bảo vệ ứng dụng RAG |
| [convolution-worked.svg](../../assets/images/convolution-worked.svg) | Tính convolution và pooling bằng tay |
| [boxplot-worked.svg](../../assets/images/boxplot-worked.svg) | Fences, whiskers, median và outlier |

Tổng hai đợt có **17 SVG**. Các hình có liên kết xem kích thước gốc để đọc trên màn hình nhỏ; không thêm ảnh cho mọi đoạn nếu bảng/ví dụ ngắn đã rõ.

## Đồng bộ với trang học

- Markdown vẫn là nguồn; đồng bộ bằng scripts/sync-docs.ps1.
- Bộ tính VRAM trước đó chia bytes KV cho $2^{30}$ nhưng cộng với weights tính GB thập phân. Đổi KV về $10^9$ bytes/GB để cùng đơn vị trước khi cộng.
- Calculator dùng giả định KV BF16 2 bytes/phần tử, ghi rõ trong breakdown; không tự suy KV precision từ precision weights.
- Phần gợi ý dung lượng không còn khẳng định “chạy vừa” chỉ từ tổng VRAM, hoặc coi mọi MIG profile có cùng dung lượng.
- Không thay ngân hàng đề hoặc metadata tài liệu. Ví dụ mới có phép tính/đáp án tại chỗ để tự đối chiếu.

## Nguồn và giới hạn

Đối chiếu nguồn tại các mục đã sửa: tài liệu CUDA/PyTorch, TensorRT support/engine compatibility, scikit-learn, Hugging Face, Sentence Transformers, Matplotlib, NeMo Guardrails và bài báo Foundation Models/Chinchilla/QLoRA/emergence. Thông tin sản phẩm cần đọc đúng phiên bản khi triển khai.

Không chạy huấn luyện, benchmark GPU hoặc cài ML stack. Những con số minh họa không phải kết quả đo NVIDIA. Không đánh giá lại toàn bộ đáp án đề thi hoặc toàn bộ liên kết ngoài; các phát biểu cũ chưa nằm trong phạm vi đối chiếu này vẫn cần review theo nhu cầu.

## Kiểm tra đã thực hiện

- Đồng bộ Markdown và chạy -Check; git diff --check đạt.
- Kiểm tra code fence và 142 liên kết tương đối trong 17 tài liệu Markdown được kiểm tra; parse XML của 17 SVG và kiểm tra title/description.
- Edge mở index.html trực tiếp: 13 module hiển thị, 17 ảnh decode được, 62 Mermaid blocks trong các module parse được, không phát hiện phần tử KaTeX báo lỗi.
- Quan sát ảnh chụp desktop và gallery chín hình mới; xem box plot trong giao diện 390 px, ảnh co trong vùng đọc và có liên kết kích thước gốc.
- Kiểm tra tìm kiếm “Teacher forcing”, đổi/khôi phục theme và lưu/khôi phục trạng thái hoàn thành bài.
- Kiểm tra KV với 8B model minh họa, BF16 cache: (B=1,S=4096,Hkv=8) → 0.54 GB; (8,8192,8) → 8.59 GB; (8,8192,32) → 34.36 GB. Đổi weight precision xuống 4-bit vẫn giữ giả định BF16 cache.
- Tính lại ví dụ convolution, gradient trung bình, normalization, quantization, broadcasting/MSE và quartiles; không chạy các đoạn Python/ML.

## Vòng tiếp theo: kiểm chứng kỹ thuật và câu hỏi — 2026-12-07

Theo yêu cầu tiếp tục rà soát tính đúng đắn, vòng này ưu tiên kiểm tra giả định và các chỗ lý thuyết/lời giải tự mâu thuẫn. Không thêm hình hoặc mở rộng danh sách chủ đề.

| ID | Phát hiện | Sửa tại nguồn và nội dung liên quan |
| :--- | :--- | :--- |
| R3-01 | Mini quiz Chinchilla vừa cố định compute vừa yêu cầu tăng đôi N và D | Module 03: đổi câu hỏi và lời giải theo $C\approx6ND$, tăng đôi cả hai cần khoảng 4C; không giữ ngân sách cũ. |
| R3-02 | Full self-attention bị gọi invariant thay vì equivariant | Module 04 mục 3.2 và mini quiz: $f(PX)=Pf(X)$, nêu điều kiện không position/mask; pooling mới có thể tạo invariant. |
| R3-03 | Beam search bị diễn đạt như cộng xác suất và bảo đảm chuỗi tối ưu | Module 04: sequence score thường dùng tổng log-probability/length penalty, tìm hữu hạn nên không bảo đảm global optimum. |
| R3-04 | Ẩn dụ attention đại từ bị trình bày như trọng số thực đo | Module 04: ghi rõ minh họa ngữ nghĩa, không suy head/layer cụ thể luôn có attention cực đại tương ứng. |
| R3-05 | KV/GQA có speedup cố định và giữ nguyên chất lượng | Module 04: điều kiện hóa cache, tỷ lệ dung lượng theo KV heads, chất lượng phải đo. FlashAttention exact/IO-aware không biến dense attention thành tuyến tính. |
| R3-06 | Công thức chọn model cộng đại lượng khác đơn vị; TTFT bị đồng nhất prefill | Module 05: khung định tính/ràng buộc; TTFT gồm các pha theo mốc đo, token không phải chữ; decode không luôn đọc mọi MoE weight. |
| R3-07 | Mất cân bằng được mô tả như tự làm ROC-AUC tăng | Module 05/11: giữ phân phối score theo lớp thì ROC/AUC không tự đổi theo prevalence. Thêm công thức precision và ví dụ 44.7% vs 7.4%. |
| R3-08 | LayerNorm bị mô tả như biến dữ liệu thành Gaussian và ép vào [-3,3] | Module 10: normalization/epsilon/affine không có các bảo đảm đó; điều kiện hóa cách giải thích internal covariate shift. |
| R3-09 | Reproducibility đặt PYTHONHASHSEED sau khi process đã chạy; warn_only=True dễ bị hiểu là nghiêm ngặt | Module 11: bỏ gán hash seed trong hàm, ghi phải cấu hình trước Python; dùng warn_only=False và nêu giới hạn/backend. |
| R3-10 | PPL bị diễn giải như số token đồng xác suất tại từng bước | Module 07: effective branching factor chỉ là trực giác trung bình; cùng tokenizer, loss mask, context/stride; không áp trực tiếp cho masked LM. |
| R3-11 | Generative/contextual embeddings bị gắn bảo đảm nguyên bản hoặc giải hết đa nghĩa | Module 03: mẫu có thể trùng train; biểu diễn theo context hỗ trợ phân biệt nghĩa, không giải mọi mơ hồ. |
| R3-12 | “Thi thật không trừ điểm câu sai” không có xác nhận trong nguồn chính thức đã kiểm tra | Cẩm nang và mindmap tổng quan: bỏ bảo đảm, dẫn FAQ pass/fail; không suy quy tắc thi thật từ đề tự luyện. |
| R3-13 | GENL-P03-009 hỏi cập nhật weights nhưng đáp án/lời giải nói gradient | Sửa stem thành tính gradient bằng chain rule; giữ đáp án D, đồng bộ MD/JSON/quiz-data và VI. |
| R3-14 | GENL-P03-012 hỏi “reliable” quá rộng, nhiều phương pháp có thể hữu ích | Nêu rõ mẫu độc lập, luân phiên held-out folds, mỗi mẫu validation một lần và giữ tỷ lệ lớp; giữ đáp án B. |
| R3-15 | GENL-P03-014 có bốn lựa chọn đều có thể đem ra A/B test; lời giải thừa nhận mơ hồ | Viết lại giả định randomized users, metric/analysis định trước; A/B là so sánh biến thể và ước lượng tác động, C/D là bảo đảm sai. Giữ key A,B. |
| R3-16 | GENL-P02-024 có đáp án đúng Precision@10 nhưng topic ghi Context precision | Chỉ đổi topic thành Retrieval precision tại đề 02, bản sao GENL-P07-029 và dữ liệu/Markdown liên quan. Không đổi đáp án D. |
| R3-17 | GENL-P03-006 hỏi tính xác thực nội dung sinh nhưng chọn data lineage | Đổi stem sang ghi nguồn gốc/lịch sử biến đổi dataset; lineage hỗ trợ truy vết, không tự chứng minh nội dung sinh là thật. Giữ B và đồng bộ EN/VI. |
| R3-18 | GENL-P03-013 gán giảm latency/nén trực tiếp cho ONNX | Nêu rõ export model được hỗ trợ và runtime tối ưu tương thích; B là khả năng giảm latency cần đo, D là trao đổi biểu diễn chuẩn; không bảo đảm tăng tốc/nén chỉ từ serialization. Giữ B,D. |

**Nguồn đối chiếu:** [Chinchilla](https://arxiv.org/abs/2203.15556), [Set Transformer](https://arxiv.org/abs/1810.00825), [generation strategies](https://huggingface.co/docs/transformers/generation_strategies), [GQA](https://arxiv.org/abs/2305.13245), [FlashAttention](https://arxiv.org/abs/2205.14135), [scikit-learn metrics](https://scikit-learn.org/stable/modules/model_evaluation.html), [NVIDIA LLM benchmarking](https://developer.nvidia.com/blog/llm-benchmarking-fundamental-concepts/), [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html), [Python hash seed](https://docs.python.org/3/using/cmdline.html#envvar-PYTHONHASHSEED), [LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html), [normalization/optimization](https://arxiv.org/abs/1805.11604), [PPL](https://huggingface.co/docs/transformers/perplexity), [Ragas Context Precision](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/), [NVIDIA Certification FAQ](https://www.nvidia.com/en-us/learn/certification/).

**Kiểm tra của vòng này:**

- Đối chiếu snapshot trước/sau của 265 records trong đề 01–07: giữ ID, thứ tự, số câu và answer keys. Chỉ 7 records đổi: 5 câu nguồn trong đề 03 (06/09/12/13/14) và 2 records đổi topic retrieval precision ở đề 02/07.
- So sánh cả 7 mảng PRACTICE_DATA với JSON nguồn sau quy đổi tên trường VI có sẵn (question_vi/text_vi/explanation_vi ↔ camelCase); không coi khác tên trường phục vụ UI là sai nội dung.
- Trình duyệt đọc được các câu đã sửa và bản dịch, dữ liệu khớp JSON. Các chương 03/04/05/07/10/11 và cẩm nang không phát hiện phần tử lỗi KaTeX hoặc lỗi parse Mermaid.
- Tính số bằng JavaScript: kiểm tra equivariance trên attention 2×2, compute tăng 4 lần, precision theo prevalence và PPL mẫu. Đây là kiểm tra toán nhỏ, không phải benchmark hay huấn luyện.

Nguồn bổ sung cho hai câu cuối: [ONNX concepts](https://onnx.ai/onnx/intro/concepts.html), [ONNX Runtime graph optimizations](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html), [Microsoft — data lineage](https://learn.microsoft.com/en-us/purview/data-gov-classic-lineage-user-guide).

Việc giữ nguyên 258 records còn lại là **kiểm tra thay đổi và đồng bộ**, không chứng minh 258 câu đó đã được kiểm toán kiến thức. Các đợt trước vẫn được giữ làm lịch sử; nội dung vòng này thay thế kết luận cũ tại những mục được sửa.
