# NCA-GENL Practice Exam 10

Đề luyện tập độc lập gồm 50 câu song ngữ Anh–Việt từ tệp `nca-genl-practice-10-v2.json` do người dùng cung cấp. [Tải dữ liệu JSON](./nca-genl-practice-10.json).

## Hướng dẫn làm bài

- Thời gian làm bài trên trang học tập là **60 phút**.
- **40 câu một đáp án** và **10 câu nhiều đáp án**. Với câu nhiều đáp án, chọn đúng toàn bộ phương án theo số lượng được nêu trong câu hỏi để được điểm.
- Mỗi câu đúng được 1 điểm. Mở mục đáp án sau khi hoàn thành bài. Trên trang học tập, nút dịch từng câu chuyển câu hỏi, lựa chọn và lời giải sang tiếng Việt.

| Miền kiến thức | Câu hỏi | Tỷ lệ |
| :--- | ---: | ---: |
| Core Machine Learning and AI Knowledge | 1–15 (15) | 30% |
| Data Analysis | 16–22 (7) | 14% |
| Experimentation | 23–33 (11) | 22% |
| Software Development | 34–45 (12) | 24% |
| Trustworthy AI | 46–50 (5) | 10% |

## Câu hỏi

### 1. A fraud classifier misses most fraud cases despite 99% accuracy. Which metric directly measures the fraction of actual fraud detected?

**VI** · Mô hình phát hiện gian lận bỏ sót phần lớn ca dù accuracy 99%. Chỉ số nào đo tỷ lệ ca gian lận thực tế được phát hiện?

- **A.** MAE — MAE
- **B.** Specificity — Specificity
- **C.** Precision — Precision
- **D.** Recall — Recall

### 2. A linear classifier has unstable large coefficients on correlated features. Which modification directly penalizes squared coefficient magnitude?

**VI** · Bộ phân loại tuyến tính có hệ số lớn thiếu ổn định trên đặc trưng tương quan. Cách nào phạt trực tiếp bình phương độ lớn hệ số?

- **A.** Min-max scaling — Chuẩn hóa min-max
- **B.** Oversampling — Lấy mẫu tăng
- **C.** Early fusion — Hợp nhất sớm
- **D.** L2 regularization — Điều chuẩn L2

### 3. A retailer has no customer labels and wants to discover groups with similar purchase patterns. Which task fits?

**VI** · Nhà bán lẻ chưa có nhãn khách hàng và muốn tìm nhóm có hành vi mua tương tự. Bài toán nào phù hợp?

- **A.** Regression — Hồi quy
- **B.** Clustering — Phân cụm
- **C.** Binary classification — Phân loại nhị phân
- **D.** Supervised fine-tuning — Tinh chỉnh có giám sát

### 4. A rare product name is absent from a tokenizer vocabulary. How can a subword tokenizer commonly represent it?

**VI** · Tên sản phẩm hiếm không có trong từ vựng tokenizer. Tokenizer subword thường biểu diễn nó thế nào?

- **A.** Assign a new trained embedding automatically — Tự gán embedding mới đã huấn luyện
- **B.** Add a trained model layer at runtime — Thêm layer đã huấn luyện lúc chạy
- **C.** Discard the entire sentence — Bỏ cả câu
- **D.** Split it into known smaller units — Chia thành các đơn vị nhỏ đã biết

### 5. Two search queries use different words but express the same intent. Which representation is designed to capture this relationship?

**VI** · Hai truy vấn dùng từ khác nhau nhưng cùng ý định. Biểu diễn nào được thiết kế để nắm bắt quan hệ này?

- **A.** Cryptographic hashes — Hàm băm mật mã
- **B.** Character counts — Số ký tự
- **C.** Semantic embeddings — Embedding ngữ nghĩa
- **D.** Document IDs — ID tài liệu

### 6. During decoder-only training, what prevents a token position from attending to future target tokens?

**VI** · Khi huấn luyện decoder-only, cơ chế nào ngăn vị trí token chú ý đến token mục tiêu tương lai?

- **A.** Layer normalization — Chuẩn hóa layer
- **B.** Dropout alone — Chỉ dropout
- **C.** Causal attention mask — Mặt nạ attention nhân quả
- **D.** Vocabulary pruning — Cắt giảm từ vựng

### 7. Why does a standard transformer need positional information in addition to token embeddings?

**VI** · Vì sao Transformer chuẩn cần thông tin vị trí ngoài embedding token?

- **A.** To distinguish different token orders — Để phân biệt thứ tự token khác nhau
- **B.** To convert every token into a label — Để biến mỗi token thành nhãn
- **C.** To guarantee factual accuracy — Để đảm bảo đúng sự thật
- **D.** To remove the need for training — Để không cần huấn luyện

### 8. Which architecture naturally encodes an input sentence and autoregressively generates its translation using cross-attention?

**VI** · Kiến trúc nào mã hóa câu đầu vào rồi sinh bản dịch tự hồi quy bằng cross-attention?

- **A.** Encoder-decoder transformer — Transformer encoder-decoder
- **B.** Encoder-only classifier — Bộ phân loại encoder-only
- **C.** K-means — K-means
- **D.** PCA — PCA

### 9. Which TWO statements about standard LoRA are correct?

**VI** · Hai nhận định nào về LoRA tiêu chuẩn là đúng?

- **A.** It removes the need for training data — Loại bỏ nhu cầu dữ liệu huấn luyện
- **B.** It requires updating every base weight — Yêu cầu cập nhật mọi trọng số gốc
- **C.** It trains low-rank update matrices — Huấn luyện các ma trận cập nhật hạng thấp
- **D.** It freezes base model weights — Đóng băng trọng số mô hình gốc

### 10. A RAG assistant must answer from frequently updated policies. Which THREE actions help maintain freshness and grounding?

**VI** · Trợ lý RAG phải trả lời theo chính sách thường xuyên cập nhật. Ba hành động nào giúp duy trì tính cập nhật và bám sát nguồn?

- **A.** Require citations to retrieved evidence — Yêu cầu trích dẫn bằng chứng truy xuất
- **B.** Remove superseded document versions — Loại bỏ phiên bản tài liệu hết hiệu lực
- **C.** Increase temperature to maximum — Tăng temperature tối đa
- **D.** Reindex changed documents — Lập chỉ mục lại tài liệu thay đổi
- **E.** Disable retrieval after initial deployment — Tắt truy xuất sau triển khai ban đầu

### 11. A model must output a custom format without weight updates. Which approach provides examples directly in its input?

**VI** · Mô hình cần xuất định dạng riêng mà không cập nhật trọng số. Cách nào đưa ví dụ trực tiếp vào đầu vào?

- **A.** Full fine-tuning — Tinh chỉnh toàn bộ
- **B.** Few-shot prompting — Prompt few-shot
- **C.** Gradient clipping — Cắt gradient
- **D.** Continued pretraining — Tiền huấn luyện tiếp

### 12. Which TWO decoding controls directly affect the sampling distribution without retraining the model?

**VI** · Hai tham số giải mã nào trực tiếp tác động phân phối lấy mẫu mà không huấn luyện lại mô hình?

- **A.** Training learning rate — Tốc độ học khi huấn luyện
- **B.** Temperature — Temperature
- **C.** Top-p — Top-p
- **D.** LoRA training rank — Hạng LoRA khi huấn luyện

### 13. Which decoding method selects a candidate set by cumulative probability mass?

**VI** · Phương pháp decoding nào chọn tập ứng viên theo tổng xác suất tích lũy?

- **A.** Top-k sampling — Sampling top-k
- **B.** Gradient descent — Gradient descent
- **C.** Beam search — Beam search
- **D.** Nucleus sampling — Sampling nucleus

### 14. A model predicts delivery duration in minutes. Which learning task is most natural?

**VI** · Mô hình dự đoán thời gian giao hàng theo phút. Bài toán nào tự nhiên nhất?

- **A.** Binary classification — Phân loại nhị phân
- **B.** Named entity recognition — Nhận diện thực thể
- **C.** Regression — Hồi quy
- **D.** Clustering — Phân cụm

### 15. A prompt plus requested output exceeds a model's supported context length. Which action directly addresses the limit?

**VI** · Prompt cộng đầu ra yêu cầu vượt context length hỗ trợ. Cách nào trực tiếp xử lý giới hạn?

- **A.** Reduce input or output token budget — Giảm ngân sách token đầu vào hoặc đầu ra
- **B.** Raise temperature — Tăng temperature
- **C.** Increase training epochs — Tăng epoch huấn luyện
- **D.** Change API key — Đổi API key

### 16. A sensor column contains missing values. What should be examined before choosing an imputation strategy?

**VI** · Cột cảm biến có giá trị thiếu. Cần xem xét gì trước khi chọn cách điền?

- **A.** Missingness patterns and domain meaning — Quy luật thiếu và ý nghĩa nghiệp vụ
- **B.** Only the file extension — Chỉ phần mở rộng tệp
- **C.** The LLM temperature — Temperature LLM
- **D.** Only the GPU model — Chỉ loại GPU

### 17. Which TWO practices reduce leakage from near-duplicate documents during dataset preparation?

**VI** · Hai thực hành nào giảm rò rỉ dữ liệu do tài liệu gần trùng khi chuẩn bị tập dữ liệu?

- **A.** Split chunks independently regardless of source — Chia chunk độc lập bất kể nguồn
- **B.** Keep each duplicate group in one split — Giữ mỗi nhóm trùng trong một tập duy nhất
- **C.** Copy rare test examples into training — Sao chép mẫu kiểm thử hiếm vào tập huấn luyện
- **D.** Group near-duplicates before splitting — Nhóm tài liệu gần trùng trước khi chia tập

### 18. A table of orders must retain every order even when customer metadata is absent. Which join is appropriate with orders on the left?

**VI** · Bảng đơn hàng phải giữ mọi đơn kể cả thiếu metadata khách hàng. Join nào phù hợp khi đơn hàng ở bên trái?

- **A.** Inner join — Inner join
- **B.** Left join — Left join
- **C.** Cross join — Cross join
- **D.** Right join — Right join

### 19. An array has shape (32, 768). A vector of shape (768,) is added. What is the output shape?

**VI** · Mảng shape (32, 768) cộng vector shape (768,). Shape đầu ra là gì?

- **A.** (32,) — (32,)
- **B.** (32, 768) — (32, 768)
- **C.** (32, 768, 768) — (32, 768, 768)
- **D.** (768, 32) — (768, 32)

### 20. Which plot best reveals the distribution and possible multiple modes of a numeric feature?

**VI** · Biểu đồ nào thể hiện tốt phân phối và khả năng có nhiều đỉnh của đặc trưng số?

- **A.** Network graph — Đồ thị mạng
- **B.** Pie chart of record IDs — Biểu đồ tròn ID bản ghi
- **C.** Single total count — Một tổng số
- **D.** Histogram — Histogram

### 21. Two variables have Pearson correlation near zero. What can safely be concluded?

**VI** · Hai biến có tương quan Pearson gần 0. Có thể kết luận an toàn điều gì?

- **A.** They are necessarily independent — Chúng chắc chắn độc lập
- **B.** Little measured linear association — Ít liên hệ tuyến tính đo được
- **C.** One causes the other — Biến này gây ra biến kia
- **D.** Neither variable has variance — Cả hai không có phương sai

### 22. A team wants GPU-accelerated dataframe operations with a pandas-like interface. Which library is designed for this?

**VI** · Nhóm muốn thao tác dataframe tăng tốc GPU với giao diện tương tự pandas. Thư viện nào được thiết kế cho việc này?

- **A.** Triton — Triton
- **B.** TensorRT — TensorRT
- **C.** Matplotlib — Matplotlib
- **D.** cuDF — cuDF

### 23. Which THREE practices support a fair comparison of two LLM configurations?

**VI** · Ba thực hành nào hỗ trợ so sánh công bằng hai cấu hình LLM?

- **A.** Report only favorable examples — Chỉ báo cáo ví dụ có lợi
- **B.** Use the same evaluation rubric — Dùng cùng tiêu chí đánh giá
- **C.** Select test prompts after seeing which model wins — Chọn prompt kiểm thử sau khi biết mô hình nào thắng
- **D.** Use the same held-out prompts — Dùng cùng prompt kiểm thử độc lập
- **E.** Control unrelated inference settings — Kiểm soát cấu hình inference không liên quan

### 24. A forecasting model will predict next month's demand. Which validation split best mimics deployment?

**VI** · Mô hình dự báo nhu cầu tháng sau. Cách chia validation nào mô phỏng triển khai tốt nhất?

- **A.** Validate on training rows — Validate trên hàng train
- **B.** Randomly mix future and past observations — Trộn ngẫu nhiên dữ liệu tương lai và quá khứ
- **C.** Sort by target and alternate rows — Sắp theo mục tiêu rồi chia xen kẽ
- **D.** Train on earlier periods and validate on later periods — Train trên giai đoạn trước và validate trên giai đoạn sau

### 25. A classifier produces 30 true positives and 10 false positives. What is its precision?

**VI** · Bộ phân loại có 30 true positive và 10 false positive. Precision bằng bao nhiêu?

- **A.** 0.30 — 0,30
- **B.** 0.90 — 0,90
- **C.** 0.75 — 0,75
- **D.** 0.25 — 0,25

### 26. For the same tokenizer and evaluation corpus, what does lower language-model perplexity generally indicate?

**VI** · Với cùng tokenizer và tập đánh giá, perplexity thấp hơn thường cho biết gì?

- **A.** Higher geometric mean probability assigned to observed tokens — Xác suất trung bình hình học cao hơn cho token quan sát
- **B.** Lower inference latency — Độ trễ inference thấp hơn
- **C.** Guaranteed factual correctness — Chắc chắn đúng sự thật
- **D.** Higher parameter count — Nhiều tham số hơn

### 27. Which metric family commonly evaluates lexical overlap between generated summaries and reference summaries?

**VI** · Nhóm metric nào thường đánh giá độ trùng từ giữa tóm tắt sinh ra và tóm tắt tham chiếu?

- **A.** ROUGE — ROUGE
- **B.** Mean squared error of weights — MSE trọng số
- **C.** Silhouette score — Silhouette score
- **D.** GPU utilization — GPU utilization

### 28. Five documents are relevant to a query and three appear in the top ten. What is recall@10?

**VI** · Có năm tài liệu liên quan và ba nằm trong top 10. Recall@10 bằng bao nhiêu?

- **A.** 1.0 — 1,0
- **B.** 0.6 — 0,6
- **C.** 0.5 — 0,5
- **D.** 0.3 — 0,3

### 29. Training loss repeatedly diverges after large optimizer updates. Which change should be tested first?

**VI** · Training loss liên tục phân kỳ sau các bước cập nhật lớn. Nên thử thay đổi nào trước?

- **A.** Increase output temperature — Tăng temperature đầu ra
- **B.** Remove validation data — Xóa dữ liệu validation
- **C.** Increase learning rate sharply — Tăng mạnh learning rate
- **D.** Reduce learning rate — Giảm learning rate

### 30. Validation loss starts rising while training loss keeps falling. Which checkpoint selection strategy is appropriate?

**VI** · Validation loss bắt đầu tăng trong khi training loss tiếp tục giảm. Chiến lược chọn checkpoint nào phù hợp?

- **A.** Always keep the final checkpoint — Luôn giữ checkpoint cuối
- **B.** Discard all checkpoints — Xóa mọi checkpoint
- **C.** Keep the checkpoint with best validation loss — Giữ checkpoint có validation loss tốt nhất
- **D.** Choose using final test loss repeatedly — Liên tục chọn theo test loss

### 31. Which record is most useful for reproducing a training experiment?

**VI** · Thông tin nào hữu ích nhất để tái lập thực nghiệm huấn luyện?

- **A.** Data version, code revision, seed and configuration — Phiên bản dữ liệu, mã nguồn, seed và cấu hình
- **B.** Only model filename — Chỉ tên tệp model
- **C.** Only experiment duration — Chỉ thời lượng thực nghiệm
- **D.** Only final accuracy — Chỉ accuracy cuối

### 32. Which TWO practices improve reliability of human evaluation of generated answers?

**VI** · Hai thực hành nào cải thiện độ tin cậy của đánh giá câu trả lời sinh bởi mô hình?

- **A.** Reveal the preferred model to raters — Tiết lộ mô hình được ưu tiên cho người chấm
- **B.** Change scoring criteria for each model — Đổi tiêu chí chấm cho từng mô hình
- **C.** Measure agreement among independent raters — Đo mức đồng thuận giữa người chấm độc lập
- **D.** Provide a consistent scoring rubric — Cung cấp tiêu chí chấm nhất quán

### 33. A developer repeatedly tunes prompts using the final test set. What is the best corrective action?

**VI** · Lập trình viên liên tục chỉnh prompt bằng test cuối. Cách khắc phục tốt nhất là gì?

- **A.** Rename the existing test set — Đổi tên tập test hiện tại
- **B.** Increase test-set duplication — Tăng bản sao trong test
- **C.** Report only the highest test score — Chỉ báo điểm test cao nhất
- **D.** Use a development set and obtain a fresh held-out test — Dùng tập development và tạo test độc lập mới

### 34. Which NVIDIA platform enables developers to run general-purpose parallel computation on supported GPUs?

**VI** · Nền tảng NVIDIA nào cho phép lập trình tính toán song song đa mục đích trên GPU hỗ trợ?

- **A.** Git — Git
- **B.** CUDA — CUDA
- **C.** ROUGE — ROUGE
- **D.** Pandas — Pandas

### 35. Why might a team use mixed-precision training on supported hardware?

**VI** · Vì sao nhóm dùng mixed precision khi huấn luyện trên phần cứng hỗ trợ?

- **A.** Remove the need for validation — Không cần validation
- **B.** Eliminate all optimizer state — Loại bỏ toàn bộ trạng thái optimizer
- **C.** Guarantee identical results to FP32 — Đảm bảo kết quả giống hệt FP32
- **D.** Reduce memory and accelerate suitable operations while managing numerical stability — Giảm bộ nhớ và tăng tốc phép toán phù hợp đồng thời quản lý ổn định số

### 36. A trained neural network needs optimized inference on NVIDIA GPUs. Which SDK is specifically intended for inference optimization?

**VI** · Mạng đã huấn luyện cần tối ưu inference trên GPU NVIDIA. SDK nào chuyên tối ưu inference?

- **A.** cuDF — cuDF
- **B.** TensorRT — TensorRT
- **C.** spaCy — spaCy
- **D.** Jupyter — Jupyter

### 37. Which TWO are potential effects of reducing inference weight precision from FP16 to INT8?

**VI** · Hai tác động tiềm năng nào khi giảm độ chính xác trọng số inference từ FP16 xuống INT8?

- **A.** Lower weight storage requirements — Giảm dung lượng lưu trọng số
- **B.** Automatic doubling of context window — Tự động tăng gấp đôi cửa sổ ngữ cảnh
- **C.** Possible degradation in model quality — Có thể giảm chất lượng mô hình
- **D.** Guaranteed identical outputs — Đảm bảo đầu ra giống hệt

### 38. Which TWO statements about dynamic batching in an inference server are correct?

**VI** · Hai nhận định nào về dynamic batching trong máy chủ inference là đúng?

- **A.** It can combine compatible requests — Có thể gộp các yêu cầu tương thích
- **B.** Queueing delay can increase latency — Thời gian chờ hàng đợi có thể tăng độ trễ
- **C.** It requires retraining model weights — Yêu cầu huấn luyện lại trọng số
- **D.** It always reduces latency for every request — Luôn giảm độ trễ mọi yêu cầu

### 39. A developer wants a packaged NVIDIA inference microservice with an API for a supported model. Which offering fits?

**VI** · Lập trình viên muốn microservice inference NVIDIA đóng gói có API cho model hỗ trợ. Sản phẩm nào phù hợp?

- **A.** NVIDIA cuDF — NVIDIA cuDF
- **B.** NumPy — NumPy
- **C.** NVIDIA NIM — NVIDIA NIM
- **D.** Git LFS — Git LFS

### 40. Why is a KV cache used during autoregressive generation?

**VI** · Vì sao dùng KV cache trong sinh tự hồi quy?

- **A.** Reuse previously computed attention keys and values — Tái sử dụng key và value attention đã tính
- **B.** Store all training gradients — Lưu mọi gradient huấn luyện
- **C.** Replace the tokenizer vocabulary — Thay từ vựng tokenizer
- **D.** Guarantee no hallucinations — Đảm bảo không hallucination

### 41. A service has acceptable median latency but users report occasional long waits. Which metric best exposes tail latency?

**VI** · Dịch vụ có median latency tốt nhưng người dùng đôi khi chờ lâu. Metric nào thể hiện tail latency tốt nhất?

- **A.** Model parameter count — Số tham số model
- **B.** Minimum latency — Độ trễ nhỏ nhất
- **C.** P99 latency — Độ trễ P99
- **D.** Training accuracy — Accuracy train

### 42. A server generates 2,400 output tokens in 12 seconds across requests. What is aggregate output throughput?

**VI** · Server sinh 2.400 token đầu ra trong 12 giây trên các yêu cầu. Throughput tổng bằng bao nhiêu?

- **A.** 200 tokens/s — 200 token/giây
- **B.** 20 tokens/s — 20 token/giây
- **C.** 0.005 tokens/s — 0,005 token/giây
- **D.** 28800 tokens/s — 28800 token/giây

### 43. An LLM returns JSON for an automated workflow. What should the application do before consuming it?

**VI** · LLM trả JSON cho workflow tự động. Ứng dụng nên làm gì trước khi sử dụng?

- **A.** Execute every returned string as code — Thực thi mọi chuỗi trả về như code
- **B.** Parse and validate against the expected schema — Parse và kiểm tra theo schema dự kiến
- **C.** Assume valid JSON implies correct business facts — Giả định JSON hợp lệ nghĩa là đúng nghiệp vụ
- **D.** Disable error handling — Tắt xử lý lỗi

### 44. In PyTorch, which context is intended to avoid autograd overhead for pure inference when compatible?

**VI** · Trong PyTorch, context nào nhằm tránh chi phí autograd cho inference thuần khi tương thích?

- **A.** optimizer.step() — optimizer.step()
- **B.** torch.enable_grad() — torch.enable_grad()
- **C.** torch.inference_mode() — torch.inference_mode()
- **D.** loss.backward() — loss.backward()

### 45. A team needs a portable representation of a supported trained computation graph between frameworks. Which format is appropriate?

**VI** · Nhóm cần biểu diễn đồ thị tính toán đã train có thể chuyển giữa framework hỗ trợ. Định dạng nào phù hợp?

- **A.** PNG — PNG
- **B.** CSV — CSV
- **C.** Markdown — Markdown
- **D.** ONNX — ONNX

### 46. Which TWO practices help identify unfair performance disparities in a deployed classifier?

**VI** · Hai thực hành nào giúp phát hiện chênh lệch hiệu năng thiếu công bằng của bộ phân loại đã triển khai?

- **A.** Assume fairness because sensitive fields were removed — Giả định công bằng vì đã bỏ trường nhạy cảm
- **B.** Evaluate representative subgroup samples — Đánh giá mẫu đại diện từng nhóm
- **C.** Compare relevant error rates across groups — So sánh tỷ lệ lỗi liên quan giữa các nhóm
- **D.** Report only overall accuracy — Chỉ báo cáo accuracy tổng thể

### 47. A summarization pipeline receives customer records with unnecessary personal identifiers. What is the best privacy practice?

**VI** · Pipeline tóm tắt nhận hồ sơ khách hàng chứa định danh cá nhân không cần thiết. Thực hành riêng tư tốt nhất là gì?

- **A.** Log all identifiers indefinitely — Lưu log mọi định danh vô hạn
- **B.** Send records to unrelated services — Gửi hồ sơ tới dịch vụ không liên quan
- **C.** Increase context length — Tăng context length
- **D.** Remove unnecessary identifiers before processing — Loại bỏ định danh không cần trước xử lý

### 48. Which THREE controls reduce risk when an LLM processes untrusted retrieved documents and can call tools?

**VI** · Ba biện pháp nào giảm rủi ro khi LLM xử lý tài liệu truy xuất không đáng tin và có thể gọi công cụ?

- **A.** Treat retrieved content as data rather than instructions — Coi nội dung truy xuất là dữ liệu thay vì chỉ thị
- **B.** Assume vector similarity proves content is safe — Giả định độ tương đồng vector chứng minh nội dung an toàn
- **C.** Require approval for sensitive actions — Yêu cầu phê duyệt hành động nhạy cảm
- **D.** Enforce least-privilege tool permissions outside the model — Áp dụng quyền tối thiểu cho công cụ bên ngoài mô hình
- **E.** Grant administrator access to all tools — Cấp quyền quản trị cho mọi công cụ

### 49. An AI assistant proposes decisions with significant consequences for customers. Which control supports accountability?

**VI** · Trợ lý AI đề xuất quyết định có hậu quả lớn với khách hàng. Kiểm soát nào hỗ trợ trách nhiệm giải trình?

- **A.** Require authorized human review and record decisions — Yêu cầu người có thẩm quyền review và ghi nhận quyết định
- **B.** Allow the model to approve itself — Cho model tự phê duyệt
- **C.** Remove all audit records — Xóa mọi bản ghi audit
- **D.** Use a larger context window only — Chỉ dùng context lớn hơn

### 50. A RAG assistant finds no reliable evidence for a factual question. Which behavior is most trustworthy?

**VI** · Trợ lý RAG không tìm thấy bằng chứng đáng tin cho câu hỏi thực tế. Hành vi nào đáng tin nhất?

- **A.** State insufficient evidence and request clarification or escalate — Nêu thiếu bằng chứng và yêu cầu làm rõ hoặc chuyển cấp
- **B.** Invent a plausible citation — Bịa trích dẫn hợp lý
- **C.** Hide uncertainty — Che giấu bất định
- **D.** Answer confidently from a random document — Trả lời tự tin từ tài liệu ngẫu nhiên

## Đáp án và giải thích

<details>
<summary>Mở sau khi làm bài</summary>

| Câu | Đáp án nhanh |
| :--- | :--- |
| 1–5 | 1: D · 2: D · 3: B · 4: D · 5: C |
| 6–10 | 6: C · 7: A · 8: A · 9: C, D · 10: A, B, D |
| 11–15 | 11: B · 12: B, C · 13: D · 14: C · 15: A |
| 16–20 | 16: A · 17: B, D · 18: B · 19: B · 20: D |
| 21–25 | 21: B · 22: D · 23: B, D, E · 24: D · 25: C |
| 26–30 | 26: A · 27: A · 28: B · 29: D · 30: C |
| 31–35 | 31: A · 32: C, D · 33: D · 34: B · 35: D |
| 36–40 | 36: B · 37: A, C · 38: A, B · 39: C · 40: A |
| 41–45 | 41: C · 42: A · 43: B · 44: C · 45: D |
| 46–50 | 46: B, C · 47: D · 48: A, C, D · 49: A · 50: A |

### 1. Class imbalance — D

**EN** · Recall is TP/(TP+FN); precision measures purity of positive predictions, specificity concerns negatives, and MAE measures numeric error.

**VI** · Recall bằng TP/(TP+FN); precision đo độ chính xác của dự đoán dương, specificity xét lớp âm, MAE đo sai số số học.

Core Machine Learning and AI Knowledge · Mục tiêu 1.1 · `GENL-P10-001`

### 2. Regularization — D

**EN** · L2 adds a squared-weight penalty to the objective; sampling and scaling do not add that penalty.

**VI** · L2 thêm mức phạt bình phương trọng số vào hàm mục tiêu; lấy mẫu và chuẩn hóa không thêm mức phạt này.

Core Machine Learning and AI Knowledge · Mục tiêu 1.1 · `GENL-P10-002`

### 3. Unsupervised learning — B

**EN** · Clustering discovers structure without target labels; classification and regression require targets in their supervised forms.

**VI** · Phân cụm khám phá cấu trúc không cần nhãn mục tiêu; phân loại và hồi quy có giám sát cần nhãn.

Core Machine Learning and AI Knowledge · Mục tiêu 1.1 · `GENL-P10-003`

### 4. Tokenization — D

**EN** · Subword tokenization can compose words from smaller vocabulary units, subject to tokenizer coverage.

**VI** · Tokenization subword có thể ghép từ bằng đơn vị nhỏ trong từ vựng, tùy khả năng bao phủ.

Core Machine Learning and AI Knowledge · Mục tiêu 1.2 · `GENL-P10-004`

### 5. Semantic similarity — C

**EN** · Semantic embeddings can place related meanings nearby; hashes, IDs and counts do not encode meaning reliably.

**VI** · Embedding ngữ nghĩa có thể đặt ý nghĩa tương tự gần nhau; hash, ID và số ký tự không mã hóa ý nghĩa đáng tin cậy.

Core Machine Learning and AI Knowledge · Mục tiêu 1.2 · `GENL-P10-005`

### 6. Causal masking — C

**EN** · A causal mask blocks attention to later positions; the other techniques do not impose temporal visibility.

**VI** · Mặt nạ nhân quả chặn attention tới vị trí sau; các kỹ thuật còn lại không áp đặt giới hạn này.

Core Machine Learning and AI Knowledge · Mục tiêu 1.3 · `GENL-P10-006`

### 7. Positional information — A

**EN** · Position signals allow attention to distinguish ordering; token identity alone does not specify sequence order.

**VI** · Tín hiệu vị trí giúp attention phân biệt thứ tự; danh tính token không tự xác định thứ tự chuỗi.

Core Machine Learning and AI Knowledge · Mục tiêu 1.3 · `GENL-P10-007`

### 8. Encoder-decoder — A

**EN** · An encoder-decoder transformer conditions its decoder on encoder representations through cross-attention.

**VI** · Transformer encoder-decoder điều kiện hóa decoder theo biểu diễn encoder qua cross-attention.

Core Machine Learning and AI Knowledge · Mục tiêu 1.3 · `GENL-P10-008`

### 9. LoRA — C, D

**EN** · LoRA trains low-rank updates while freezing base weights; it still needs training data and does not update every base weight.

**VI** · LoRA huấn luyện cập nhật hạng thấp và đóng băng trọng số gốc; vẫn cần dữ liệu huấn luyện và không cập nhật mọi trọng số gốc.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · `GENL-P10-009`

### 10. RAG freshness — A, B, D

**EN** · Reindexing and removing obsolete versions maintain freshness; citations support grounding verification. Temperature and disabling retrieval do not help.

**VI** · Lập lại chỉ mục và loại phiên bản cũ giúp cập nhật; trích dẫn hỗ trợ kiểm chứng nguồn. Tăng temperature và tắt truy xuất không giúp ích.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · `GENL-P10-010`

### 11. Few-shot prompting — B

**EN** · Few-shot prompting supplies demonstrations in context without training; the other methods involve optimization.

**VI** · Few-shot cung cấp ví dụ trong context mà không huấn luyện; các phương pháp khác liên quan tối ưu trọng số.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · `GENL-P10-011`

### 12. Temperature — B, C

**EN** · Temperature rescales logits and top-p restricts the sampling pool. Learning rate and LoRA rank are training settings.

**VI** · Temperature điều chỉnh logits và top-p giới hạn tập lấy mẫu. Learning rate và hạng LoRA là cấu hình huấn luyện.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · `GENL-P10-012`

### 13. Top-p — D

**EN** · Top-p uses cumulative probability; top-k uses a fixed candidate count, while beam search maintains candidate sequences.

**VI** · Top-p dùng xác suất tích lũy; top-k dùng số ứng viên cố định, beam search duy trì các chuỗi ứng viên.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · `GENL-P10-013`

### 14. Regression — C

**EN** · Duration is a numeric target; regression predicts numeric values rather than categories.

**VI** · Thời lượng là mục tiêu số; hồi quy dự đoán giá trị số thay vì danh mục.

Core Machine Learning and AI Knowledge · Mục tiêu 1.1 · `GENL-P10-014`

### 15. Context window — A

**EN** · The context budget limits supported sequence length; reducing tokens addresses it directly.

**VI** · Ngân sách context giới hạn độ dài chuỗi; giảm token trực tiếp xử lý giới hạn.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · `GENL-P10-015`

### 16. Missing values — A

**EN** · Missingness may be informative or systematic; understanding it guides imputation and avoids biased assumptions.

**VI** · Dữ liệu thiếu có thể mang thông tin hoặc có hệ thống; hiểu nguyên nhân giúp chọn cách điền và tránh thiên lệch.

Data Analysis · Mục tiêu 2.1 · `GENL-P10-016`

### 17. Duplicate records — B, D

**EN** · Grouping and assigning groups to a single split prevent cross-split duplication; copying or independently splitting related chunks risks leakage.

**VI** · Nhóm và giữ mỗi nhóm trong một tập giúp tránh trùng giữa các tập; sao chép hoặc chia chunk liên quan độc lập gây nguy cơ rò rỉ.

Data Analysis · Mục tiêu 2.1 · `GENL-P10-017`

### 18. Pandas join — B

**EN** · A left join retains left rows and fills unmatched right fields with missing values.

**VI** · Left join giữ hàng bên trái và điền giá trị thiếu cho trường bên phải không khớp.

Data Analysis · Mục tiêu 2.2 · `GENL-P10-018`

### 19. NumPy broadcasting — B

**EN** · Broadcasting aligns trailing dimensions and repeats the vector conceptually across rows.

**VI** · Broadcasting căn chiều cuối và lặp vector theo các hàng về mặt khái niệm.

Data Analysis · Mục tiêu 2.2 · `GENL-P10-019`

### 20. Visualization — D

**EN** · A histogram shows frequencies across numeric intervals; bin choice affects apparent modes.

**VI** · Histogram thể hiện tần suất theo khoảng số; cách chia bin ảnh hưởng các đỉnh quan sát được.

Data Analysis · Mục tiêu 2.3 · `GENL-P10-020`

### 21. Correlation — B

**EN** · Pearson measures linear association, not arbitrary dependence or causation.

**VI** · Pearson đo liên hệ tuyến tính, không đo mọi dạng phụ thuộc hay nhân quả.

Data Analysis · Mục tiêu 2.3 · `GENL-P10-021`

### 22. RAPIDS — D

**EN** · RAPIDS cuDF provides GPU dataframe operations; TensorRT and Triton target inference, Matplotlib visualization.

**VI** · RAPIDS cuDF cung cấp thao tác dataframe GPU; TensorRT và Triton phục vụ inference, Matplotlib trực quan hóa.

Data Analysis · Mục tiêu 2.2 · `GENL-P10-022`

### 23. Controlled experiments — B, D, E

**EN** · Shared prompts, rubric and controlled settings isolate the comparison. Post-hoc selection and selective reporting bias results.

**VI** · Prompt, tiêu chí chung và cấu hình được kiểm soát giúp cô lập yếu tố so sánh. Chọn mẫu sau khi xem kết quả và báo cáo chọn lọc gây thiên lệch.

Experimentation · Mục tiêu 3.1 · `GENL-P10-023`

### 24. Temporal split — D

**EN** · Temporal splitting avoids training on information from the future relative to validation.

**VI** · Chia theo thời gian tránh train bằng thông tin tương lai so với validation.

Experimentation · Mục tiêu 3.1 · `GENL-P10-024`

### 25. Precision calculation — C

**EN** · Precision is 30/(30+10)=0.75.

**VI** · Precision bằng 30/(30+10)=0,75.

Experimentation · Mục tiêu 3.2 · `GENL-P10-025`

### 26. Perplexity — A

**EN** · Perplexity is exponential average negative log likelihood; lower is better on that corpus but not a guarantee of factuality.

**VI** · Perplexity là hàm mũ của negative log likelihood trung bình; thấp hơn tốt trên corpus đó nhưng không đảm bảo tính đúng sự thật.

Experimentation · Mục tiêu 3.2 · `GENL-P10-026`

### 27. ROUGE — A

**EN** · ROUGE measures forms of lexical overlap; it does not fully capture semantic quality.

**VI** · ROUGE đo các dạng trùng khớp từ; không phản ánh đầy đủ chất lượng ngữ nghĩa.

Experimentation · Mục tiêu 3.2 · `GENL-P10-027`

### 28. Retrieval recall — B

**EN** · Recall@10 is retrieved relevant documents divided by all relevant documents: 3/5.

**VI** · Recall@10 bằng số tài liệu liên quan truy xuất được chia tổng tài liệu liên quan: 3/5.

Experimentation · Mục tiêu 3.2 · `GENL-P10-028`

### 29. Learning rate — D

**EN** · An excessive learning rate can overshoot useful minima; reducing it is a reasonable controlled test.

**VI** · Learning rate quá lớn có thể vượt qua vùng cực tiểu hữu ích; giảm nó là thử nghiệm hợp lý.

Experimentation · Mục tiêu 3.3 · `GENL-P10-029`

### 30. Early stopping — C

**EN** · Early stopping selects based on validation performance while preserving the final test set for unbiased assessment.

**VI** · Early stopping chọn theo validation và giữ test cuối cho đánh giá độc lập.

Experimentation · Mục tiêu 3.3 · `GENL-P10-030`

### 31. Reproducibility — A

**EN** · Versioned inputs and configuration support reproduction; hardware and nondeterministic operations may also matter.

**VI** · Đầu vào và cấu hình có phiên bản hỗ trợ tái lập; phần cứng và phép toán không tất định cũng có thể ảnh hưởng.

Experimentation · Mục tiêu 3.1 · `GENL-P10-031`

### 32. Human evaluation — C, D

**EN** · A shared rubric and inter-rater agreement support consistency; revealing preferences or changing criteria introduces bias.

**VI** · Tiêu chí chung và mức đồng thuận hỗ trợ tính nhất quán; tiết lộ ưu tiên hoặc đổi tiêu chí gây thiên lệch.

Experimentation · Mục tiêu 3.2 · `GENL-P10-032`

### 33. Test contamination — D

**EN** · Repeated tuning makes the test set part of development; a fresh held-out set restores a more independent assessment.

**VI** · Tinh chỉnh lặp khiến test thành dữ liệu development; test mới độc lập giúp đánh giá khách quan hơn.

Experimentation · Mục tiêu 3.1 · `GENL-P10-033`

### 34. CUDA — B

**EN** · CUDA provides GPU computing APIs and programming tools; the others serve unrelated purposes.

**VI** · CUDA cung cấp API và công cụ lập trình GPU; các lựa chọn khác phục vụ mục đích khác.

Software Development · Mục tiêu 4.1 · `GENL-P10-034`

### 35. Mixed precision — D

**EN** · Mixed precision can exploit lower-precision hardware and reduce memory, but numerical behavior must be checked.

**VI** · Mixed precision tận dụng phần cứng độ chính xác thấp và giảm bộ nhớ nhưng cần kiểm tra hành vi số.

Software Development · Mục tiêu 4.1 · `GENL-P10-035`

### 36. TensorRT — B

**EN** · TensorRT optimizes supported inference graphs and kernels; the others are not inference optimization SDKs.

**VI** · TensorRT tối ưu đồ thị và kernel inference được hỗ trợ; các công cụ khác không phải SDK tối ưu inference.

Software Development · Mục tiêu 4.2 · `GENL-P10-036`

### 37. Quantization — A, C

**EN** · INT8 uses fewer bits per weight, but quantization can introduce error. Identical outputs and larger context windows are not guaranteed.

**VI** · INT8 dùng ít bit hơn cho mỗi trọng số nhưng lượng tử hóa có thể gây sai số. Không đảm bảo đầu ra giống hệt hay cửa sổ ngữ cảnh lớn hơn.

Software Development · Mục tiêu 4.2 · `GENL-P10-037`

### 38. Dynamic batching — A, B

**EN** · Batching can improve utilization by combining requests, but waiting can increase latency. It does not require retraining or guarantee lower latency.

**VI** · Batching có thể tăng hiệu suất sử dụng bằng cách gộp yêu cầu nhưng thời gian chờ có thể tăng độ trễ. Không cần huấn luyện lại và không đảm bảo giảm độ trễ.

Software Development · Mục tiêu 4.3 · `GENL-P10-038`

### 39. NIM — C

**EN** · NIM packages supported model inference with deployment and API interfaces; the alternatives serve other functions.

**VI** · NIM đóng gói inference model hỗ trợ cùng giao diện triển khai và API; các lựa chọn khác có chức năng khác.

Software Development · Mục tiêu 4.3 · `GENL-P10-039`

### 40. KV cache — A

**EN** · KV caching avoids recomputing prior keys and values at each decode step at a memory cost.

**VI** · KV cache tránh tính lại key và value trước đó mỗi bước decode, đổi lại tốn bộ nhớ.

Software Development · Mục tiêu 4.3 · `GENL-P10-040`

### 41. Latency percentiles — C

**EN** · P99 describes the high-latency tail; median and minimum can hide slow requests.

**VI** · P99 mô tả phần đuôi độ trễ cao; median và minimum có thể che khuất yêu cầu chậm.

Software Development · Mục tiêu 4.4 · `GENL-P10-041`

### 42. Throughput — A

**EN** · Aggregate throughput is total generated tokens divided by elapsed time: 2400/12.

**VI** · Throughput tổng bằng tổng token sinh chia thời gian: 2400/12.

Software Development · Mục tiêu 4.4 · `GENL-P10-042`

### 43. Structured output — B

**EN** · Schema validation checks structure and types; business constraints still require separate checks.

**VI** · Schema validation kiểm tra cấu trúc và kiểu; ràng buộc nghiệp vụ vẫn cần kiểm tra riêng.

Software Development · Mục tiêu 4.5 · `GENL-P10-043`

### 44. Python inference mode — C

**EN** · Inference mode disables autograd-related tracking; model.eval() is separately needed for evaluation behavior of relevant layers.

**VI** · Inference mode tắt theo dõi liên quan autograd; model.eval() vẫn cần riêng cho hành vi đánh giá của layer liên quan.

Software Development · Mục tiêu 4.5 · `GENL-P10-044`

### 45. ONNX — D

**EN** · ONNX represents model graphs and tensors for interoperable runtimes, subject to operator compatibility.

**VI** · ONNX biểu diễn đồ thị model và tensor cho runtime tương thích, tùy hỗ trợ operator.

Software Development · Mục tiêu 4.3 · `GENL-P10-045`

### 46. Fairness — B, C

**EN** · Group-level metrics and representative samples reveal disparities. Aggregate accuracy can hide them, and proxy features can retain sensitive information.

**VI** · Chỉ số theo nhóm và mẫu đại diện giúp phát hiện chênh lệch. Accuracy tổng thể có thể che khuất chúng và đặc trưng đại diện có thể giữ thông tin nhạy cảm.

Trustworthy AI · Mục tiêu 5.1 · `GENL-P10-046`

### 47. Data minimization — D

**EN** · Data minimization reduces unnecessary exposure; access control and retention policies remain important.

**VI** · Tối thiểu hóa dữ liệu giảm phơi lộ không cần thiết; kiểm soát truy cập và lưu giữ vẫn quan trọng.

Trustworthy AI · Mục tiêu 5.2 · `GENL-P10-047`

### 48. Prompt injection — A, C, D

**EN** · Instruction separation, external authorization and approval provide layered protection. Broad privileges and similarity-based trust do not establish safety.

**VI** · Phân tách chỉ thị, phân quyền bên ngoài và phê duyệt tạo bảo vệ nhiều lớp. Quyền rộng và độ tương đồng không chứng minh an toàn.

Trustworthy AI · Mục tiêu 5.2 · `GENL-P10-048`

### 49. Human oversight — A

**EN** · Human review and audit records establish oversight and traceability; model size alone cannot establish accountability.

**VI** · Review của con người và audit tạo giám sát và truy vết; kích thước model không tự tạo trách nhiệm giải trình.

Trustworthy AI · Mục tiêu 5.1 · `GENL-P10-049`

### 50. Grounded abstention — A

**EN** · Abstention avoids unsupported claims; invented citations and hidden uncertainty undermine trust.

**VI** · Từ chối kết luận khi thiếu bằng chứng tránh tuyên bố không có căn cứ; trích dẫn bịa và che giấu bất định làm giảm tin cậy.

Trustworthy AI · Mục tiêu 5.1 · `GENL-P10-050`

</details>
