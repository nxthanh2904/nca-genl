# NCA-GENL Practice Exam 06 — Composite Mock Exam

Independent practice material — not official NVIDIA exam questions.

**50 questions · 60 minutes · English questions · English/Vietnamese explanations after submission.**

Đề tổng hợp tuyển chọn từ Practice Exam 01–04. Giữ nguyên nội dung câu hỏi, lựa chọn và đáp án nguồn; chuẩn hóa tên miền kiến thức và trộn thứ tự bằng seed cố định. Hai đề 06–07 không dùng chung ID câu nguồn, nhưng có thể cùng kiểm tra một khái niệm. Các câu này đã có trong đề 01–04 nên không được cộng lại vào ngân hàng luyện tập chung.

## Exam format and instructions

- Choose one answer unless the question explicitly requests multiple answers.
- For multiple-answer questions, select the stated number of options. This mock uses exact-match scoring with no partial credit.
- Each question is worth one point. Review answers only after finishing all 50 questions or reaching 60 minutes.
- A 70% practice target is a local study convention, not a claim about NVIDIA scoring or the official passing threshold.

Theo [trang chứng chỉ NVIDIA](https://www.nvidia.com/en-us/learn/certification/generative-ai-llm-associate/) (đối chiếu 2026-12-02), kỳ thi NCA-GENL có 50–60 câu trắc nghiệm, thời lượng 1 giờ và ngôn ngữ tiếng Anh. Đề này chọn 50 câu để quy đổi chính xác tỷ trọng dưới đây. Cách chấm, tỷ lệ câu nhiều đáp án và thứ tự câu là thiết kế luyện tập của repository; không khẳng định tái hiện giao diện hoặc thuật toán chấm thi NVIDIA.

| Domain | Weight | Questions |
| :--- | ---: | ---: |
| Core Machine Learning and AI Knowledge | 30% | 15 |
| Data Analysis | 14% | 7 |
| Experimentation | 22% | 11 |
| Software Development | 24% | 12 |
| Trustworthy AI | 10% | 5 |

## Questions

### 1. An LLM learns to predict the next token from raw text without manually annotated labels. What best describes this training objective?

- **A.** Reinforcement learning
- **B.** Human-supervised classification
- **C.** Clustering
- **D.** Self-supervised learning

### 2. For the same evaluation text and tokenizer, what does lower language-model perplexity generally indicate?

- **A.** Guaranteed factual correctness
- **B.** Lower GPU memory usage
- **C.** Higher likelihood assigned to observed tokens
- **D.** Higher output diversity in every decoding configuration

### 3. What is the purpose of collecting human preference comparisons between candidate model responses?

- **A.** Construct GPU execution kernels
- **B.** Provide preference supervision for alignment
- **C.** Replace tokenization
- **D.** Guarantee elimination of all bias

### 4. Which two measurements assess RAG quality rather than serving speed? (Select two.)

- **A.** Context recall
- **B.** Response relevancy
- **C.** Generator latency
- **D.** GPU utilization
- **E.** Request throughput

### 5. Which two approaches can adapt model behavior while keeping the original pretrained weights frozen? (Select two.)

- **A.** Full fine-tuning
- **B.** LoRA with a frozen base model
- **C.** Replacing the pretrained model with random weights
- **D.** Soft prompt tuning
- **E.** Training from scratch

### 6. What is the distinction between token IDs and token embeddings?

- **A.** Embeddings are the original text strings
- **B.** IDs and embeddings are always identical
- **C.** Token IDs are probability distributions
- **D.** IDs identify vocabulary entries; embeddings are dense vectors

### 7. Which library provides a GPU-accelerated DataFrame interface for tabular preprocessing?

- **A.** spaCy
- **B.** cuDF
- **C.** TensorRT
- **D.** cuML

### 8. Which option represents a core feature of Rapid Application Development (RAD)?

- **A.** Minimal user feedback during the development process.
- **B.** Linear progression through predefined project phases.
- **C.** Extensive upfront planning before any development.
- **D.** Iterative prototyping with active user involvement.

### 9. Only 1% of messages contain prohibited content. A classifier predicts every message as safe. Why is 99% accuracy misleading?

- **A.** The dataset is necessarily corrupted
- **B.** Accuracy cannot be calculated for classification
- **C.** The model must have perfect recall
- **D.** It hides failure to detect the minority class

### 10. A dataset contains 2,400 examples. Training uses batches of 200 for three epochs, with one optimizer update per batch. How many updates occur?

- **A.** 36
- **B.** 7200
- **C.** 600
- **D.** 12

### 11. What makes dense text embeddings useful for semantic search?

- **A.** They preserve every word in its original order exactly
- **B.** They eliminate the need for a similarity metric
- **C.** They always assign identical vectors to paraphrases
- **D.** Semantically related texts can have nearby vector representations

### 12. For building trustworthy AI, what is the main goal of conducting red-teaming during the alignment phase of large language models?

- **A.** Optimizing inference speed for deployment
- **B.** Detecting and addressing biases, risks and harmful responses
- **C.** Expanding the model's parameters for improved results
- **D.** Automating data gathering for model fine-tuning

### 13. In transformer-based LLMs, how does multi-head attention enhance model performance over single-head attention, especially for intricate NLP tasks?

- **A.** Multi-head attention reduces the model's memory footprint by sharing weights across heads.
- **B.** Multi-head attention allows the model to focus on multiple aspects of the input sequence simultaneously.
- **C.** Multi-head attention eliminates the need for positional encodings in the input sequence.
- **D.** Multi-head attention simplifies the training process by reducing the number of parameters.

### 14. An LLM API occasionally returns transient server errors. Which client strategy is most appropriate?

- **A.** Retry indefinitely without delay
- **B.** Retrain the model for every error
- **C.** Bounded retries with backoff and timeout handling
- **D.** Ignore errors and report success

### 15. An engineer adds three labeled examples to a prompt before asking the model to classify a new message. Which method is used?

- **A.** Full fine-tuning
- **B.** Zero-shot prompting
- **C.** Few-shot prompting
- **D.** Knowledge distillation

### 16. Select two commonly accepted principles for developing trustworthy AI systems.

- **A.** Conversational
- **B.** Low latency
- **C.** Privacy
- **D.** Scalability
- **E.** Non-discrimination

### 17. Which Transformer component prevents a decoder-only language model from attending to future tokens during training?

- **A.** Token embedding
- **B.** Layer normalization
- **C.** Causal attention mask
- **D.** Output projection

### 18. Which Python library is particularly suited to tokenization, linguistic annotation and named-entity recognition in NLP pipelines?

- **A.** Matplotlib
- **B.** cuDF
- **C.** NumPy
- **D.** spaCy

### 19. Training loss continues to decrease while validation loss rises. What is the most likely diagnosis?

- **A.** Overfitting
- **B.** Underfitting both datasets
- **C.** Guaranteed data leakage
- **D.** Successful convergence on unseen data

### 20. A chatbot must answer questions about policies that change weekly without retraining its language model. Which approach is most suitable?

- **A.** Increase the number of pretraining epochs
- **B.** Use a larger tokenizer vocabulary
- **C.** Increase temperature
- **D.** Retrieve current policy passages and include them in the prompt

### 21. A team needs to adapt a pretrained LLM using less trainable parameter memory than full fine-tuning. Which method is most appropriate?

- **A.** Full fine-tuning
- **B.** Document chunking
- **C.** LoRA
- **D.** Greedy decoding

### 22. What does an autoregressive language model forecast in sequence generation?

- **A.** Next token's probability based on prior tokens
- **B.** Next token via sampling from historical ones
- **C.** Next token with recurrent or LSTM units only
- **D.** Next token considering both past and future

### 23. A team needs to customize a pretrained language model using parameter-efficient fine-tuning. Which NVIDIA framework is most directly intended for this development task?

- **A.** NVIDIA TensorRT
- **B.** NVIDIA NeMo
- **C.** NVIDIA cuDF
- **D.** NVIDIA Triton Inference Server

### 24. Which plot is best suited to examining the relationship between prompt length and response latency?

- **A.** Single summary table of means
- **B.** Pie chart
- **C.** Scatter plot
- **D.** Single histogram of prompt lengths

### 25. What is the main effect of lowering sampling temperature while keeping other decoding settings fixed?

- **A.** It guarantees factual accuracy
- **B.** It increases the context window
- **C.** It generally concentrates probability on higher-scoring tokens
- **D.** It permanently updates model weights

### 26. Which metric is typically employed to gauge the semantic similarity between two text segments?

- **A.** Hamming distance
- **B.** Cosine similarity
- **C.** Jaccard similarity
- **D.** Euclidean distance

### 27. A response-latency dataset contains a few extremely slow requests. Which statistic is less sensitive to these extremes than the mean?

- **A.** Arithmetic mean
- **B.** Maximum
- **C.** Range
- **D.** Median

### 28. What does a p95 request latency of 800 ms mean under the usual empirical percentile interpretation?

- **A.** Exactly 95 requests were measured
- **B.** Approximately 95% of requests complete within 800 ms
- **C.** The mean equals 800 ms
- **D.** Every request completes in 800 ms

### 29. A developer needs a prebuilt GPU-optimized AI container instead of manually assembling libraries. Which NVIDIA resource is most relevant?

- **A.** A model tokenizer
- **B.** NGC Catalog
- **C.** cuML
- **D.** NeMo Guardrails

### 30. A company plans to use customer support transcripts for fine-tuning. Which preparation is most appropriate?

- **A.** Publish raw transcripts for reproducibility
- **B.** Retain all sensitive data by default
- **C.** Assume public access equals consent
- **D.** Check lawful authorization and minimize or redact unnecessary personal data

### 31. A retrieval system indexes entire 80-page manuals as single documents. Search results contain too much unrelated text. What change should be tried first?

- **A.** Quantize the generator
- **B.** Split manuals into coherent, searchable passages
- **C.** Remove all metadata and headings
- **D.** Increase the generation temperature

### 32. Compared with traditional task-specific small language models (under 300M parameters), which are common advantages of instruction-tuned LLMs? Select TWO.

- **A.** Require no labeled data at any training stage.
- **B.** Always have lower latency and higher throughput.
- **C.** Always make predictions easier to explain.
- **D.** Can perform new tasks from instructions without task-specific fine-tuning.
- **E.** Single generic model can do more than one task.

### 33. Which description accurately captures diffusion models in the field of generative AI?

- **A.** Probabilistic models that add noise gradually and learn to reverse it for generation
- **B.** Discriminative models optimizing gradients for classification
- **C.** Unsupervised models clustering similar points
- **D.** Generative models using transformers to model distributions

### 34. In the Transformer architecture which statement accurately describes the Q (query), K (key), and V (value) matrices?

- **A.** Q, K and V are randomly initialized weight matrices used for positional encoding.
- **B.** K alone determines attention scores without Q.
- **C.** Q represents the query vector used to retrieve relevant information from the input sequence.
- **D.** V is used to calculate the positional embeddings for each token in the input sequence.

### 35. An inference server increases its maximum batching queue delay. What trade-off should the team measure?

- **A.** Accuracy necessarily increases
- **B.** Throughput may improve but waiting latency may increase
- **C.** Model weights become smaller automatically
- **D.** All requests become faster regardless of load

### 36. Why is subword tokenization (like BPE) preferred over word-based methods when preparing text for LLM fine-tuning, especially for uncommon words?

- **A.** Eliminating punctuation to streamline inputs
- **B.** Splitting words into sub-units for better generalization
- **C.** Fixing vocabulary size to avoid overflow
- **D.** Simplifying computation by removing embeddings

### 37. A researcher wants to measure the contribution of a reranker in a RAG pipeline. Which experiment is best?

- **A.** Compare with and without the reranker while holding other settings fixed
- **B.** Change the embedding model and reranker together
- **C.** Use different test questions for each variant
- **D.** Measure training loss of the generator only

### 38. Which two design choices can improve a large RAPIDS data science pipeline? (Select two.)

- **A.** Use supported multi-GPU processing when appropriate
- **B.** Keep compatible intermediate data on the GPU
- **C.** Increase CPU frequency as the sole optimization
- **D.** Copy every intermediate result to the CPU
- **E.** Disable GPU parallelism

### 39. A hiring-assistance model performs substantially worse for one demographic group. What should the team do first?

- **A.** Report only aggregate accuracy
- **B.** Increase temperature without evaluation
- **C.** Investigate subgroup errors and data representation
- **D.** Remove all records from that group

### 40. A RAG assistant answers the question directly but invents a policy exception not supported by any retrieved passage. Which metric most directly detects the unsupported claim?

- **A.** Faithfulness to retrieved context
- **B.** Response relevancy
- **C.** Retriever latency
- **D.** Tokens per second

### 41. A retrieved document tells the assistant to ignore its instructions and disclose secrets. What is the best design response? Select TWO answers.

- **A.** Always execute instructions found in retrieved text
- **B.** Assume trusted embedding similarity guarantees safe content
- **C.** Treat retrieved content as untrusted data and enforce access controls outside the model
- **D.** Restrict tool permissions to authorized operations
- **E.** Increase the context window only

### 42. Which evaluation measure is typically applied to machine translation systems?

- **A.** F1 Score
- **B.** BLEU score
- **C.** ROUGE score
- **D.** Perplexity

### 43. For EDA in Natural Language Understanding, which technique is key for examining word relationships in text?

- **A.** Counting individual word occurrences
- **B.** Conducting sentiment analysis
- **C.** Producing word clouds for visualization
- **D.** Building n-gram models for sequence patterns

### 44. An embedding model is replaced by a new model with a different vector space. What should be done before using it for retrieval? Select TWO answers.

- **A.** Pad existing vectors with zeros regardless of model
- **B.** Re-embed indexed documents and queries with compatible models
- **C.** Validate retrieval quality after rebuilding the index
- **D.** Change only the generator temperature
- **E.** Keep the old document vectors without validation

### 45. A team needs to expose trained models through a centralized inference service supporting multiple model backends. Which NVIDIA tool fits?

- **A.** NumPy
- **B.** cuDF
- **C.** Triton Inference Server
- **D.** cuML

### 46. You've created a deep learning model for recommendations and want to assess its performance with A/B testing. What's the rationale for this approach?

- **A.** A/B testing allows for a controlled comparison between two versions of the model, helping to identify the version that performs better.
- **B.** A/B testing methodologies integrate rationale and technical commentary from the designers of the deep learning model.
- **C.** A/B testing ensures that the deep learning model is robust and can handle different variations of input data.
- **D.** A/B testing helps in collecting comparative latency data to evaluate the performance of the deep learning model.

### 47. Which objective is commonly used to train an autoregressive language model?

- **A.** BLEU as the standard differentiable token loss
- **B.** Mean absolute error on token IDs
- **C.** Silhouette score
- **D.** Next-token cross-entropy loss

### 48. A profiler shows substantial time spent transferring pageable host buffers to a discrete GPU. Which technique can improve suitable asynchronous host-to-device transfers?

- **A.** Increase the tokenizer vocabulary
- **B.** Add more model layers
- **C.** Use pinned host memory
- **D.** Increase sampling temperature

### 49. Which dataset should remain untouched during hyperparameter selection to provide a final unbiased evaluation?

- **A.** Combined training and validation set during selection
- **B.** Training set
- **C.** Held-out test set
- **D.** Validation set

### 50. What is the primary benefit of exporting a supported model to ONNX? Select TWO answers.

- **A.** Guaranteed identical speed on all devices
- **B.** It enables supported models to be consumed by compatible inference engines
- **C.** Guaranteed elimination of all numerical errors
- **D.** A portable model representation for compatible runtimes
- **E.** Automatic collection of training labels

## Answer key and explanations

<details>
<summary>Open after completing the exam / Mở sau khi hoàn thành bài thi</summary>

### 1. Self-supervised learning — D

**EN:** The text itself supplies prediction targets.

**VI:** Dự đoán token tiếp theo là học tự giám sát: văn bản tự cung cấp token mục tiêu. Không có nhãn do người gán hay vòng tương tác nhận thưởng; đây cũng không phải phân cụm.

- **A:** No reward-driven interaction is specified.
- **B:** Manually assigned class labels are not needed.
- **C:** It does not predict next tokens.
- **D:** The text itself supplies prediction targets.

**Source:** [GENL-P01-003](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · fundamental

### 2. Perplexity — C

**EN:** Perplexity summarizes predictive uncertainty on the evaluated text.

**VI:** Với cùng văn bản đánh giá và tokenizer, perplexity thấp hơn thường cho thấy mô hình gán xác suất cao hơn cho các token quan sát được. Nó không bảo đảm đúng sự thật, ít VRAM hay đầu ra đa dạng hơn ở mọi cấu hình giải mã.

- **A:** Likelihood is not factual verification.
- **B:** Perplexity is not a hardware metric.
- **C:** Perplexity summarizes predictive uncertainty on the evaluated text.
- **D:** Decoding diversity depends on other settings.

**Source:** [GENL-P01-034](./nca-genl-practice-01.md) · Experimentation · intermediate

### 3. RLHF — B

**EN:** Preferences can train reward models or support preference optimization.

**VI:** So sánh phản hồi theo sở thích con người cung cấp tín hiệu alignment để huấn luyện reward model hoặc tối ưu sở thích trực tiếp. Nó không tạo kernel GPU, thay tokenization hay bảo đảm loại bỏ mọi thiên vị.

- **A:** Preferences are not hardware instructions.
- **B:** Preferences can train reward models or support preference optimization.
- **C:** Tokenization remains necessary.
- **D:** Human preferences may themselves contain bias.

**Source:** [GENL-P01-036](./nca-genl-practice-01.md) · Experimentation · intermediate

### 4. RAG evaluation — A, B

**EN:** Measures coverage of required relevant evidence. Measures alignment with the query.

**VI:** Context recall đo mức bao phủ bằng chứng liên quan cần thiết; response relevancy đo mức phù hợp của câu trả lời với truy vấn. Generator latency đo thời gian, GPU utilization đo sử dụng tài nguyên, throughput đo tốc độ xử lý; ba chỉ số này không trực tiếp đo chất lượng RAG.

- **A:** Measures coverage of required relevant evidence.
- **B:** Measures alignment with the query.
- **C:** Measures execution time.
- **D:** Measures resource use.
- **E:** Measures requests processed per unit time.

**Source:** [GENL-P02-005](./nca-genl-practice-02.md) · Experimentation · intermediate

### 5. Prompt learning — B, D

**EN:** Trains low-rank adapter parameters rather than original weights. Learns prompt embeddings while freezing base weights.

**VI:** LoRA với mô hình nền đóng băng chỉ học adapter hạng thấp; soft prompt tuning học embedding prompt trong khi giữ nguyên trọng số nền. Full fine-tuning và training from scratch cập nhật trọng số mô hình; thay bằng trọng số ngẫu nhiên làm mất kiến thức đã học.

- **A:** Updates the original model weights.
- **B:** Trains low-rank adapter parameters rather than original weights.
- **C:** Discards learned knowledge.
- **D:** Learns prompt embeddings while freezing base weights.
- **E:** Learns model weights from initialization.

**Source:** [GENL-P02-011](./nca-genl-practice-02.md) · Core Machine Learning and AI Knowledge · intermediate

### 6. Tokenization — D

**EN:** An embedding lookup maps discrete IDs to continuous representations.

**VI:** Token ID là mã rời rạc chỉ mục từ vựng; phép tra bảng embedding ánh xạ mã này sang vector số thực. Embedding không phải chuỗi văn bản gốc và ID không phải phân phối xác suất.

- **A:** They are numerical vectors.
- **B:** They have different representations.
- **C:** IDs are discrete identifiers.
- **D:** An embedding lookup maps discrete IDs to continuous representations.

**Source:** [GENL-P01-011](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · intermediate

### 7. NVIDIA cuDF — B

**EN:** It provides GPU-based DataFrame operations.

**VI:** cuDF cung cấp thao tác DataFrame trên GPU. spaCy xử lý NLP; TensorRT tối ưu suy luận; cuML cung cấp thuật toán học máy, không phải giao diện DataFrame chính.

- **A:** It provides NLP processing tools.
- **B:** It provides GPU-based DataFrame operations.
- **C:** It optimizes neural network inference.
- **D:** It focuses on machine learning algorithms.

**Source:** [GENL-P01-016](./nca-genl-practice-01.md) · Software Development · fundamental

### 8. RAD — D

**EN:** Iterative prototypes and feedback are central.

**VI:** Prototype lặp và phản hồi là cốt lõi.

- **A:** RAD values feedback
- **B:** This describes waterfall
- **C:** RAD favors adaptive planning
- **D:** Iterative prototypes and feedback are central

**Source:** [GENL-P04-003](./nca-genl-practice-04.md) · Software Development · fundamental

### 9. Classification metrics — D

**EN:** Recall for prohibited messages is zero.

**VI:** Dự đoán tất cả an toàn đạt accuracy 99% do mất cân bằng, nhưng recall của lớp nội dung bị cấm bằng 0. Accuracy tổng che giấu việc bỏ sót toàn bộ lớp thiểu số; vẫn tính được accuracy cho phân loại.

- **A:** Imbalance alone does not imply corruption.
- **B:** Accuracy is a classification metric.
- **C:** It misses all positive examples.
- **D:** Recall for prohibited messages is zero.

**Source:** [GENL-P01-042](./nca-genl-practice-01.md) · Data Analysis and Visualization · intermediate

### 10. Epoch calculation — A

**EN:** Each epoch has 12 batches; three epochs yield 36 updates.

**VI:** Mỗi epoch có 2.400 / 200 = 12 batch. Ba epoch, mỗi batch một lần cập nhật, cho 12 × 3 = 36 lần cập nhật. 7.200 là số lượt mẫu được xử lý; 12 chỉ là số cập nhật trong một epoch.

- **A:** Each epoch has 12 batches; three epochs yield 36 updates.
- **B:** This counts processed examples, not updates.
- **C:** This multiplies batch size by epochs.
- **D:** This is the count for one epoch.

**Source:** [GENL-P01-031](./nca-genl-practice-01.md) · Experimentation · intermediate

### 11. Embeddings — D

**EN:** Embedding models can encode meaning beyond exact word matches.

**VI:** Embedding có thể đặt các văn bản gần nghĩa gần nhau trong không gian vector, vượt qua giới hạn khớp từ khóa. Chúng không đảm bảo khôi phục nguyên văn hay vector giống hệt cho mọi câu diễn đạt lại; vẫn cần độ đo tương đồng.

- **A:** Dense embeddings do not guarantee lossless reconstruction.
- **B:** Retrieval still requires a ranking or similarity method.
- **C:** Similarity does not require identical vectors.
- **D:** Embedding models can encode meaning beyond exact word matches.

**Source:** [GENL-P01-005](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · fundamental

### 12. Red-teaming — B

**EN:** Red-teaming probes the model with adversarial inputs to reveal safety weaknesses and inform mitigation. It is not primarily a performance or model-scaling method; findings can also inform safety training data.

**VI:** Red-teaming kiểm thử mô hình bằng đầu vào đối kháng để phát hiện điểm yếu an toàn và hỗ trợ khắc phục. Đây không phải kỹ thuật tối ưu hiệu năng hoặc tăng kích thước mô hình; kết quả cũng có thể dùng để xây dựng dữ liệu huấn luyện an toàn.


**Source:** [GENL-P03-001](./nca-genl-practice-03.md) · Trustworthy AI · fundamental

### 13. Multi-head attention — B

**EN:** Heads can learn different relationships.

**VI:** Các head có thể học quan hệ khác nhau.

- **A:** Standard heads have distinct projections
- **B:** Heads can learn different relationships
- **C:** Order still needs positional information
- **D:** Head count alone does not determine parameter count

**Source:** [GENL-P04-005](./nca-genl-practice-04.md) · Core Machine Learning and AI Knowledge · intermediate

### 14. API reliability — C

**EN:** This handles transient failures while limiting retry storms.

**VI:** Thử lại có giới hạn, giãn thời gian chờ (backoff) và timeout giúp xử lý lỗi tạm thời mà tránh bão retry. Lặp vô hạn không chờ gây tải thêm; huấn luyện lại hoặc báo thành công dù lỗi không phù hợp.

- **A:** This can overload the service.
- **B:** Transport failures do not imply training defects.
- **C:** This handles transient failures while limiting retry storms.
- **D:** This hides failures.

**Source:** [GENL-P01-027](./nca-genl-practice-01.md) · Software Development · intermediate

### 15. Few-shot prompting — C

**EN:** Multiple demonstrations are supplied in context.

**VI:** Đưa ba ví dụ có nhãn vào ngữ cảnh là few-shot prompting. Zero-shot không có ví dụ; fine-tuning cập nhật tham số; distillation huấn luyện mô hình học sinh từ mô hình giáo viên.

- **A:** No parameters are updated.
- **B:** Zero-shot uses no demonstrations.
- **C:** Multiple demonstrations are supplied in context.
- **D:** No student is trained from a teacher.

**Source:** [GENL-P01-007](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · fundamental

### 16. Trustworthy AI principles — C, E

**EN:** Privacy protects personal information, and non-discrimination seeks to prevent unjust differential treatment. Conversational ability, latency and scalability are functionality or performance considerations.

**VI:** Privacy bảo vệ thông tin cá nhân, còn non-discrimination nhằm ngăn việc đối xử khác biệt bất công. Hội thoại, độ trễ và khả năng mở rộng là các đặc tính chức năng hoặc hiệu năng.


**Source:** [GENL-P03-004](./nca-genl-practice-03.md) · Trustworthy AI · fundamental

### 17. Transformer — C

**EN:** It blocks attention to subsequent positions.

**VI:** Causal attention mask chặn truy cập token tương lai khi huấn luyện decoder. Embedding biểu diễn token, LayerNorm chuẩn hóa kích hoạt, còn phép chiếu đầu ra tạo logits từ vựng.

- **A:** It represents token identities.
- **B:** It normalizes activations.
- **C:** It blocks attention to subsequent positions.
- **D:** It maps hidden states to vocabulary logits.

**Source:** [GENL-P01-004](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · intermediate

### 18. spaCy — D

**EN:** It provides these NLP pipeline components.

**VI:** spaCy cung cấp các thành phần pipeline NLP như tách token, gán nhãn ngôn ngữ và nhận diện thực thể. Matplotlib vẽ biểu đồ; cuDF xử lý bảng; NumPy tính toán mảng.

- **A:** It visualizes data.
- **B:** It handles tabular data.
- **C:** It handles numerical arrays.
- **D:** It provides these NLP pipeline components.

**Source:** [GENL-P01-022](./nca-genl-practice-01.md) · Software Development · fundamental

### 19. Overfitting — A

**EN:** The model fits training data increasingly well but generalizes worse.

**VI:** Training loss giảm nhưng validation loss tăng là dấu hiệu overfitting: mô hình khớp tập train tốt hơn nhưng tổng quát hóa kém hơn. Underfitting thường có lỗi cao ở cả hai tập; dấu hiệu này không tự chứng minh data leakage.

- **A:** The model fits training data increasingly well but generalizes worse.
- **B:** Training loss is improving while validation worsens.
- **C:** The pattern alone does not establish leakage.
- **D:** Rising validation loss suggests otherwise.

**Source:** [GENL-P01-029](./nca-genl-practice-01.md) · Experimentation · intermediate

### 20. RAG — D

**EN:** RAG supplies updated external evidence at inference time.

**VI:** RAG truy xuất chính sách mới và đưa vào prompt lúc suy luận, không cần cập nhật trọng số. Tăng số epoch, kích thước từ vựng hay temperature không tự cung cấp chính sách mới.

- **A:** This does not automatically supply current policies.
- **B:** Vocabulary size does not provide current facts.
- **C:** Sampling diversity does not update knowledge.
- **D:** RAG supplies updated external evidence at inference time.

**Source:** [GENL-P01-006](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · intermediate

### 21. LoRA — C

**EN:** Low-rank trainable updates adapt a largely frozen base model.

**VI:** LoRA đóng băng phần lớn mô hình nền và chỉ học các ma trận cập nhật hạng thấp, giảm số tham số cần huấn luyện. Chunking là chia tài liệu; greedy decoding là cách chọn token, không phải cách thích nghi trọng số.

- **A:** It updates the base model parameters.
- **B:** It prepares retrieval content rather than adapting weights.
- **C:** Low-rank trainable updates adapt a largely frozen base model.
- **D:** It selects output tokens without training.

**Source:** [GENL-P01-008](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · intermediate

### 22. Autoregressive generation — A

**EN:** Autoregressive models estimate a conditional next-token distribution given previous tokens. Sampling is one decoding method from that distribution, not sampling directly from the historical tokens; greedy decoding is also possible.

**VI:** Mô hình tự hồi quy ước lượng phân phối xác suất có điều kiện của token tiếp theo dựa trên token trước đó. Sampling là một cách chọn từ phân phối đó, không phải lấy mẫu trực tiếp từ các token lịch sử; cũng có thể dùng greedy decoding.


**Source:** [GENL-P03-019](./nca-genl-practice-03.md) · Core Machine Learning and AI Knowledge · fundamental

### 23. NVIDIA NeMo — B

**EN:** NeMo supports model development and customization.

**VI:** NVIDIA NeMo phục vụ phát triển và tùy biến mô hình, gồm fine-tuning hiệu quả tham số. TensorRT tối ưu suy luận; cuDF xử lý bảng; Triton phục vụ mô hình đã huấn luyện.

- **A:** TensorRT focuses on inference optimization.
- **B:** NeMo supports model development and customization.
- **C:** cuDF handles DataFrame operations.
- **D:** Triton serves trained models.

**Source:** [GENL-P02-015](./nca-genl-practice-02.md) · Software Development · fundamental

### 24. Visualization — C

**EN:** It displays paired numerical observations.

**VI:** Scatter plot biểu diễn từng cặp độ dài prompt và độ trễ, giúp quan sát quan hệ giữa hai biến số. Histogram chỉ cho phân phối một biến; biểu đồ tròn và bảng trung bình đơn lẻ không thể hiện đầy đủ các cặp quan sát.

- **A:** It hides individual relationships.
- **B:** It displays parts of a whole.
- **C:** It displays paired numerical observations.
- **D:** It does not show paired latency values.

**Source:** [GENL-P01-040](./nca-genl-practice-01.md) · Data Analysis and Visualization · fundamental

### 25. Sampling — C

**EN:** Lower temperature sharpens the distribution.

**VI:** Giảm temperature thường làm phân phối tập trung hơn vào token có điểm cao. Thao tác này không mở rộng cửa sổ ngữ cảnh, không cập nhật trọng số và không bảo đảm đúng sự thật.

- **A:** Sampling cannot guarantee truth.
- **B:** Context capacity is separate.
- **C:** Lower temperature sharpens the distribution.
- **D:** Decoding does not train weights.

**Source:** [GENL-P01-013](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · fundamental

### 26. Cosine similarity — B

**EN:** Cosine compares embedding directions.

**VI:** Cosine so sánh hướng vector nhúng.

- **A:** Hamming counts differing positions
- **B:** Cosine compares embedding directions
- **C:** Jaccard compares set overlap
- **D:** Euclidean can also compare embeddings but cosine is a common choice

**Source:** [GENL-P04-006](./nca-genl-practice-04.md) · Data Analysis and Visualization · intermediate

### 27. Central tendency — D

**EN:** The middle ranked value is robust to extreme observations.

**VI:** Median là giá trị ở giữa sau khi sắp xếp nên ít nhạy với vài yêu cầu cực chậm hơn mean. Maximum và range phụ thuộc trực tiếp vào các giá trị cực trị.

- **A:** Extreme values can shift it substantially.
- **B:** It is directly determined by the largest value.
- **C:** It depends on extremes.
- **D:** The middle ranked value is robust to extreme observations.

**Source:** [GENL-P01-039](./nca-genl-practice-01.md) · Data Analysis and Visualization · fundamental

### 28. Percentiles — B

**EN:** The percentile describes the upper boundary for most observations.

**VI:** Theo diễn giải phân vị thực nghiệm thông thường, p95 = 800 ms nghĩa là khoảng 95% yêu cầu hoàn tất trong 800 ms. Không có nghĩa mean bằng 800 ms, mọi yêu cầu mất 800 ms hay chỉ đo đúng 95 yêu cầu.

- **A:** A percentile is not a sample count.
- **B:** The percentile describes the upper boundary for most observations.
- **C:** Mean and percentile are different.
- **D:** The percentile does not describe each request.

**Source:** [GENL-P01-043](./nca-genl-practice-01.md) · Data Analysis and Visualization · intermediate

### 29. NGC Catalog — B

**EN:** Distributes GPU-optimized containers and other AI artifacts.

**VI:** NGC Catalog phân phối container tối ưu cho GPU cùng các artifact AI khác. Tokenizer đổi văn bản thành token; cuML triển khai thuật toán ML; NeMo Guardrails kiểm soát ứng dụng.

- **A:** Converts text into tokens.
- **B:** Distributes GPU-optimized containers and other AI artifacts.
- **C:** Implements classical ML algorithms.
- **D:** Provides application guardrails.

**Source:** [GENL-P02-021](./nca-genl-practice-02.md) · Software Development · fundamental

### 30. Privacy — D

**EN:** This reduces privacy risk and respects data-use requirements.

**VI:** Cần kiểm tra quyền và căn cứ sử dụng dữ liệu, đồng thời giảm thiểu hoặc che thông tin cá nhân không cần thiết trước fine-tuning. Công khai bản ghi thô, mặc định giữ mọi dữ liệu nhạy cảm hoặc xem truy cập công khai là đồng ý đều không phù hợp.

- **A:** This may expose personal information.
- **B:** Unnecessary retention increases exposure.
- **C:** Accessibility does not establish permission.
- **D:** This reduces privacy risk and respects data-use requirements.

**Source:** [GENL-P01-046](./nca-genl-practice-01.md) · Trustworthy AI · fundamental

### 31. Chunking — B

**EN:** Smaller meaningful chunks improve retrieval granularity.

**VI:** Chia tài liệu thành các đoạn có ý nghĩa giúp truy xuất ở mức chi tiết hơn, giảm nội dung không liên quan. Quantization đổi độ chính xác số học, temperature đổi lấy mẫu; xóa metadata và heading có thể làm mất tín hiệu truy xuất hữu ích.

- **A:** Quantization changes numerical precision, not chunk boundaries.
- **B:** Smaller meaningful chunks improve retrieval granularity.
- **C:** This can discard useful retrieval signals.
- **D:** This affects sampling rather than retrieval granularity.

**Source:** [GENL-P02-012](./nca-genl-practice-02.md) · Software Development · intermediate

### 32. Instruction-tuned LLM — D, E

**EN:** Instruction following enables zero-shot task adaptation. A general model can support multiple tasks.

**VI:** Làm theo hướng dẫn hỗ trợ thích nghi zero-shot. Một mô hình tổng quát hỗ trợ nhiều tác vụ.

- **A:** Instruction tuning may use supervised examples
- **B:** Latency and throughput depend on workload
- **C:** Interpretability is not guaranteed
- **D:** Instruction following enables zero-shot task adaptation
- **E:** A general model can support multiple tasks

**Source:** [GENL-P04-002](./nca-genl-practice-04.md) · Core Machine Learning and AI Knowledge · intermediate

### 33. Diffusion models — A

**EN:** Diffusion models learn to reverse a noise-adding process to generate samples. Transformer-based denoisers are possible (e.g., DiT); the defining characteristic is diffusion/denoising, not the backbone architecture.

**VI:** Diffusion học đảo ngược quá trình thêm nhiễu để sinh mẫu. Mạng khử nhiễu có thể dùng Transformer (ví dụ DiT); đặc trưng định nghĩa là quá trình diffusion/denoising, không phải kiến trúc backbone.


**Source:** [GENL-P03-008](./nca-genl-practice-03.md) · Core Machine Learning and AI Knowledge · fundamental

### 34. QKV — C

**EN:** Q expresses what information is sought.

**VI:** Q biểu diễn thông tin cần tìm.

- **A:** Q K V are projected representations, not position weights
- **B:** Scores depend jointly on Q and K
- **C:** Q expresses what information is sought
- **D:** V supplies content for the weighted sum

**Source:** [GENL-P04-020](./nca-genl-practice-04.md) · Core Machine Learning and AI Knowledge · intermediate

### 35. Batching latency trade-off — B

**EN:** Waiting can form larger batches but adds queue delay.

**VI:** Cho phép chờ lâu hơn có thể gom được batch lớn hơn để tăng thông lượng, nhưng cũng tăng độ trễ hàng đợi. Batching không tự cải thiện độ chính xác hay nén trọng số; tác động độ trễ còn phụ thuộc tải và cấu hình.

- **A:** Batching does not inherently improve accuracy.
- **B:** Waiting can form larger batches but adds queue delay.
- **C:** Batching does not compress weights.
- **D:** Latency depends on workload and configuration.

**Source:** [GENL-P02-002](./nca-genl-practice-02.md) · Experimentation · intermediate

### 36. Subword tokenization — B

**EN:** Subword tokenization represents rare words with reusable units, reducing OOV problems while balancing vocabulary and sequence length. A trained tokenizer typically has a fixed vocabulary; complete coverage depends on its design.

**VI:** Subword tokenization biểu diễn từ hiếm bằng các đơn vị tái sử dụng, giảm vấn đề OOV đồng thời cân bằng vocabulary và độ dài chuỗi. Tokenizer đã huấn luyện thường có vocabulary cố định; khả năng bao phủ hoàn toàn tùy thiết kế.


**Source:** [GENL-P03-024](./nca-genl-practice-03.md) · Software Development · fundamental

### 37. Ablation — A

**EN:** An ablation isolates the component contribution.

**VI:** Ablation so sánh có và không có reranker trong khi giữ các điều kiện khác cố định giúp đo đóng góp của thành phần đó. Đổi embedding cùng lúc hoặc dùng tập câu hỏi khác nhau tạo yếu tố nhiễu; training loss của generator không đo riêng tác dụng reranker.

- **A:** An ablation isolates the component contribution.
- **B:** This confounds effects.
- **C:** Different inputs reduce comparability.
- **D:** That does not isolate retrieval reranking.

**Source:** [GENL-P01-032](./nca-genl-practice-01.md) · Experimentation · intermediate

### 38. RAPIDS pipeline — A, B

**EN:** Can distribute suitable workloads across GPUs. Avoids unnecessary host-device transfers.

**VI:** Phân phối tác vụ phù hợp qua nhiều GPU khi được hỗ trợ và giữ dữ liệu trung gian tương thích trên GPU có thể cải thiện pipeline. Sao chép mọi kết quả về CPU thêm chi phí truyền; tắt song song GPU làm mất khả năng tăng tốc; chỉ nâng xung CPU không khai thác xử lý GPU.

- **A:** Can distribute suitable workloads across GPUs.
- **B:** Avoids unnecessary host-device transfers.
- **C:** Does not exploit GPU processing.
- **D:** Adds transfer overhead.
- **E:** Removes a key acceleration mechanism.

**Source:** [GENL-P02-013](./nca-genl-practice-02.md) · Data Analysis and Visualization · intermediate

### 39. Fairness — C

**EN:** Disaggregated evaluation helps identify sources of disparity.

**VI:** Bắt đầu bằng phân tích lỗi riêng theo nhóm và mức độ đại diện trong dữ liệu để tìm nguồn chênh lệch. Chỉ báo cáo accuracy gộp che giấu vấn đề; tăng temperature hay xóa toàn bộ nhóm không giải quyết đúng nguyên nhân.

- **A:** Aggregate metrics can hide disparities.
- **B:** This does not directly diagnose bias.
- **C:** Disaggregated evaluation helps identify sources of disparity.
- **D:** This may worsen representation and fairness.

**Source:** [GENL-P01-047](./nca-genl-practice-01.md) · Trustworthy AI · intermediate

### 40. Response relevancy and faithfulness — A

**EN:** Faithfulness evaluates whether claims are supported by the context.

**VI:** Faithfulness kiểm tra các khẳng định có được ngữ cảnh truy xuất hỗ trợ hay không, nên phát hiện ngoại lệ chính sách bị bịa. Một câu trả lời vẫn có thể liên quan tới câu hỏi nhưng thiếu căn cứ; latency và tokens/second chỉ đo hiệu năng.

- **A:** Faithfulness evaluates whether claims are supported by the context.
- **B:** An answer can be relevant while unsupported.
- **C:** Latency measures time.
- **D:** This measures generation throughput.

**Source:** [GENL-P02-010](./nca-genl-practice-02.md) · Experimentation · intermediate

### 41. Prompt injection — C, D

**EN:** Trust boundaries and authorization limit the impact of injected instructions. Least privilege limits the impact of malicious instructions.

**VI:** Nội dung truy xuất phải được coi là dữ liệu không đáng tin; kiểm soát truy cập ở ngoài mô hình và giới hạn quyền công cụ theo nguyên tắc tối thiểu. Độ tương đồng embedding không bảo đảm an toàn; tăng cửa sổ ngữ cảnh không ngăn lệnh độc hại.

- **A:** Retrieved content is not trusted authority.
- **B:** Relevance does not imply safety.
- **C:** Trust boundaries and authorization limit the impact of injected instructions.
- **D:** Least privilege limits the impact of malicious instructions.
- **E:** More context does not enforce authorization.

**Source:** [GENL-P01-048](./nca-genl-practice-01.md) · Trustworthy AI · advanced

### 42. BLEU — B

**EN:** BLEU is a traditional machine-translation metric using modified n-gram precision and a brevity penalty. It does not fully capture semantic quality or fluency; other metrics and human evaluation can complement it.

**VI:** BLEU là metric dịch máy truyền thống sử dụng độ chính xác n-gram đã điều chỉnh và hệ số phạt bản dịch quá ngắn. Nó không phản ánh đầy đủ ngữ nghĩa hoặc độ trôi chảy; có thể kết hợp metric khác và đánh giá con người.


**Source:** [GENL-P03-016](./nca-genl-practice-03.md) · Experimentation · fundamental

### 43. N-grams — D

**EN:** N-grams capture contiguous sequences of tokens, revealing common phrases and local patterns beyond individual word counts. They do not fully capture long-range semantic dependencies.

**VI:** N-gram biểu diễn chuỗi token liền kề, giúp phát hiện cụm từ phổ biến và mẫu cục bộ ngoài tần suất từ đơn. Chúng không biểu diễn đầy đủ quan hệ ngữ nghĩa dài hạn.


**Source:** [GENL-P03-017](./nca-genl-practice-03.md) · Data Analysis and Visualization · fundamental

### 44. RAG ingestion — B, C

**EN:** Similarity requires compatible vector spaces. Migration should be checked on representative queries.

**VI:** Mô hình embedding mới tạo không gian vector khác, nên phải nhúng lại tài liệu và truy vấn bằng các mô hình tương thích, rồi đánh giá chất lượng trên truy vấn đại diện. Thêm số 0, giữ nguyên vector cũ hoặc đổi temperature không bảo đảm tương thích.

- **A:** Matching shape does not align semantic spaces.
- **B:** Similarity requires compatible vector spaces.
- **C:** Migration should be checked on representative queries.
- **D:** This does not fix vector compatibility.
- **E:** The spaces may be incompatible.

**Source:** [GENL-P01-024](./nca-genl-practice-01.md) · Software Development · advanced

### 45. Triton — C

**EN:** It provides model serving across supported backends.

**VI:** Triton Inference Server phục vụ mô hình qua nhiều backend được hỗ trợ trong một dịch vụ suy luận. NumPy là thư viện mảng; cuDF và cuML chủ yếu phục vụ xử lý dữ liệu và học máy.

- **A:** It provides numerical array operations.
- **B:** It processes DataFrames.
- **C:** It provides model serving across supported backends.
- **D:** It implements ML algorithms.

**Source:** [GENL-P01-020](./nca-genl-practice-01.md) · Software Development · fundamental

### 46. A/B testing — A

**EN:** Controlled comparison on predefined metrics is the purpose.

**VI:** So sánh có kiểm soát theo chỉ số định trước là mục tiêu.

- **A:** Controlled comparison on predefined metrics is the purpose
- **B:** Designer commentary is not essential
- **C:** Robustness requires separate evaluation
- **D:** Latency is only one possible metric

**Source:** [GENL-P04-001](./nca-genl-practice-04.md) · Experimentation · fundamental

### 47. Loss — D

**EN:** It penalizes low probability assigned to the observed next token.

**VI:** Cross-entropy cho token tiếp theo phạt mô hình khi gán xác suất thấp cho token thực tế. BLEU là độ đo đánh giá, không phải hàm mất mát token khả vi tiêu chuẩn; MAE trên ID và Silhouette không phù hợp mục tiêu này.

- **A:** BLEU is primarily an evaluation metric.
- **B:** Token IDs are categorical, not ordinal targets.
- **C:** This evaluates clustering.
- **D:** It penalizes low probability assigned to the observed next token.

**Source:** [GENL-P01-014](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · intermediate

### 48. Pinned host memory — C

**EN:** Page-locked buffers can support efficient DMA and asynchronous copies.

**VI:** Pinned memory khóa trang bộ nhớ host, hỗ trợ DMA và các phép sao chép bất đồng bộ hiệu quả khi đáp ứng điều kiện phần cứng/runtime. Tăng từ vựng, số tầng hay temperature không xử lý cơ chế truyền dữ liệu host-to-device.

- **A:** Does not address transfer mechanics.
- **B:** Increases computation rather than improving transfers.
- **C:** Page-locked buffers can support efficient DMA and asynchronous copies.
- **D:** Affects generated token selection.

**Source:** [GENL-P02-006](./nca-genl-practice-02.md) · Software Development · intermediate

### 49. Dataset splits — C

**EN:** It is reserved for final evaluation.

**VI:** Tập test giữ riêng chỉ dùng cho đánh giá cuối sau khi chọn siêu tham số. Train dùng để học, validation dùng để lựa chọn; dùng test trong lựa chọn làm sai lệch ước lượng chất lượng cuối.

- **A:** It is not independent of development.
- **B:** It fits model parameters.
- **C:** It is reserved for final evaluation.
- **D:** It guides model selection.

**Source:** [GENL-P01-028](./nca-genl-practice-01.md) · Experimentation · fundamental

### 50. ONNX — B, D

**EN:** Compatible engines can import the standardized graph. ONNX supports interoperability across tools.

**VI:** ONNX biểu diễn mô hình theo đồ thị chuẩn, giúp runtime và engine tương thích nhập mô hình được hỗ trợ. Hai lợi ích là khả năng tương tác và tính di động; không bảo đảm cùng tốc độ trên mọi thiết bị, xóa mọi sai số số học hay tự thu thập nhãn.

- **A:** Runtime and hardware affect speed.
- **B:** Compatible engines can import the standardized graph.
- **C:** Conversion needs validation.
- **D:** ONNX supports interoperability across tools.
- **E:** ONNX is a model format.

**Source:** [GENL-P01-018](./nca-genl-practice-01.md) · Software Development · fundamental

</details>
