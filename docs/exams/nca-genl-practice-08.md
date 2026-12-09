# NCA-GENL Practice Exam 08 — Support Assistant Scenarios

Independent practice material — adapted from a user-supplied video transcript; not official NVIDIA exam questions.

**55 questions · 60 minutes · One correct answer per question · English/Vietnamese questions and explanations.**

Đề 08 biên tập từ đủ 55 câu trong bản chép lời video [Practice Exam 1 — Core Concept Learning](https://www.youtube.com/watch?v=009gsmDn99U) do người dùng cung cấp. Số 08 tiếp nối repository; video nguồn gọi bộ này là Practice Exam 1. Giữ thứ tự, mục tiêu kiến thức và chữ cái đáp án nguồn; chuẩn hóa lỗi nhận dạng tên công cụ, làm rõ giả định và sửa các lời giải khẳng định quá mức. Mỗi câu có liên kết mốc thời gian để đối chiếu. Nội dung được đọc từ bản chép lời, chưa xác minh trực tiếp hình/âm thanh video.

## Exam format and instructions

- Choose exactly one answer (A–D) for each question. Each question is worth one point; unanswered questions receive zero.
- Complete all 55 questions within 60 minutes. On the study page, answers remain hidden until submission; in this file, open the answer section only after finishing.
- A local practice target is **39/55 (70.9%)**. This is a study convention, not NVIDIA's official passing threshold or a guarantee of exam readiness. Review mistakes by domain before retaking.
- Questions start in English to match the exam language. Every question and option has a Vietnamese translation; use the translation button on each card to switch languages. Explanations are available in both languages.

Theo [trang chứng chỉ NVIDIA](https://www.nvidia.com/en-us/learn/certification/generative-ai-llm-associate/) (đối chiếu **2026-12-10**), kỳ thi có 50–60 câu trắc nghiệm, thời lượng 1 giờ, ngôn ngữ tiếng Anh. Bảng dưới giữ phân bố nguyên câu của video, chỉ xấp xỉ tỷ trọng chính thức; không khẳng định mọi câu, cách chấm hoặc phân bố này tái hiện đề thi thật.

| Domain | Official weight | Questions | This mock |
| :--- | ---: | ---: | ---: |
| Core Machine Learning and AI Knowledge | 30% | 1–16 (16) | 29.1% |
| Data Analysis | 14% | 17–24 (8) | 14.5% |
| Experimentation | 22% | 25–36 (12) | 21.8% |
| Software Development | 24% | 37–49 (13) | 23.6% |
| Trustworthy AI | 10% | 50–55 (6) | 10.9% |

Số mục tiêu `Obj` giữ theo bản chép lời để đối chiếu nguồn; không xác nhận đây là mã mục tiêu hiện hành do NVIDIA công bố. Các số liệu ticket, accuracy và kích thước model là tình huống minh họa.

## Questions

### 1. An associate trains a ticket-priority classifier. It scores 97% accuracy on the training data but 71% on the validation data. What is the MOST likely explanation?

**VI:** Một kỹ sư huấn luyện bộ phân loại mức ưu tiên của phiếu hỗ trợ (ticket). Mô hình đạt accuracy 97% trên tập huấn luyện nhưng chỉ 71% trên tập xác thực. Nguyên nhân nào có khả năng cao nhất?

- **A.** The validation set is too large, so random noise pulls its accuracy below the true value of the model. — Tập xác thực quá lớn nên nhiễu ngẫu nhiên kéo accuracy xuống thấp hơn giá trị thực của mô hình.
- **B.** The model is overfitting: it memorized the training tickets instead of learning patterns that generalize. — Mô hình bị quá khớp (overfitting): ghi nhớ ticket huấn luyện thay vì học các quy luật có khả năng khái quát.
- **C.** The learning rate is too low, so the model has not yet reached its best accuracy on the validation tickets. — Learning rate quá thấp nên mô hình chưa đạt accuracy tốt nhất trên ticket xác thực.
- **D.** The model is underfitting: it is too simple to capture the patterns in either the training or validation set. — Mô hình bị thiếu khớp (underfitting): quá đơn giản để nắm bắt quy luật trong cả tập huấn luyện lẫn tập xác thực.

### 2. A support team has 1,800 labelled, independent tickets drawn from a similar distribution, without customer-group or temporal constraints. It wants to compare two candidate classifiers before a final held-out test. Which approach should the associate use?

**VI:** Một nhóm hỗ trợ có 1.800 ticket đã gán nhãn, độc lập và được lấy từ phân phối tương tự nhau, không có ràng buộc chia theo nhóm khách hàng hoặc thời gian. Nhóm muốn so sánh hai bộ phân loại trước khi đánh giá cuối trên tập kiểm tra giữ riêng. Nên dùng cách nào?

- **A.** Split off 50 tickets as a test set and choose the model that scores higher on those 50 tickets. — Tách 50 ticket làm tập kiểm tra và chọn mô hình đạt điểm cao hơn trên 50 ticket đó.
- **B.** Train each model once on all 1,800 tickets and compare their accuracy on those same tickets. — Huấn luyện mỗi mô hình một lần trên toàn bộ 1.800 ticket và so accuracy ngay trên các ticket đó.
- **C.** Use stratified K fold cross-validation and compare the average score of each model across folds. — Dùng kiểm định chéo K-fold phân tầng (stratified K-fold) và so sánh điểm trung bình của mỗi mô hình qua các fold.
- **D.** Pick the model with more parameters, because larger models generalize better on small datasets. — Chọn mô hình có nhiều tham số hơn vì mô hình lớn khái quát tốt hơn trên tập dữ liệu nhỏ.

### 3. A team wants to pull product names, company names and dates out of incoming support emails before routing them. Which Python capability fits this task BEST?

**VI:** Một nhóm muốn trích xuất tên sản phẩm, tên công ty và ngày tháng từ email hỗ trợ đến trước khi định tuyến. Khả năng xử lý nào trong Python phù hợp nhất?

- **A.** spaCy named entity recognition, which labels spans of text as organizations, products and dates. — Nhận diện thực thể có tên (NER) của spaCy, gán nhãn các đoạn văn bản là tổ chức, sản phẩm và ngày tháng.
- **B.** NumPy linear algebra routines, which find the entities by computing matrix products on the email text. — Các phép đại số tuyến tính của NumPy, tìm thực thể bằng cách tính tích ma trận trên văn bản email.
- **C.** Keras image augmentation layers, which expand the email dataset before the entities are extracted. — Các lớp tăng cường dữ liệu ảnh của Keras, mở rộng tập email trước khi trích xuất thực thể.
- **D.** scikit-learn K means clustering, which groups emails by topic and returns each entity in the cluster. — Phân cụm K-means của scikit-learn, nhóm email theo chủ đề và trả về từng thực thể trong cụm.

### 4. Before building an LLM solution, a senior engineer asks for a quick, traditional baseline that classifies tickets into 12 categories. Which approach is MOST appropriate?

**VI:** Trước khi xây dựng giải pháp LLM, kỹ sư cấp cao yêu cầu một baseline truyền thống, triển khai nhanh để phân loại ticket vào 12 danh mục. Cách nào phù hợp nhất?

- **A.** Write a prompt for a chat model and use the reply wording as the ticket category without evaluation. — Viết prompt cho mô hình chat và dùng nội dung phản hồi làm danh mục ticket mà không đánh giá.
- **B.** Pretrain a new transformer language model from scratch on the full archive of past support tickets. — Tiền huấn luyện một mô hình ngôn ngữ Transformer mới từ đầu trên toàn bộ kho ticket hỗ trợ cũ.
- **C.** Fine-tune a 70-billion-parameter LLM with full-weight updates on the labelled support tickets. — Tinh chỉnh toàn bộ trọng số của LLM 70 tỷ tham số trên các ticket hỗ trợ đã gán nhãn.
- **D.** Build a scikit-learn pipeline with TF-IDF features and a logistic regression classifier on the tickets. — Xây dựng Pipeline trong scikit-learn với đặc trưng TF-IDF và bộ phân loại hồi quy logistic cho ticket.

### 5. A colleague asks why transformers replaced recurrent networks for processing long support conversations. Which explanation is MOST accurate?

**VI:** Một đồng nghiệp hỏi vì sao Transformer thay thế mạng hồi tiếp trong xử lý hội thoại hỗ trợ dài. Giải thích nào chính xác nhất?

- **A.** Transformers read tokens one at a time, which keeps a perfect memory of every earlier sentence. — Transformer đọc từng token một, nhờ đó ghi nhớ hoàn hảo mọi câu trước đó.
- **B.** Attention cost stays constant as the conversation grows, so transformers have no length limits. — Chi phí attention không đổi khi hội thoại dài thêm nên Transformer không có giới hạn độ dài.
- **C.** Self-attention directly links token positions and permits parallel processing of input positions during training and prefill. — Self-attention liên kết trực tiếp các vị trí token và cho phép xử lý song song các vị trí đầu vào khi huấn luyện và prefill.
- **D.** Transformers need no training data, because attention weights are fixed rules set by engineers. — Transformer không cần dữ liệu huấn luyện vì trọng số attention là các quy tắc cố định do kỹ sư đặt ra.

### 6. A team needs a model that labels each sentence of a ticket as complaint, question or praise and does not need to generate text. Which architecture family is the BEST fit?

**VI:** Một nhóm cần mô hình gán nhãn từng câu trong ticket là phàn nàn, câu hỏi hoặc lời khen, không cần sinh văn bản. Họ kiến trúc nào phù hợp nhất?

- **A.** A decoder-only model such as G P T, because causal attention gives the best sentence labels. — Mô hình chỉ có decoder như GPT vì causal attention cho nhãn câu tốt nhất.
- **B.** A diffusion model, because denoising steps let it pick the most likely label for each sentence. — Mô hình diffusion vì các bước khử nhiễu giúp chọn nhãn có khả năng cao nhất cho từng câu.
- **C.** An encoder to decoder model trained from scratch, because labelling needs a separate decoder stack. — Mô hình encoder–decoder huấn luyện từ đầu vì gán nhãn cần một khối decoder riêng.
- **D.** An encoder-only model such as BERT, with a classification head fine-tuned on labelled sentences. — Mô hình chỉ có encoder như BERT, với đầu phân loại được tinh chỉnh trên các câu đã gán nhãn.

### 7. A support chatbot varies its wording on repeated policy questions. With the model, prompt and serving setup held fixed, which decoding change most directly reduces sampling variability?

**VI:** Một chatbot hỗ trợ thay đổi cách diễn đạt khi được hỏi lặp lại cùng câu hỏi về chính sách. Giữ cố định mô hình, prompt và cấu hình phục vụ, thay đổi giải mã nào trực tiếp giảm biến thiên do lấy mẫu nhất?

- **A.** Lower the temperature, or use greedy decoding, for the policy-question requests. — Giảm temperature hoặc dùng giải mã tham lam (greedy decoding) cho các yêu cầu hỏi về chính sách.
- **B.** Increase top-p to 1.0 so that every token in the vocabulary can always be sampled. — Tăng top-p lên 1,0 để mọi token trong từ vựng luôn có thể được lấy mẫu.
- **C.** Raise the temperature to 1.5 so the model explores more answers before it decides. — Tăng temperature lên 1,5 để mô hình khám phá nhiều câu trả lời hơn trước khi quyết định.
- **D.** Raise the maximum number of new tokens so the model has room for a stable answer. — Tăng số token mới tối đa để mô hình có đủ chỗ tạo câu trả lời ổn định.

### 8. A team embeds 200,000 help articles with embedding model A. It proposes embedding user questions with model B, which was not jointly trained or aligned with A. What is the main problem?

**VI:** Một nhóm nhúng 200.000 bài hướng dẫn bằng mô hình embedding A. Nhóm đề xuất nhúng câu hỏi người dùng bằng mô hình B, vốn không được huấn luyện chung hoặc căn chỉnh với A. Vấn đề chính là gì?

- **A.** Questions must be embedded with a chat model, so neither embedding model is suitable for them. — Câu hỏi phải được nhúng bằng mô hình chat nên cả hai mô hình embedding đều không phù hợp.
- **B.** Model B vectors live in a different space, so questions and articles would not be comparable. — Vector của B nằm trong không gian khác nên không thể so sánh có ý nghĩa giữa câu hỏi và bài viết.
- **C.** Model B will be slower at search time, because a newer model always produces larger vectors. — B sẽ tìm kiếm chậm hơn vì mô hình mới hơn luôn tạo vector lớn hơn.
- **D.** Benchmarks never reflect retrieval quality, so model A will always outperform the newer model. — Benchmark không bao giờ phản ánh chất lượng truy xuất nên A sẽ luôn tốt hơn mô hình mới.

### 9. An associate is choosing an embedding model for retrieval over long troubleshooting guides. Which factor should be checked FIRST to avoid silently losing content?

**VI:** Một kỹ sư chọn mô hình embedding để truy xuất các hướng dẫn khắc phục sự cố dài. Cần kiểm tra yếu tố nào trước tiên để tránh mất nội dung mà không nhận ra?

- **A.** The model's chat template, because embedding models format documents as chat messages. — Chat template của mô hình vì mô hình embedding định dạng tài liệu thành tin nhắn chat.
- **B.** The model's temperature setting, because high values make the embeddings less accurate. — Thiết lập temperature vì giá trị cao làm embedding kém chính xác.
- **C.** The number of attention heads, because more heads always mean better retrieval accuracy. — Số attention head vì nhiều head hơn luôn đồng nghĩa truy xuất chính xác hơn.
- **D.** The maximum input length and the pipeline behavior when it is exceeded, since content may be truncated or the request rejected. — Độ dài đầu vào tối đa và cách pipeline xử lý khi vượt giới hạn, vì nội dung có thể bị cắt ngắn hoặc yêu cầu bị từ chối.

### 10. A chatbot must return every ticket summary as JSON with the keys issue, product and urgency, but it often adds extra prose. Which prompt change is MOST likely to fix this?

**VI:** Một chatbot phải trả mọi bản tóm tắt ticket dưới dạng JSON với các khóa issue, product và urgency, nhưng thường thêm văn bản ngoài JSON. Thay đổi prompt nào có khả năng khắc phục cao nhất?

- **A.** Raise the temperature so the model is less likely to repeat the prose it usually adds. — Tăng temperature để mô hình ít lặp lại phần văn bản thừa mà nó thường thêm.
- **B.** Remove the system prompt so that the model has fewer instructions that could conflict. — Bỏ system prompt để giảm số chỉ dẫn có thể mâu thuẫn nhau.
- **C.** State the exact JSON format and add one or two examples of correct output in the prompt. — Chỉ rõ định dạng JSON chính xác và thêm một hoặc hai ví dụ đầu ra đúng vào prompt.
- **D.** Ask the model to be more creative so it finds better ways to express the ticket summary. — Yêu cầu mô hình sáng tạo hơn để tìm cách diễn đạt bản tóm tắt ticket tốt hơn.

### 11. A support assistant answers refund questions that need several calculation steps, and it often skips a step. Which prompting technique is MOST likely to improve accuracy?

**VI:** Một trợ lý hỗ trợ trả lời câu hỏi hoàn tiền cần tính toán nhiều bước nhưng thường bỏ sót bước. Kỹ thuật prompting nào có khả năng cải thiện độ chính xác cao nhất?

- **A.** Use a structured, step-by-step calculation prompt and request a concise, checkable calculation summary with the answer. — Dùng prompt tính toán có cấu trúc theo từng bước và yêu cầu kèm bản tóm tắt phép tính ngắn gọn, có thể kiểm tra, cùng đáp án.
- **B.** Prompting the model to answer in one word so it cannot make arithmetic mistakes. — Yêu cầu mô hình trả lời bằng một từ để không thể mắc lỗi số học.
- **C.** Removing all examples so that the model relies only on what it learned in pretraining. — Bỏ mọi ví dụ để mô hình chỉ dựa vào kiến thức đã học khi tiền huấn luyện.
- **D.** Zero-shot prompting with a shorter instruction so the model has less text to process. — Dùng prompt zero-shot với chỉ dẫn ngắn hơn để mô hình xử lý ít văn bản hơn.

### 12. A company wants its support chatbot to answer from product manuals that change every week, with citations. Which approach fits BEST?

**VI:** Một công ty muốn chatbot hỗ trợ trả lời dựa trên tài liệu sản phẩm thay đổi hằng tuần, kèm dẫn nguồn. Cách nào phù hợp nhất?

- **A.** Pretraining a new model on the manuals so it can quote them without any retrieval step. — Tiền huấn luyện mô hình mới trên tài liệu để mô hình trích dẫn mà không cần truy xuất.
- **B.** Retrieval-augmented generation that retrieves relevant manual chunks and cites them. — Dùng sinh tăng cường truy xuất (RAG) để lấy các đoạn tài liệu liên quan và dẫn nguồn chúng.
- **C.** Full fine-tuning of the LLM on the manuals every week so the facts live in its weights. — Tinh chỉnh toàn bộ LLM trên tài liệu mỗi tuần để lưu kiến thức trong trọng số.
- **D.** A longer system prompt that tells the model to remember the latest manuals each week. — Dùng system prompt dài hơn yêu cầu mô hình ghi nhớ tài liệu mới nhất mỗi tuần.

### 13. When preparing manuals for a RAG index, an associate notices that answers are often cut off mid-procedure because steps are split across chunks. Which change is MOST appropriate?

**VI:** Khi chuẩn bị tài liệu cho chỉ mục RAG, một kỹ sư nhận thấy câu trả lời thường thiếu phần cuối của quy trình vì các bước bị chia sang nhiều chunk. Thay đổi nào phù hợp nhất?

- **A.** Use a higher LLM temperature so the model fills in the steps that were cut off. — Tăng temperature của LLM để mô hình tự điền các bước bị cắt.
- **B.** Remove all headings from the manuals so that chunks contain only procedure text. — Bỏ mọi heading để chunk chỉ chứa văn bản quy trình.
- **C.** Chunk along section boundaries and add some overlap between neighbouring chunks. — Chia chunk theo ranh giới mục và thêm một phần nội dung chồng lấn giữa các chunk liền kề.
- **D.** Embed each word separately so that no step can ever be split between two chunks. — Nhúng riêng từng từ để không bước nào có thể bị chia giữa hai chunk.

### 14. A support team wants a summarizer for chat transcripts that are longer than the model's context window. Which design should the associate propose?

**VI:** Một nhóm hỗ trợ muốn tóm tắt bản ghi chat dài hơn cửa sổ ngữ cảnh của mô hình. Nên đề xuất thiết kế nào?

- **A.** Summarize the transcript in chunks, then summarize those partial summaries (map-reduce). — Tóm tắt bản ghi theo từng chunk rồi tóm tắt các bản tóm tắt trung gian (map-reduce).
- **B.** Translate the transcript into another language so that it uses fewer tokens for the model. — Dịch bản ghi sang ngôn ngữ khác để mô hình dùng ít token hơn.
- **C.** Send the whole transcript anyway, because the model ignores tokens beyond its limit safely. — Vẫn gửi toàn bộ bản ghi vì mô hình bỏ qua an toàn các token vượt giới hạn.
- **D.** Increase the temperature so that the model compresses the transcript into fewer tokens. — Tăng temperature để mô hình nén bản ghi thành ít token hơn.

### 15. A RAG service stores 50 million embedding vectors and exact nearest-neighbour search is too slow. What should the team use?

**VI:** Một dịch vụ RAG lưu 50 triệu vector embedding và tìm láng giềng gần nhất chính xác quá chậm. Nhóm nên dùng gì?

- **A.** A spaCy pipeline that compares every query vector with every stored vector exactly. — Pipeline spaCy so sánh chính xác từng vector truy vấn với mọi vector đã lưu.
- **B.** An approximate nearest neighbour index such as HNSW or IVF in a vector database. — Chỉ mục tìm láng giềng gần nhất xấp xỉ (ANN) như HNSW hoặc IVF trong cơ sở dữ liệu vector.
- **C.** A relational table sorted by vector length, scanned from top to bottom per query. — Bảng quan hệ sắp theo độ dài vector, quét từ đầu đến cuối cho mỗi truy vấn.
- **D.** A larger embedding dimension, which makes the exact search finish much more quickly. — Embedding có số chiều lớn hơn để tìm kiếm chính xác hoàn thành nhanh hơn nhiều.

### 16. A senior engineer asks an associate to explain the main idea of the LoRA paper before the team adopts it. Which summary is CORRECT?

**VI:** Kỹ sư cấp cao yêu cầu giải thích ý tưởng chính của bài báo LoRA trước khi nhóm áp dụng. Tóm tắt nào đúng?

- **A.** It replaces fine-tuning with retrieval, so the model never needs any trainable parameters. — LoRA thay fine-tuning bằng retrieval nên mô hình không cần tham số có thể huấn luyện.
- **B.** It trains every weight of the model at a lower learning rate to avoid catastrophic forgetting. — LoRA huấn luyện mọi trọng số với learning rate thấp hơn để tránh quên thảm khốc.
- **C.** It removes attention layers with low rank so the model becomes smaller and faster to serve. — LoRA loại bỏ các lớp attention có hạng thấp để mô hình nhỏ hơn và phục vụ nhanh hơn.
- **D.** It freezes the pretrained weights and trains small low-rank matrices that represent the update. — LoRA đóng băng trọng số tiền huấn luyện và học các ma trận hạng thấp nhỏ để biểu diễn phần cập nhật.

### 17. An associate has 3 million support tickets with embeddings and wants to discover the main recurring issue themes without any labels. Which technique fits BEST?

**VI:** Một kỹ sư có embedding của 3 triệu ticket và muốn khám phá các chủ đề sự cố lặp lại chính mà không có nhãn. Kỹ thuật nào phù hợp nhất?

- **A.** Compute the mean ticket length per day and treat each day's average as one theme to investigate. — Tính độ dài ticket trung bình mỗi ngày và xem mỗi giá trị trung bình ngày là một chủ đề cần khảo sát.
- **B.** Cluster the embeddings, for example with K means, and inspect sample tickets from each cluster. — Phân cụm embedding, chẳng hạn bằng K-means, và đọc ticket mẫu từ từng cụm.
- **C.** Train a supervised classifier on the tickets, using the ticket IDs as the labels for each class. — Huấn luyện bộ phân loại có giám sát trên ticket, dùng ID ticket làm nhãn lớp.
- **D.** Run linear regression on the embeddings so the coefficients name the themes found in the tickets. — Chạy hồi quy tuyến tính trên embedding để các hệ số đặt tên cho chủ đề trong ticket.

### 18. A pandas analysis of a large ticket table now takes hours. The senior engineer wants it on a GPU without rewriting the code. What should the associate do?

**VI:** Phân tích bằng pandas trên một bảng ticket lớn hiện mất nhiều giờ. Kỹ sư cấp cao muốn chạy trên GPU mà không viết lại mã. Nên làm gì?

- **A.** Convert the table to a NumPy array, because NumPy runs automatically on any GPU. — Chuyển bảng thành mảng NumPy vì NumPy tự động chạy trên mọi GPU.
- **B.** Export the table to spaCy, which moves tabular analysis to the GPU automatically. — Xuất bảng sang spaCy để tự động chuyển phân tích dạng bảng lên GPU.
- **C.** Load the cuDF.pandas accelerator mode and run the existing pandas code unchanged. — Nạp chế độ tăng tốc cuDF.pandas và chạy mã pandas hiện có mà không sửa đổi.
- **D.** Rewrite the analysis in Keras so that every Data Frame operation runs on the GPU. — Viết lại phân tích bằng Keras để mọi phép toán DataFrame chạy trên GPU.

### 19. Only 2% of tickets are true escalations. A classifier that labels every ticket 'not an escalation' scores 98% accuracy. Which metric should the team use instead to judge escalation detection?

**VI:** Chỉ 2% ticket thực sự cần chuyển cấp xử lý (escalation). Bộ phân loại gán mọi ticket là không cần chuyển cấp vẫn đạt accuracy 98%. Nên dùng chỉ số nào thay thế để đánh giá khả năng phát hiện ticket cần chuyển cấp?

- **A.** Recall and precision for the escalation class, summarized with F1. — Recall và precision của lớp cần chuyển cấp, tổng hợp bằng F1.
- **B.** Mean squared error between the predicted and the true class labels. — Sai số bình phương trung bình giữa nhãn lớp dự đoán và nhãn thật.
- **C.** Overall accuracy on a larger test set of the same support tickets. — Accuracy tổng thể trên tập kiểm tra lớn hơn gồm cùng loại ticket hỗ trợ.
- **D.** R-squared of the classifier's predictions on the escalation class. — R² của dự đoán bộ phân loại trên lớp cần chuyển cấp.

### 20. Two summarization models are compared on support transcripts that come with reference summaries written by agents. Which metric is the standard automatic choice?

**VI:** Hai mô hình tóm tắt được so sánh trên các bản ghi hỗ trợ có bản tóm tắt tham chiếu do nhân viên viết. Chỉ số tự động thông dụng nào phù hợp?

- **A.** R-squared, which shows the variance in reference summaries explained by the model. — R², cho biết mức phương sai của bản tóm tắt tham chiếu được mô hình giải thích.
- **B.** BLEU, which measures recall of n-grams for classification tasks with references. — BLEU, đo recall của n-gram cho tác vụ phân loại có bản tham chiếu.
- **C.** Perplexity, which compares models with different tokenizers on the same reference. — Perplexity, so sánh các mô hình dùng tokenizer khác nhau trên cùng bản tham chiếu.
- **D.** ROUGE, which measures n-gram overlap between generated and reference summaries. — ROUGE, đo độ trùng khớp n-gram giữa bản tóm tắt sinh ra và bản tham chiếu.

### 21. A regression model predicts ticket resolution time. On the test set it gets an R-squared of −0.2. How should the associate interpret this?

**VI:** Một mô hình hồi quy dự đoán thời gian giải quyết ticket đạt R² = −0,2 trên tập kiểm tra. Nên diễn giải thế nào?

- **A.** The model is excellent, because negative R-squared values mean low error. — Mô hình rất tốt vì R² âm nghĩa là sai số thấp.
- **B.** The model explains 20% of the variance in resolution time on the test set. — Mô hình giải thích 20% phương sai thời gian giải quyết trên tập kiểm tra.
- **C.** Its squared error is greater than that of a constant prediction equal to the mean target value of this test set. — Sai số bình phương của mô hình lớn hơn cách luôn dự đoán bằng trung bình giá trị đích của chính tập kiểm tra này.
- **D.** The model's errors are normally distributed around a mean error of zero. — Sai số mô hình có phân phối chuẩn quanh sai số trung bình bằng 0.

### 22. During a supervised analysis, an associate finds that a new feature lifts validation accuracy from 81% to 99% overnight. What should the associate do FIRST?

**VI:** Trong phân tích có giám sát, một kỹ sư thấy đặc trưng mới làm accuracy xác thực tăng từ 81% lên 99% chỉ sau một đêm. Nên làm gì trước tiên?

- **A.** Check the feature for data leakage and raise the result with the senior engineer. — Kiểm tra đặc trưng có gây rò rỉ dữ liệu không và báo kết quả cho kỹ sư cấp cao.
- **B.** Deploy the model right away, because the improvement is large and clearly real. — Triển khai ngay vì cải thiện lớn và rõ ràng là thật.
- **C.** Remove the validation set and report the training accuracy to avoid confusion. — Bỏ tập xác thực và báo accuracy huấn luyện để tránh nhầm lẫn.
- **D.** Add more features of the same kind to push validation accuracy closer to 100%. — Thêm nhiều đặc trưng cùng loại để đẩy accuracy xác thực gần 100% hơn.

### 23. An associate must show how the distribution of first-response times differs across five support regions, including outliers. Which chart is MOST appropriate?

**VI:** Một kỹ sư cần trình bày phân phối thời gian phản hồi đầu tiên khác nhau ra sao giữa năm khu vực hỗ trợ, bao gồm các điểm ngoại lai. Biểu đồ nào phù hợp nhất?

- **A.** A single line chart of average response time by region. — Một biểu đồ đường thể hiện thời gian phản hồi trung bình theo khu vực.
- **B.** A pie chart of total response time contributed by region. — Biểu đồ tròn thể hiện tổng thời gian phản hồi đóng góp bởi từng khu vực.
- **C.** A scatter plot of region names against ticket ID number. — Biểu đồ phân tán giữa tên khu vực và ID ticket.
- **D.** Box plots of response time, one per region, side by side. — Các biểu đồ hộp (box plot) thời gian phản hồi, mỗi khu vực một hộp đặt cạnh nhau.

### 24. Tickets handled by the chatbot have higher satisfaction than tickets handled by agents. A manager concludes the chatbot causes higher satisfaction. What is the BEST response?

**VI:** Ticket do chatbot xử lý có mức hài lòng cao hơn ticket do nhân viên xử lý. Quản lý kết luận chatbot làm tăng mức hài lòng. Phản hồi nào phù hợp nhất?

- **A.** The conclusion is proven, because the satisfaction difference is large and consistent. — Kết luận đã được chứng minh vì chênh lệch mức hài lòng lớn và nhất quán.
- **B.** The chatbot may receive simpler tickets, a confounder; test with a randomized experiment. — Chatbot có thể nhận ticket đơn giản hơn, tạo biến gây nhiễu; cần kiểm tra bằng thực nghiệm ngẫu nhiên.
- **C.** The agents should copy the chatbot's wording, since wording explains the difference. — Nhân viên nên sao chép cách diễn đạt của chatbot vì cách diễn đạt giải thích chênh lệch.
- **D.** The difference must be noise, because chatbots cannot affect customer satisfaction. — Chênh lệch chắc chắn là nhiễu vì chatbot không thể ảnh hưởng mức hài lòng của khách hàng.

### 25. A team is assembling chat transcripts to fine-tune a support model. Many transcripts are near-copies of the same canned conversation. What should the associate do with them?

**VI:** Một nhóm tập hợp bản ghi chat để fine-tune mô hình hỗ trợ. Nhiều bản gần như là bản sao của cùng một hội thoại mẫu. Nên xử lý chúng thế nào?

- **A.** Translate the copies into other languages so they no longer count as duplicates. — Dịch các bản sao sang ngôn ngữ khác để chúng không còn được tính là trùng lặp.
- **B.** Keep every copy, because repeated examples always improve the fine-tuned model. — Giữ mọi bản sao vì ví dụ lặp luôn cải thiện mô hình fine-tune.
- **C.** Deduplicate them, for example with MinHash fuzzy matching, before fine-tuning. — Loại bỏ bản trùng, chẳng hạn bằng so khớp gần đúng MinHash, trước khi fine-tune.
- **D.** Move the copies into the test set so the evaluation includes common conversations. — Chuyển các bản sao sang tập kiểm tra để đánh giá có các hội thoại phổ biến.

### 26. An associate prepares supervised fine-tuning data for a chat model. How should the prompt to response pairs be formatted?

**VI:** Một kỹ sư chuẩn bị dữ liệu tinh chỉnh có giám sát cho mô hình chat. Nên định dạng các cặp prompt–response thế nào?

- **A.** Apply the base model's own chat template so roles and special tokens match. — Áp dụng chat template của chính mô hình nền để khớp vai trò và special token.
- **B.** Concatenate prompts and responses without separators to save context tokens. — Nối prompt và response không có dấu phân cách để tiết kiệm token ngữ cảnh.
- **C.** Use a different model's tokenizer because it produces fewer tokens per example. — Dùng tokenizer của mô hình khác vì tạo ít token hơn cho mỗi ví dụ.
- **D.** Convert all text to upper case so the tokenizer sees a smaller vocabulary. — Chuyển toàn bộ văn bản sang chữ hoa để tokenizer thấy bộ từ vựng nhỏ hơn.

### 27. On a single GPU, fine-tuning runs out of memory at a physical batch size of 64, but a micro-batch of 8 fits. How can the associate retain an effective batch size of 64 per optimizer update?

**VI:** Trên một GPU, quá trình fine-tune hết bộ nhớ với batch vật lý 64, nhưng micro-batch 8 vẫn vừa. Làm thế nào giữ batch hiệu dụng 64 cho mỗi lần cập nhật optimizer?

- **A.** Switch the model weights from BF16 to FP32 to stabilize memory. — Chuyển trọng số từ BF16 sang FP32 để ổn định bộ nhớ.
- **B.** Use a micro-batch of 8 with gradient accumulation over 8 steps. — Dùng micro-batch 8 và tích lũy gradient qua 8 bước.
- **C.** Raise the learning rate so that fewer examples fit in one batch. — Tăng learning rate để mỗi batch chứa ít ví dụ hơn.
- **D.** Disable checkpoints so the GPU memory is free for larger batches. — Tắt lưu checkpoint để giải phóng bộ nhớ GPU cho batch lớn hơn.

### 28. A team needs to adapt a 13-billion-parameter model to its support tone on a single GPU with limited memory. Which technique fits BEST?

**VI:** Một nhóm cần điều chỉnh mô hình 13 tỷ tham số theo giọng điệu hỗ trợ của mình trên một GPU có bộ nhớ hạn chế. Kỹ thuật nào phù hợp nhất?

- **A.** Full fine-tuning of every weight in FP32 with the Adam optimizer. — Fine-tune toàn bộ trọng số ở FP32 với optimizer Adam.
- **B.** Training a new 13-billion-parameter model from random weights. — Huấn luyện mô hình 13 tỷ tham số mới từ trọng số ngẫu nhiên.
- **C.** Continued pretraining on the entire public web in mixed precision. — Tiếp tục tiền huấn luyện trên toàn bộ web công khai với độ chính xác hỗn hợp.
- **D.** QLoRA: a 4-bit frozen base model with trainable LoRA adapters. — QLoRA: mô hình nền 4-bit đóng băng cùng các LoRA adapter có thể huấn luyện.

### 29. After fine-tuning on support data, a model handles tickets well but has lost much of its general writing ability. What is this called, and what helps?

**VI:** Sau fine-tuning trên dữ liệu hỗ trợ, mô hình xử lý ticket tốt nhưng mất phần lớn khả năng viết tổng quát. Hiện tượng này là gì và biện pháp nào có ích?

- **A.** Data leakage; move the support tickets from the training set into the test set. — Rò rỉ dữ liệu; chuyển ticket hỗ trợ từ tập huấn luyện sang tập kiểm tra.
- **B.** Underfitting; train for many more epochs at a much higher learning rate. — Thiếu khớp; huấn luyện thêm nhiều epoch với learning rate cao hơn nhiều.
- **C.** Catastrophic forgetting; use LoRA, a lower learning rate or mix in general data. — Quên thảm khốc (catastrophic forgetting); dùng LoRA, learning rate thấp hơn hoặc trộn thêm dữ liệu tổng quát.
- **D.** Hallucination; raise the temperature so the model recalls its general skills. — Ảo giác; tăng temperature để mô hình nhớ lại kỹ năng tổng quát.

### 30. A team collects human preference data to align its support assistant. Which collection method is MOST reliable?

**VI:** Một nhóm thu thập dữ liệu sở thích của con người để căn chỉnh trợ lý hỗ trợ. Cách thu thập nào đáng tin cậy nhất trong các lựa chọn?

- **A.** Let the model rate its own responses and keep only the ones it scores highest. — Để mô hình tự chấm phản hồi và chỉ giữ các phản hồi được nó chấm cao nhất.
- **B.** Ask each annotator to rate every response on a private 1 to 100 scale they choose. — Yêu cầu mỗi người gán nhãn chấm mọi phản hồi trên thang 1–100 riêng do họ tự chọn.
- **C.** Collect only responses that customers never complained about in the past year. — Chỉ thu thập phản hồi không từng bị khách hàng phàn nàn trong năm qua.
- **D.** Show annotators two responses to the same prompt and ask which one is better. — Cho người gán nhãn xem hai phản hồi cho cùng prompt và chọn phản hồi tốt hơn.

### 31. In RLHF, why is a KL-divergence penalty added when the policy model is optimized against the reward model?

**VI:** Trong RLHF, vì sao thêm khoản phạt KL-divergence khi tối ưu mô hình policy theo reward model?

- **A.** To keep the policy close to the SFT model so it doesn't exploit flaws in the reward model. — Giữ policy gần mô hình SFT để hạn chế khai thác các điểm yếu của reward model.
- **B.** To make the reward model learn faster by giving it more human comparisons in each batch. — Giúp reward model học nhanh hơn bằng cách thêm nhiều so sánh của con người vào mỗi batch.
- **C.** To compress the policy model so that it fits on a single GPU during the RL training phase. — Nén mô hình policy để vừa một GPU trong giai đoạn huấn luyện RL.
- **D.** To remove the need for human preference data by measuring divergence from the internet. — Loại bỏ nhu cầu dữ liệu sở thích con người bằng cách đo độ phân kỳ so với Internet.

### 32. An associate wants comparable scores for a base model and a fine-tuned model on MMLU and HellaSwag. Which tool and practice fit BEST?

**VI:** Một kỹ sư muốn có điểm số so sánh được giữa mô hình nền và mô hình fine-tune trên MMLU và HellaSwag. Công cụ và cách làm nào phù hợp nhất?

- **A.** Ask both models to rate their own answers and compare the average self-ratings. — Yêu cầu cả hai mô hình tự chấm câu trả lời và so điểm tự chấm trung bình.
- **B.** LM Evaluation Harness, with the same few-shot setting and prompt format for both. — Dùng LM Evaluation Harness với cùng thiết lập few-shot và định dạng prompt cho cả hai.
- **C.** A custom script for each model, each using its own preferred number of examples. — Dùng script riêng cho mỗi mô hình, mỗi script có số ví dụ riêng được ưu tiên.
- **D.** Compare training loss values, since lower training loss means higher MMLU scores. — So training loss vì training loss thấp hơn nghĩa là điểm MMLU cao hơn.

### 33. A team uses an LLM as a judge to compare two chatbot variants. The judge prefers whichever answer is shown first. What should the team do?

**VI:** Một nhóm dùng LLM làm giám khảo để so hai biến thể chatbot. Giám khảo thiên về đáp án được đưa ra trước. Nhóm nên làm gì?

- **A.** Swap the order of answers and average the results, then check against human ratings. — Đảo thứ tự đáp án và lấy trung bình kết quả, rồi đối chiếu với đánh giá con người.
- **B.** Raise the judge's temperature so that it picks the first answer less often by chance. — Tăng temperature của giám khảo để xác suất tình cờ chọn đáp án đầu giảm đi.
- **C.** Always place the variant they expect to win first so the judge confirms the result. — Luôn đặt biến thể được kỳ vọng thắng lên trước để giám khảo xác nhận kết quả.
- **D.** Stop using any evaluation, since automated judges can never provide useful signals. — Dừng mọi đánh giá vì giám khảo tự động không bao giờ cho tín hiệu hữu ích.

### 34. An associate tries a new reranker, a new chunk size and a new prompt at the same time, and answer quality improves. Which experimental practice was missing?

**VI:** Một kỹ sư đồng thời thử reranker mới, chunk size mới và prompt mới, rồi thấy chất lượng trả lời tăng. Thực hành thực nghiệm nào đã bị bỏ qua?

- **A.** Changing the random seed between runs so that each result looks a bit different. — Đổi random seed giữa các lần chạy để mỗi kết quả trông khác nhau một chút.
- **B.** Logging only the final answer quality score and deleting the per-run configs. — Chỉ lưu điểm chất lượng cuối và xóa cấu hình từng lần chạy.
- **C.** Running the experiment on a smaller evaluation set to make the results faster. — Chạy trên tập đánh giá nhỏ hơn để có kết quả nhanh hơn.
- **D.** Changing one variable at a time against a fixed baseline, or running an ablation. — Thay từng biến so với baseline cố định hoặc làm thí nghiệm loại bỏ thành phần (ablation).

### 35. Users complain that the support chatbot feels slow to start answering, although total generation time is acceptable. Which metric should the associate measure?

**VI:** Người dùng phàn nàn chatbot hỗ trợ bắt đầu trả lời chậm, dù tổng thời gian sinh vẫn chấp nhận được. Nên đo chỉ số nào?

- **A.** Total tokens generated per day across all users of the support chatbot. — Tổng số token sinh mỗi ngày cho tất cả người dùng chatbot.
- **B.** The training loss recorded at the final step of the fine-tuning job. — Training loss tại bước cuối của tác vụ fine-tuning.
- **C.** Time to first token (TTFT) at the expected number of concurrent users. — Thời gian đến token đầu tiên (TTFT) ở số người dùng đồng thời dự kiến.
- **D.** The number of parameters in the model divided by the number of GPUs. — Số tham số mô hình chia cho số GPU.

### 36. A team must choose a model format that it can export from PyTorch and run with different runtimes, including TensorRT. Which option supports this portability BEST?

**VI:** Một nhóm phải chọn định dạng mô hình có thể xuất từ PyTorch và chạy với nhiều runtime, bao gồm TensorRT. Lựa chọn nào hỗ trợ tính di động tốt nhất?

- **A.** Save only a Python pickle of the training loop so any runtime can replay it. — Chỉ lưu Python pickle của vòng lặp huấn luyện để runtime nào cũng có thể chạy lại.
- **B.** Export the model to ONNX, an open exchange format that TensorRT can import. — Xuất mô hình sang ONNX, định dạng trao đổi mở mà TensorRT có thể nhập.
- **C.** Keep the model in a notebook and copy the cells to each runtime when needed. — Giữ mô hình trong notebook và chép các cell sang từng runtime khi cần.
- **D.** Store the weights in a spreadsheet so that any tool can read the parameters. — Lưu trọng số trong bảng tính để mọi công cụ có thể đọc tham số.

### 37. A team wants an optimized, supported Llama endpoint with an OpenAI-compatible API running on its own GPUs within a day. Which component fits BEST?

**VI:** Một nhóm muốn có endpoint Llama được tối ưu và hỗ trợ, API tương thích OpenAI, chạy trên GPU của mình trong một ngày. Thành phần nào phù hợp nhất?

- **A.** An NVIDIA NIM microservice for that model, run as a container on the GPUs. — Microservice NVIDIA NIM cho mô hình đó, chạy dưới dạng container trên GPU.
- **B.** A custom CUDA server written from scratch to host the model on its own GPUs. — Máy chủ CUDA tùy chỉnh viết từ đầu để phục vụ mô hình trên GPU của nhóm.
- **C.** RAPIDS cuML, which hosts language models as scikit-learn style estimators. — RAPIDS cuML, phục vụ mô hình ngôn ngữ dưới dạng estimator kiểu scikit-learn.
- **D.** NeMo Curator, configured to serve the model behind an OpenAI-compatible API. — NeMo Curator, được cấu hình để phục vụ mô hình qua API tương thích OpenAI.

### 38. A 70-billion-parameter model must be served in FP16. Roughly how much GPU memory do the weights alone require?

**VI:** Một mô hình 70 tỷ tham số phải được phục vụ ở FP16. Chỉ riêng trọng số cần khoảng bao nhiêu bộ nhớ GPU?

- **A.** About 70 GB, because each parameter takes 1 byte in FP16. — Khoảng 70 GB vì mỗi tham số chiếm 1 byte ở FP16.
- **B.** About 280 GB, because each parameter takes 4 bytes in FP16. — Khoảng 280 GB vì mỗi tham số chiếm 4 byte ở FP16.
- **C.** About 140 GB, because each parameter takes 2 bytes in FP16. — Khoảng 140 GB vì mỗi tham số chiếm 2 byte ở FP16.
- **D.** About 35 GB, because FP16 stores two parameters in a byte. — Khoảng 35 GB vì FP16 lưu hai tham số trong một byte.

### 39. A team serves an ONNX intent classifier, a PyTorch reranker and a TensorRT-LLM model and wants one inference server for all three. Which component fits BEST?

**VI:** Một nhóm phục vụ bộ phân loại ý định ONNX, reranker PyTorch và mô hình TensorRT-LLM, muốn dùng một inference server cho cả ba. Thành phần nào phù hợp nhất?

- **A.** spaCy, which loads ONNX, PyTorch and TensorRT-LLM in one pipeline. — spaCy, nạp ONNX, PyTorch và TensorRT-LLM trong một pipeline.
- **B.** NeMo Guardrails, which hosts all three models as safety rails. — NeMo Guardrails, phục vụ cả ba mô hình dưới dạng safety rail.
- **C.** Weights and Biases, which serves models directly from logged runs. — Weights and Biases, phục vụ mô hình trực tiếp từ các lần chạy đã ghi lại.
- **D.** Triton Inference Server, which runs multiple framework backends. — Triton Inference Server, chạy nhiều backend framework.

### 40. A RAG chatbot sometimes answers from general knowledge when the retrieved manuals don't contain the answer. Which change BEST reduces this?

**VI:** Một chatbot RAG đôi khi trả lời bằng kiến thức tổng quát khi tài liệu truy xuất không có đáp án. Thay đổi nào giúp giảm điều này tốt nhất?

- **A.** Increase the temperature so the model explores beyond the retrieved manual chunks. — Tăng temperature để mô hình khám phá ngoài các đoạn tài liệu được truy xuất.
- **B.** Instruct the model to answer only from the context and to say when it doesn't know. — Chỉ dẫn mô hình chỉ trả lời từ ngữ cảnh và nói rõ khi không biết.
- **C.** Remove the retrieved context from the prompt so the model relies on its own training. — Bỏ ngữ cảnh truy xuất khỏi prompt để mô hình chỉ dựa vào kiến thức đã huấn luyện.
- **D.** Retrieve fewer chunks per question so the model has less context to choose from. — Truy xuất ít chunk hơn cho mỗi câu hỏi để mô hình có ít ngữ cảnh lựa chọn hơn.

### 41. A support chatbot forgets details the user gave earlier in a long conversation. What is the MOST likely cause?

**VI:** Một chatbot hỗ trợ quên chi tiết người dùng đã cung cấp ở đầu hội thoại dài. Nguyên nhân nào có khả năng cao nhất?

- **A.** The temperature is too low, so the model cannot recall earlier messages. — Temperature quá thấp nên mô hình không nhớ lại tin nhắn trước.
- **B.** The embedding model was changed, so earlier messages were re-embedded. — Mô hình embedding đã thay đổi nên tin nhắn trước được nhúng lại.
- **C.** The history sent with each request was trimmed to fit the context window. — Lịch sử gửi cùng từng yêu cầu đã bị cắt bớt để vừa cửa sổ ngữ cảnh.
- **D.** The model updates its weights during the chat and overwrites older turns. — Mô hình cập nhật trọng số trong khi chat và ghi đè các lượt cũ.

### 42. An application uses an OpenAI-compatible chat completion API. The target self-hosted NIM supports the same request fields, and authentication is already configured. What is the main minimum client change?

**VI:** Một ứng dụng dùng API chat completion tương thích OpenAI. NIM tự lưu trữ đích hỗ trợ cùng các trường yêu cầu, và xác thực đã được cấu hình. Thay đổi chính tối thiểu ở client là gì?

- **A.** Rewrite the application in C++ because NIM accepts only gRPC binary calls. — Viết lại ứng dụng bằng C++ vì NIM chỉ nhận lời gọi nhị phân gRPC.
- **B.** Point the client's base URL at the NIM endpoint and set the NIM model name. — Trỏ base URL của client đến endpoint NIM và đặt tên mô hình NIM.
- **C.** Retrain the model locally so that NIM can load the application's weights. — Huấn luyện lại mô hình cục bộ để NIM có thể nạp trọng số ứng dụng.
- **D.** Replace the client with spaCy, which is the only library that can call NIM. — Thay client bằng spaCy vì đây là thư viện duy nhất gọi được NIM.

### 43. An LLM endpoint has low GPU utilization because requests of different lengths wait for the whole batch to finish. Which serving technique addresses this?

**VI:** Một endpoint LLM có mức sử dụng GPU thấp vì các yêu cầu dài ngắn khác nhau phải chờ cả batch kết thúc. Kỹ thuật phục vụ nào giải quyết tình huống này?

- **A.** In-flight (continuous) batching, which adds new requests as others finish. — In-flight batching (continuous batching), thêm yêu cầu mới khi các yêu cầu khác hoàn thành.
- **B.** Static batching with a larger fixed batch size and a longer waiting timeout. — Static batching với batch cố định lớn hơn và thời gian chờ gom batch dài hơn.
- **C.** Serving one request at a time so that no request ever waits for another. — Phục vụ từng yêu cầu một để không yêu cầu nào chờ yêu cầu khác.
- **D.** Disabling the KV cache so that every token is recomputed in every request. — Tắt KV cache để tính lại mọi token trong mọi yêu cầu.

### 44. A team serves a model in FP16 and needs to cut memory use and cost while keeping accuracy acceptable. Which step should the associate try?

**VI:** Một nhóm phục vụ mô hình ở FP16, cần giảm bộ nhớ và chi phí nhưng giữ độ chính xác chấp nhận được. Nên thử bước nào?

- **A.** Convert the weights to FP32 so that each value uses more precise bits on the GPU. — Đổi trọng số sang FP32 để mỗi giá trị dùng nhiều bit chính xác hơn trên GPU.
- **B.** Turn off streaming so that each response is returned in a single larger block. — Tắt streaming để mỗi phản hồi được trả về trong một khối lớn.
- **C.** Raise the maximum context length so more requests are packed into each batch. — Tăng context length tối đa để đưa nhiều yêu cầu hơn vào từng batch.
- **D.** Quantize to FP8 or INT4 with TensorRT-LLM and re-check accuracy on an eval set. — Lượng tử hóa sang FP8 hoặc INT4 bằng TensorRT-LLM và đánh giá lại độ chính xác trên tập đánh giá.

### 45. In LLM inference, which phase mainly determines time to first token, and which mainly determines the delay between later tokens?

**VI:** Trong suy luận LLM, giai đoạn nào chủ yếu quyết định thời gian đến token đầu tiên và giai đoạn nào chủ yếu quyết định độ trễ giữa các token tiếp theo?

- **A.** Prefill determines time to first token; decode determines inter-token delay. — Prefill quyết định thời gian đến token đầu tiên; decode quyết định độ trễ giữa các token.
- **B.** Decode determines time to first token; prefill determines inter-token delay. — Decode quyết định thời gian đến token đầu tiên; prefill quyết định độ trễ giữa các token.
- **C.** Embedding lookup determines both, because it runs once for every output token. — Tra cứu embedding quyết định cả hai vì chạy một lần cho mỗi token đầu ra.
- **D.** Tokenization determines both, because the GPU waits for the tokenizer each time. — Tokenization quyết định cả hai vì GPU chờ tokenizer mỗi lần.

### 46. A team deploys a model with Triton Inference Server. Where does Triton expect the model files and their configuration?

**VI:** Một nhóm triển khai mô hình bằng Triton Inference Server. Triton yêu cầu đặt tệp mô hình và cấu hình ở đâu?

- **A.** In a Weights and Biases project that Triton downloads at each call. — Trong dự án Weights and Biases mà Triton tải xuống ở mỗi lần gọi.
- **B.** Inside a Python notebook that Triton runs from top to bottom. — Trong notebook Python mà Triton chạy từ đầu đến cuối.
- **C.** In a model repository, using numbered model-version directories and a model-level config.pbtxt when explicit configuration is required. — Trong model repository, dùng thư mục phiên bản mô hình dạng số và config.pbtxt ở cấp mô hình khi cần cấu hình tường minh.
- **D.** In a vector database, with each layer stored as an embedding row. — Trong cơ sở dữ liệu vector, mỗi layer lưu thành một hàng embedding.

### 47. An associate must watch GPU utilization, memory and temperature for a fleet of inference servers in Prometheus. Which tool should be used?

**VI:** Một kỹ sư cần theo dõi mức sử dụng GPU, bộ nhớ và nhiệt độ cho nhiều inference server trong Prometheus. Nên dùng công cụ nào?

- **A.** scikit-learn's metrics module, which collects utilization from each GPU. — Module metrics của scikit-learn, thu thập mức sử dụng từng GPU.
- **B.** NVIDIA DCGM with its exporter, which publishes GPU metrics for Prometheus. — NVIDIA DCGM cùng exporter, công bố số liệu GPU cho Prometheus.
- **C.** The LoRA rank setting, which reports GPU temperature during model serving. — Thiết lập rank của LoRA, báo nhiệt độ GPU khi phục vụ mô hình.
- **D.** spaCy's pipeline profiler, which records GPU memory for every inference call. — Pipeline profiler của spaCy, ghi lại bộ nhớ GPU cho mỗi lần suy luận.

### 48. A nightly job adds new support articles to the RAG index. One night the job reports success, but answers about new products are missing. Which monitoring would have caught this?

**VI:** Tác vụ hằng đêm thêm bài hỗ trợ mới vào chỉ mục RAG. Một đêm tác vụ báo thành công nhưng thiếu câu trả lời về sản phẩm mới. Cách giám sát nào có thể phát hiện tình trạng này?

- **A.** A higher LLM temperature, which makes the chatbot mention products more often. — Temperature LLM cao hơn để chatbot đề cập sản phẩm thường xuyên hơn.
- **B.** A larger embedding dimension, so the job cannot silently skip new documents. — Embedding có số chiều lớn hơn để tác vụ không thể âm thầm bỏ qua tài liệu mới.
- **C.** Disabling the job's logs, so that only successful runs are kept for review. — Tắt log tác vụ để chỉ giữ các lần chạy thành công cho việc xem xét.
- **D.** Checks on row counts and new-document counts per run, with an alert on sudden drops. — Kiểm tra số hàng và số tài liệu mới mỗi lần chạy, cảnh báo khi giảm đột ngột.

### 49. An associate writes a script that calls an LLM endpoint for 50,000 tickets. Which practice makes the script MOST robust?

**VI:** Một kỹ sư viết script gọi endpoint LLM cho 50.000 ticket. Thực hành nào giúp script hoạt động vững chắc nhất?

- **A.** Use timeouts and retries with exponential backoff, and keep the API key out of code. — Dùng timeout và retry với thời gian chờ tăng theo hàm mũ (exponential backoff), đồng thời không để API key trong mã.
- **B.** Catch every exception silently so that the script never stops on a failed request. — Bắt mọi ngoại lệ và bỏ qua im lặng để script không dừng khi yêu cầu thất bại.
- **C.** Hard-code the API key in the script so that it never fails to authenticate in runs. — Ghi cứng API key trong script để các lần chạy không bao giờ lỗi xác thực.
- **D.** Send all 50,000 tickets in one request so that the endpoint only has to answer once. — Gửi cả 50.000 ticket trong một yêu cầu để endpoint chỉ phải trả lời một lần.

### 50. A support chatbot shows the help articles it used under each answer so agents can check it. Which NVIDIA trustworthy AI principle does this MOST directly support?

**VI:** Một chatbot hỗ trợ hiển thị các bài hướng dẫn đã dùng dưới mỗi câu trả lời để nhân viên kiểm tra. Điều này trực tiếp hỗ trợ nguyên tắc AI đáng tin cậy nào của NVIDIA nhất?

- **A.** Safety and security: the model is protected from malicious use. — An toàn và bảo mật: mô hình được bảo vệ trước việc sử dụng độc hại.
- **B.** Transparency: people can see why the model answered as it did. — Minh bạch: mọi người có thể thấy cơ sở của câu trả lời từ mô hình.
- **C.** Privacy: personal data is kept safe and used within the law. — Quyền riêng tư: dữ liệu cá nhân được bảo vệ và sử dụng đúng pháp luật.
- **D.** Nondiscrimination: unfair bias in the model's output is reduced. — Không phân biệt đối xử: giảm thiên lệch bất công trong đầu ra mô hình.

### 51. A manager asks which four functions make up the core of the NIST AI Risk Management Framework. Which answer is CORRECT?

**VI:** Quản lý hỏi bốn chức năng cốt lõi của Khung quản lý rủi ro AI NIST (AI RMF) là gì. Đáp án nào đúng?

- **A.** Identify, Protect, Detect and Run. — Identify, Protect, Detect và Run — Nhận diện, Bảo vệ, Phát hiện và Vận hành.
- **B.** Plan, Build, Test and Release. — Plan, Build, Test và Release — Lập kế hoạch, Xây dựng, Kiểm thử và Phát hành.
- **C.** Govern, Map, Measure and Manage. — Govern, Map, Measure và Manage — Quản trị, Lập bản đồ bối cảnh, Đo lường và Quản lý.
- **D.** Collect, Clean, Train and Deploy. — Collect, Clean, Train và Deploy — Thu thập, Làm sạch, Huấn luyện và Triển khai.

### 52. A company wants to use recorded support chats to fine-tune a model. The chats were collected only to resolve customer issues. What is the MOST appropriate step?

**VI:** Một công ty muốn dùng bản ghi chat hỗ trợ để fine-tune mô hình. Các cuộc chat ban đầu chỉ được thu thập để giải quyết vấn đề khách hàng. Bước nào phù hợp nhất?

- **A.** Publish the chats as an open dataset so customers can see how they are used. — Công bố các cuộc chat thành dữ liệu mở để khách hàng thấy chúng được sử dụng ra sao.
- **B.** Train on the chats now and ask customers for permission after the launch. — Huấn luyện ngay và xin phép khách hàng sau khi ra mắt.
- **C.** Use the chats as they are, because the customers agreed to talk to support. — Dùng nguyên trạng vì khách hàng đã đồng ý nói chuyện với bộ phận hỗ trợ.
- **D.** Check that consent covers training, and remove or mask personal data first. — Kiểm tra sự đồng ý có bao gồm mục đích huấn luyện không, đồng thời loại bỏ hoặc che dữ liệu cá nhân trước.

### 53. A company wants its support chatbot to refuse off-topic requests, block jailbreak attempts and mask personal data in responses. Which NVIDIA tool is designed for this?

**VI:** Một công ty muốn chatbot hỗ trợ từ chối yêu cầu ngoài chủ đề, chặn nỗ lực jailbreak và che dữ liệu cá nhân trong phản hồi. Công cụ NVIDIA nào được thiết kế cho việc này?

- **A.** NeMo Guardrails, with input and output rails configured for the bot. — NeMo Guardrails, cấu hình input rail và output rail cho chatbot.
- **B.** NeMo Curator, with deduplication applied to each live user message. — NeMo Curator, áp dụng loại trùng cho từng tin nhắn trực tiếp của người dùng.
- **C.** RAPIDS cuDF, with Data Frame filters applied to each chatbot response. — RAPIDS cuDF, áp bộ lọc DataFrame lên từng phản hồi chatbot.
- **D.** TensorRT, with INT8 calibration to remove unsafe tokens from replies. — TensorRT, dùng hiệu chuẩn INT8 để loại token không an toàn khỏi phản hồi.

### 54. Several hospitals want to improve a shared support-triage model without moving their patient messages off their own sites. Which technology fits BEST?

**VI:** Nhiều bệnh viện muốn cải thiện mô hình phân loại ưu tiên hỗ trợ dùng chung mà không chuyển tin nhắn bệnh nhân ra khỏi cơ sở của mình. Công nghệ nào phù hợp nhất?

- **A.** Exporting all the messages to a public benchmark. — Xuất mọi tin nhắn lên một benchmark công khai.
- **B.** A higher sampling temperature during inference. — Tăng temperature lấy mẫu khi suy luận.
- **C.** Federated learning, for example with NVIDIA FLARE. — Học liên kết (federated learning), chẳng hạn với NVIDIA FLARE.
- **D.** A single central data lake holding every message. — Một data lake tập trung duy nhất chứa mọi tin nhắn.

### 55. A support-routing model has good overall accuracy, but customers who write in non-native English are misrouted far more often. What should the team do FIRST?

**VI:** Mô hình định tuyến hỗ trợ đạt accuracy tổng thể tốt nhưng khách hàng viết tiếng Anh không phải tiếng mẹ đẻ bị định tuyến sai thường xuyên hơn nhiều. Nhóm nên làm gì trước tiên?

- **A.** Use a larger model, because model size alone removes bias in routing decisions. — Dùng mô hình lớn hơn vì riêng kích thước mô hình đã loại bỏ thiên lệch trong quyết định định tuyến.
- **B.** Measure performance per group and add representative examples for that group. — Đo hiệu năng theo từng nhóm và bổ sung ví dụ đại diện cho nhóm đó.
- **C.** Remove the language field, which guarantees the model treats everyone equally. — Bỏ trường ngôn ngữ để bảo đảm mô hình đối xử bình đẳng với mọi người.
- **D.** Report the overall accuracy only, because it shows the model performs well. — Chỉ báo cáo accuracy tổng thể vì chỉ số này cho thấy mô hình hoạt động tốt.

## Answer key and explanations

<details>
<summary>Mở sau khi hoàn thành đề — đáp án và giải thích EN/VI</summary>

| Questions | Answers |
| :--- | :--- |
| 1–5 | 1: B · 2: C · 3: A · 4: D · 5: C |
| 6–10 | 6: D · 7: A · 8: B · 9: D · 10: C |
| 11–15 | 11: A · 12: B · 13: C · 14: A · 15: B |
| 16–20 | 16: D · 17: B · 18: C · 19: A · 20: D |
| 21–25 | 21: C · 22: A · 23: D · 24: B · 25: C |
| 26–30 | 26: A · 27: B · 28: D · 29: C · 30: D |
| 31–35 | 31: A · 32: B · 33: A · 34: D · 35: C |
| 36–40 | 36: B · 37: A · 38: C · 39: D · 40: B |
| 41–45 | 41: C · 42: B · 43: A · 44: D · 45: A |
| 46–50 | 46: C · 47: B · 48: D · 49: A · 50: B |
| 51–55 | 51: C · 52: D · 53: A · 54: C · 55: B |

### 1. Overfitting — B

**EN:** A large training/validation gap suggests overfitting when splits are representative and evaluation is correct. Underfitting usually performs poorly on both sets; distribution shift or split errors should also be checked in practice.

**VI:** Khoảng cách lớn giữa accuracy train (97%) và validation (71%) gợi ý overfitting, nếu hai tập đại diện cùng phân phối và không có lỗi chia dữ liệu. Underfitting thường cho kết quả kém trên cả hai tập; learning rate thấp không tự giải thích khoảng cách này.

**Source:** [Video Q1](https://www.youtube.com/watch?v=009gsmDn99U&t=103s) · Obj 1.1 · Core Machine Learning and AI Knowledge

### 2. Stratified cross-validation — C

**EN:** Stratified K-fold compares validation scores across folds while preserving class proportions. Fit preprocessing only within each training fold; grouped or temporal data needs an appropriate alternative split. Keep a separate final test set.

**VI:** Stratified K-fold giữ tỷ lệ lớp và so sánh điểm trung bình trên nhiều fold. Giả định các ticket độc lập; cùng khách hàng/hội thoại cần chia theo nhóm, dữ liệu thời gian cần cách chia phù hợp. Chỉ fit tiền xử lý trên training fold; giữ test riêng cho đánh giá cuối.

**Source:** [Video Q2](https://www.youtube.com/watch?v=009gsmDn99U&t=191s) · Obj 1.1 · Core Machine Learning and AI Knowledge

### 3. Named entity recognition — A

**EN:** NER labels typed text spans. Select or customize a spaCy pipeline with suitable entity labels; not every pretrained pipeline reliably recognizes products. Numerical arrays, image augmentation and document clustering do not directly label entities.

**VI:** NER gán loại cho từng đoạn văn bản, phù hợp trích xuất tổ chức, sản phẩm và ngày tháng. Cần chọn pipeline/ngôn ngữ hỗ trợ nhãn tương ứng hoặc huấn luyện thêm; không phải mọi model spaCy đều nhận diện tốt PRODUCT. NumPy, image augmentation và K-means không trực tiếp thực hiện NER.

**Source:** [Video Q3](https://www.youtube.com/watch?v=009gsmDn99U&t=280s) · Obj 1.2 · Core Machine Learning and AI Knowledge

### 4. Text classification baseline — D

**EN:** TF-IDF with logistic regression is a fast, measurable traditional baseline. Split first and fit TF-IDF only on training data. Pretraining or full 70B fine-tuning is excessive for this requirement.

**VI:** TF-IDF kết hợp logistic regression trong scikit-learn Pipeline là baseline phân loại văn bản nhanh, dễ đo. Chia dữ liệu trước và chỉ fit TF-IDF trên train. Pretraining hoặc full fine-tuning 70B tốn tài nguyên hơn nhiều; prompt chưa đánh giá không tạo baseline đáng tin cậy.

**Source:** [Video Q4](https://www.youtube.com/watch?v=009gsmDn99U&t=366s) · Obj 1.2 · Core Machine Learning and AI Knowledge

### 5. Transformer self-attention — C

**EN:** Self-attention directly links positions and parallelizes input processing during training and prefill. Autoregressive decoding remains sequential across generated tokens. Standard dense attention has quadratic pairwise cost in sequence length.

**VI:** Self-attention liên kết trực tiếp các vị trí và cho phép xử lý song song token đầu vào khi huấn luyện/prefill. Decode tự hồi quy vẫn sinh lần lượt. Dense attention chuẩn có chi phí theo cặp token O(n²), không có context vô hạn; trọng số được học từ dữ liệu.

**Source:** [Video Q5](https://www.youtube.com/watch?v=009gsmDn99U&t=454s) · Obj 1.3 · Core Machine Learning and AI Knowledge

### 6. Encoder-only classification — D

**EN:** An encoder-only model with a classification head is a direct fit for bidirectional sentence representations and labels. Decoder-only models can also classify, but generation is unnecessary here. Classification does not require a decoder stack.

**VI:** Encoder-only như BERT dùng ngữ cảnh hai chiều để tạo biểu diễn, rồi classification head dự đoán nhãn. Decoder-only cũng có thể phân loại, nhưng không phải lựa chọn trực tiếp nhất trong các phương án khi chỉ cần nhãn; không cần huấn luyện encoder-decoder từ đầu.

**Source:** [Video Q6](https://www.youtube.com/watch?v=009gsmDn99U&t=539s) · Obj 1.3 · Core Machine Learning and AI Knowledge

### 7. Decoding stability — A

**EN:** Lower sampling temperature or greedy decoding reduces sampling variation. Greedy chooses the most likely next token, but backend and numerical differences can still affect reproducibility. Output length does not directly control randomness.

**VI:** Giảm temperature khi sampling hoặc dùng greedy decoding giúp giảm biến thiên. Greedy chọn token xác suất cao nhất tại mỗi bước; không bảo đảm giống hệt trên mọi phần cứng, backend hay lịch batching. Top-p và temperature cao không giúp ổn định; giới hạn output chỉ kiểm soát độ dài.

**Source:** [Video Q7](https://www.youtube.com/watch?v=009gsmDn99U&t=623s) · Obj 1.3 · Core Machine Learning and AI Knowledge

### 8. Embedding compatibility — B

**EN:** Unaligned embedding models generally produce incompatible vector spaces, even at equal dimension. Use a compatible query/document encoder pair or migrate the corpus and query encoder together; jointly trained dual encoders are an exception to a same-model rule.

**VI:** Nếu A và B không được thiết kế cùng không gian truy xuất, query từ B không thể so sánh có ý nghĩa với corpus từ A, dù số chiều bằng nhau. Thường cần nhúng lại corpus khi đổi model; một số dual-encoder dùng hai encoder khác nhau nhưng được huấn luyện tương thích.

**Source:** [Video Q8](https://www.youtube.com/watch?v=009gsmDn99U&t=702s) · Obj 1.4 · Core Machine Learning and AI Knowledge

### 9. Embedding input limits — D

**EN:** Check the input token limit and truncation/error behavior. Chunk text to fit the embedding pipeline; not every service silently truncates. Some embedding models also require task-specific templates or prefixes.

**VI:** Kiểm tra giới hạn token và hành vi khi vượt giới hạn: pipeline có thể cắt ngắn hoặc báo lỗi. Chia chunk theo tokenizer/giới hạn của model; không mặc định mọi dịch vụ đều âm thầm truncate. Temperature là tham số sinh, số attention head không bảo đảm chất lượng retrieval.

**Source:** [Video Q9](https://www.youtube.com/watch?v=009gsmDn99U&t=787s) · Obj 1.4 · Core Machine Learning and AI Knowledge

### 10. Structured prompting — C

**EN:** Explicit JSON structure and examples are the best prompt changes among these choices. They improve compliance without guaranteeing validity; production systems should use supported schema constraints and parse/validate the result.

**VI:** Trong phạm vi thay đổi prompt, mô tả schema và thêm few-shot examples giúp giảm văn bản thừa. Không bảo đảm JSON hợp lệ: triển khai nên dùng structured output/schema nếu endpoint hỗ trợ, parse và validate kết quả. Tăng sáng tạo hoặc bỏ hướng dẫn không giải quyết định dạng.

**Source:** [Video Q10](https://www.youtube.com/watch?v=009gsmDn99U&t=863s) · Obj 1.5 · Core Machine Learning and AI Knowledge

### 11. Multi-step prompting — A

**EN:** A structured calculation prompt can help avoid skipped steps, with a concise calculation summary that can be checked. The effect depends on the model; use calculator/code verification for important arithmetic. A full visible reasoning trace is not required.

**VI:** Hướng dẫn giải theo từng bước có thể hỗ trợ phép tính nhiều bước, nhưng hiệu quả phụ thuộc model. Chỉ cần trả kết quả cùng các bước tính ngắn có thể kiểm tra; dùng calculator/code xác minh số học quan trọng. Không cần công khai toàn bộ suy luận nội bộ và prompting không bảo đảm tính đúng.

**Source:** [Video Q11](https://www.youtube.com/watch?v=009gsmDn99U&t=942s) · Obj 1.5 · Core Machine Learning and AI Knowledge

### 12. RAG and changing knowledge — B

**EN:** RAG retrieves current manuals and retains source metadata for citations. It requires index freshness and checks that passages support the answer. Fine-tuning alone does not reliably provide up-to-date, traceable facts.

**VI:** RAG truy xuất tài liệu hiện hành và lưu metadata dẫn nguồn, phù hợp manual đổi hàng tuần. Cần cập nhật index và kiểm tra nguồn thực sự hỗ trợ câu trả lời; RAG không tự bảo đảm đúng. Fine-tuning chủ yếu điều chỉnh hành vi, không thay kho tri thức cập nhật có thể truy vết.

**Source:** [Video Q12](https://www.youtube.com/watch?v=009gsmDn99U&t=1017s) · Obj 1.6 · Core Machine Learning and AI Knowledge

### 13. Structure-aware chunking — C

**EN:** Section-aware chunking and moderate overlap reduce boundary losses, but require evaluation against chunk size, duplication and retrieval quality. They do not guarantee every procedure stays intact; higher temperature cannot recover missing evidence reliably.

**VI:** Chunk theo cấu trúc và overlap vừa phải giúp giữ các bước ở ranh giới. Cần kiểm tra trên câu hỏi thực tế vì overlap tăng dữ liệu lặp và không bảo đảm giữ trọn mọi quy trình. Bỏ heading làm mất cấu trúc; tăng temperature dễ khiến model đoán thêm.

**Source:** [Video Q13](https://www.youtube.com/watch?v=009gsmDn99U&t=1093s) · Obj 1.6 · Core Machine Learning and AI Knowledge

### 14. Map-reduce summarization — A

**EN:** Map-reduce summarizes chunks and then combines the partial summaries within context limits. Reserve space for instructions and output, and check for information lost through summarization. Temperature does not enlarge the context window.

**VI:** Map-reduce tóm tắt từng chunk rồi tổng hợp, giúp xử lý transcript vượt context. Chừa token cho hướng dẫn và output, kiểm tra thông tin mất qua nhiều cấp tóm tắt. Đổi ngôn ngữ hoặc temperature không mở rộng context window.

**Source:** [Video Q14](https://www.youtube.com/watch?v=009gsmDn99U&t=1169s) · Obj 1.6 · Core Machine Learning and AI Knowledge

### 15. Approximate vector search — B

**EN:** ANN indexes such as HNSW or IVF trade retrieval recall against speed and memory at scale. Tune and evaluate their parameters on representative data. Increasing dimensions does not make an exhaustive scan cheaper.

**VI:** ANN như HNSW/IVF đánh đổi recall với latency/bộ nhớ để truy xuất quy mô lớn. Đo recall và hiệu năng, điều chỉnh tham số index trên dữ liệu đại diện. Quét chính xác hoặc tăng số chiều không giải quyết trực tiếp nút thắt.

**Source:** [Video Q15](https://www.youtube.com/watch?v=009gsmDn99U&t=1248s) · Obj 1.7 · Core Machine Learning and AI Knowledge

### 16. LoRA research — D

**EN:** LoRA freezes pretrained weights and learns low-rank update matrices, reducing trainable parameters and optimizer state. It does not remove attention layers or replace fine-tuning with retrieval.

**VI:** LoRA đóng băng trọng số gốc và huấn luyện các ma trận hạng thấp biểu diễn cập nhật. Giảm số tham số cần huấn luyện và trạng thái optimizer; không phải loại bỏ attention layer hoặc thay fine-tuning bằng retrieval.

**Source:** [Video Q16](https://www.youtube.com/watch?v=009gsmDn99U&t=1331s) · Obj 1.8 · Core Machine Learning and AI Knowledge

### 17. Unsupervised exploration — B

**EN:** Embedding clustering groups similar tickets without labels; inspect samples to interpret each cluster. Clusters are not automatically meaningful named topics. Regression requires a numerical target, while ticket IDs are not useful category labels.

**VI:** Clustering embedding là học không giám sát, nhóm ticket tương tự rồi đọc mẫu để đặt tên chủ đề. Đánh giá độ ổn định/chất lượng cụm; K-means không tự tạo nhãn ngữ nghĩa. ID ticket không phải nhãn có ý nghĩa, regression cần biến đích số.

**Source:** [Video Q17](https://www.youtube.com/watch?v=009gsmDn99U&t=1441s) · Obj 2.1 · Data Analysis

### 18. cuDF.pandas acceleration — C

**EN:** cuDF.pandas accelerates supported pandas operations on compatible GPUs, with CPU fallback for unsupported work. Measure end-to-end performance including transfers and fallback; unchanged code does not guarantee a speedup.

**VI:** cuDF.pandas có thể tăng tốc mã pandas trên GPU cho thao tác hỗ trợ và fallback CPU khi cần. Cần RAPIDS/GPU tương thích và đo end-to-end; chuyển dữ liệu/fallback có thể làm lợi ích nhỏ. NumPy không tự chạy GPU; spaCy/Keras không thay trực tiếp DataFrame engine.

**Source:** [Video Q18](https://www.youtube.com/watch?v=009gsmDn99U&t=1520s) · Obj 2.1 · Data Analysis

### 19. Imbalanced classification — A

**EN:** With rare positives, an all-negative model can have high accuracy while positive recall is zero. Positive-class precision, recall and F1 reveal escalation detection quality; choose trade-offs according to error costs.

**VI:** Với 2% positive, dự đoán tất cả negative vẫn đạt 98% accuracy nhưng recall positive bằng 0. Precision, recall và F1 cho lớp escalation phản ánh khả năng phát hiện; ưu tiên theo chi phí bỏ sót/báo nhầm. MSE/R² không phải lựa chọn chuẩn cho nhãn phân loại này.

**Source:** [Video Q19](https://www.youtube.com/watch?v=009gsmDn99U&t=1602s) · Obj 2.2 · Data Analysis

### 20. Summarization metrics — D

**EN:** ROUGE is a common reference-based summarization metric with precision, recall and F1 variants depending on implementation. It measures overlap rather than factual correctness or full semantic quality; complement it with human checks.

**VI:** ROUGE đo độ trùng khớp giữa summary sinh và reference; tùy biến thể có precision, recall, F1 hoặc longest common subsequence. Không xác nhận factuality hay chất lượng toàn diện, nên bổ sung đánh giá con người. BLEU thường gắn với dịch máy; không tùy tiện so perplexity giữa tokenizer khác nhau.

**Source:** [Video Q20](https://www.youtube.com/watch?v=009gsmDn99U&t=1677s) · Obj 2.2 · Data Analysis

### 21. Negative R-squared — C

**EN:** For a nonconstant target, R-squared equals 1 minus SSE/SST. A value of -0.2 means SSE is 1.2 times the error of predicting the test-set target mean. This does not compare against every deployable training-derived baseline or establish an error distribution.

**VI:** R² = 1 − SSE/SST; với SST > 0, R² = −0,2 nghĩa là SSE = 1,2 × SST. Mô hình kém hơn baseline hằng bằng trung bình giá trị đích của chính tập đánh giá. Không tự suy ra kém hơn mọi baseline dùng trung bình train hoặc suy ra phân phối lỗi.

**Source:** [Video Q21](https://www.youtube.com/watch?v=009gsmDn99U&t=1750s) · Obj 2.2 · Data Analysis

### 22. Data leakage — A

**EN:** An abrupt improvement warrants checking for target leakage, unavailable-at-inference features, split contamination or evaluation bugs before deployment. It is a warning sign, not proof of a specific cause.

**VI:** Cải thiện đột ngột cần kiểm tra feature chứa nhãn, thông tin tương lai hoặc chỉ có sau thời điểm dự đoán; báo người phụ trách. Đây là dấu hiệu cần điều tra, chưa đủ kết luận leakage. Không triển khai ngay hoặc thay validation bằng training score.

**Source:** [Video Q22](https://www.youtube.com/watch?v=009gsmDn99U&t=1824s) · Obj 2.3 · Data Analysis

### 23. Box plots — D

**EN:** Side-by-side box plots compare medians, interquartile ranges and points beyond the whiskers under a chosen convention. Flagged points are not automatically invalid. Means and pie charts conceal the relevant distributions.

**VI:** Box plot từng vùng cho thấy median, IQR và điểm ngoài whisker theo quy ước. Điểm bị đánh dấu không tự động là dữ liệu sai. Biểu đồ trung bình che độ phân tán; pie chart thể hiện tỷ trọng, không phù hợp so phân phối thời gian.

**Source:** [Video Q23](https://www.youtube.com/watch?v=009gsmDn99U&t=1899s) · Obj 2.4 · Data Analysis

### 24. Confounding and causality — B

**EN:** Ticket difficulty can affect both assignment and satisfaction, confounding the observational comparison. A properly designed randomized experiment helps estimate the causal effect. Correlation alone does not establish causation.

**VI:** Độ khó ticket có thể ảnh hưởng cả nơi xử lý lẫn satisfaction, tạo confounding. A/B ngẫu nhiên với tiêu chí đủ điều kiện và đo nhất quán giúp ước lượng tác động nhân quả. Chênh lệch quan sát đơn thuần chưa chứng minh chatbot gây kết quả tốt hơn.

**Source:** [Video Q24](https://www.youtube.com/watch?v=009gsmDn99U&t=1966s) · Obj 2.5 · Data Analysis

### 25. Fuzzy deduplication — C

**EN:** Fuzzy deduplication reduces near-copy redundancy. Group related duplicates before splitting so they cannot contaminate both training and evaluation sets; validate thresholds to avoid removing useful distinct examples.

**VI:** Fuzzy deduplication như MinHash phát hiện gần trùng, giảm lãng phí và ghi nhớ. Nhóm bản gần trùng trước khi chia để không rơi vào cả train và test; kiểm tra ngưỡng tránh xóa nhầm ví dụ khác nhau có ích. Dịch bản sao không loại bỏ nguồn trùng.

**Source:** [Video Q25](https://www.youtube.com/watch?v=009gsmDn99U&t=2088s) · Obj 3.1 · Experimentation

### 26. Chat templates — A

**EN:** Use the target model's tokenizer and chat template so roles, separators and special tokens match inference. Avoid adding special tokens twice to already formatted data. Arbitrary tokenizer substitution can break the representation.

**VI:** Dùng tokenizer và chat template phù hợp model đích để role, separator và special token nhất quán giữa fine-tuning và inference. Tránh thêm special token hai lần khi tokenize dữ liệu đã áp template. Nối thô hoặc đổi tokenizer tùy ý có thể phá cấu trúc hội thoại.

**Source:** [Video Q26](https://www.youtube.com/watch?v=009gsmDn99U&t=2169s) · Obj 3.1 · Experimentation

### 27. Gradient accumulation — B

**EN:** For one GPU, effective batch size is micro-batch size times accumulation steps: 8 times 8 equals 64. Normalize gradients appropriately and update once per cycle. This reduces per-pass activation memory but does not solve every source of OOM or guarantee identical behavior to a physical batch of 64.

**VI:** Với một GPU: effective batch = micro-batch × accumulation steps = 8 × 8 = 64. Chuẩn hóa gradient phù hợp, chỉ optimizer.step sau chu kỳ tích lũy; nhiều GPU nhân thêm world size. Không bảo đảm mọi hiệu ứng giống hệt batch vật lý 64 và không chữa OOM do riêng weights.

**Source:** [Video Q27](https://www.youtube.com/watch?v=009gsmDn99U&t=2240s) · Obj 3.2 · Experimentation

### 28. QLoRA — D

**EN:** QLoRA trains low-rank adapters through a frozen 4-bit base model, reducing memory relative to full fine-tuning. Fitting on one GPU still depends on available VRAM, sequence length, activation memory and micro-batch size.

**VI:** QLoRA giữ base model lượng tử hóa 4-bit đóng băng và huấn luyện LoRA adapter, giảm bộ nhớ so full fine-tuning. Vừa một GPU còn phụ thuộc VRAM, context, micro-batch và activation; 13B không tự bảo đảm vừa mọi GPU. FP32/full pretraining cần nhiều tài nguyên hơn.

**Source:** [Video Q28](https://www.youtube.com/watch?v=009gsmDn99U&t=2317s) · Obj 3.2 · Experimentation

### 29. Catastrophic forgetting — C

**EN:** Loss of general capabilities after narrow adaptation is catastrophic forgetting. Lower learning rates, suitable general-data mixing and parameter-efficient methods can help, but need regression evaluation and do not guarantee prevention.

**VI:** Mất kỹ năng tổng quát sau fine-tuning hẹp là catastrophic forgetting. Learning rate nhỏ, dữ liệu tổng quát trộn có kiểm soát và PEFT như LoRA có thể giảm rủi ro nhưng phải đo regression; LoRA không bảo đảm miễn nhiễm. Temperature không phục hồi trọng số đã thay đổi.

**Source:** [Video Q29](https://www.youtube.com/watch?v=009gsmDn99U&t=2392s) · Obj 3.2 · Experimentation

### 30. Preference annotation — D

**EN:** Pairwise judgments for the same prompt are practical preference data for reward modeling and DPO. Use a shared rubric, trained annotators and agreement checks; pairwise comparisons are not universally more reliable without these controls.

**VI:** So sánh cặp hai phản hồi cùng prompt phù hợp thu preference cho reward model/DPO. Cần rubric chung, hướng dẫn annotator và kiểm tra mức đồng thuận; pairwise không tự loại bỏ mọi thiên lệch. Model tự chấm không phải phản hồi con người; không có khiếu nại là tín hiệu thiếu.

**Source:** [Video Q30](https://www.youtube.com/watch?v=009gsmDn99U&t=2467s) · Obj 3.3 · Experimentation

### 31. RLHF KL penalty — A

**EN:** A KL penalty discourages the policy from drifting far from a reference, often the SFT model, helping limit reward exploitation and capability loss. It does not guarantee prevention of reward hacking, compress the model or replace preference data.

**VI:** KL penalty hạn chế policy đi quá xa reference policy, thường là model sau SFT. Giúp giảm reward hacking và suy giảm chất lượng nhưng không bảo đảm ngăn hết khai thác reward model. Không nén model, bổ sung preference hay thay human feedback.

**Source:** [Video Q31](https://www.youtube.com/watch?v=009gsmDn99U&t=2539s) · Obj 3.3 · Experimentation

### 32. Benchmark comparability — B

**EN:** LM Evaluation Harness supports consistent benchmark evaluation. Hold task versions, few-shot settings, prompt policy, model revisions and seeds fixed where applicable; apply model-appropriate chat templates consistently.

**VI:** LM Evaluation Harness giúp chạy benchmark nhất quán. Cố định dataset/task version, few-shot count, prompt policy, tokenizer/model revision và seed; dùng chat template phù hợp một cách nhất quán. Training loss hay self-rating không thay điểm MMLU/HellaSwag.

**Source:** [Video Q32](https://www.youtube.com/watch?v=009gsmDn99U&t=2609s) · Obj 3.4 · Experimentation

### 33. LLM judge position bias — A

**EN:** Swap answer order, aggregate judgments and compare a sample with human ratings to detect and reduce position bias. Keep a fixed rubric and inspect disagreements. Increasing temperature adds noise rather than reliably removing bias.

**VI:** Đảo thứ tự cặp đáp án, tổng hợp kết quả và đối chiếu đánh giá con người giúp phát hiện/giảm position bias. Cần rubric cố định và theo dõi bất đồng. Tăng temperature chỉ thêm nhiễu; cố đặt model mong muốn ở trước làm lệch phép so sánh.

**Source:** [Video Q33](https://www.youtube.com/watch?v=009gsmDn99U&t=2687s) · Obj 3.4 · Experimentation

### 34. Ablation experiments — D

**EN:** Change one variable at a time or ablate components against a fixed baseline to isolate contributions. Keep the evaluation set and relevant conditions fixed, record configurations and use repeated runs when needed to measure variability.

**VI:** Đổi từng biến so baseline hoặc làm ablation giúp tách đóng góp reranker, chunk size và prompt. Giữ cùng tập đánh giá, điều kiện tải và seed khi có thể, lưu cấu hình; nhiều lần chạy giúp đo biến thiên. Đổi nhiều yếu tố cùng lúc chỉ cho biết cả bundle cải thiện.

**Source:** [Video Q34](https://www.youtube.com/watch?v=009gsmDn99U&t=2763s) · Obj 3.5 · Experimentation

### 35. Time to first token — C

**EN:** TTFT measures the delay from request submission until the first token. Measure it at realistic concurrency and inspect latency percentiles. Total daily tokens and training loss do not measure initial response delay.

**VI:** TTFT đo từ gửi yêu cầu đến token đầu tiên. Đo dưới tải đồng thời dự kiến và xem p50/p95; tổng thời gian sinh hay token/ngày không trực tiếp đo cảm giác chờ bắt đầu. Tách queue, network và prefill để chẩn đoán.

**Source:** [Video Q35](https://www.youtube.com/watch?v=009gsmDn99U&t=2836s) · Obj 3.6 · Experimentation

### 36. ONNX portability — B

**EN:** ONNX represents a model graph for exchange between compatible tools. TensorRT import depends on supported operators, opsets and shapes; verify numerical quality after conversion. The format does not guarantee universal execution or equal speed.

**VI:** ONNX là định dạng trao đổi đồ thị giữa framework/runtime. TensorRT nhập đồ thị và operator được hỗ trợ; kiểm tra opset, dynamic shape, precision và kết quả sau chuyển đổi. Không bảo đảm mọi model chạy ở mọi runtime hoặc tốc độ giống nhau.

**Source:** [Video Q36](https://www.youtube.com/watch?v=009gsmDn99U&t=2911s) · Obj 3.7 · Experimentation

### 37. NVIDIA NIM — A

**EN:** For a supported model and compatible hardware, a NIM container provides a packaged inference service and compatible APIs. Check profile, memory and access requirements; deployment time depends on the environment.

**VI:** NIM cho model được hỗ trợ đóng gói inference service và API tương thích OpenAI, phù hợp triển khai nhanh. Xác nhận profile, GPU, bộ nhớ, quyền tải và cấu hình; không bảo đảm triển khai trong ngày ở mọi môi trường. Curator chuẩn bị dữ liệu, cuML phục vụ ML truyền thống.

**Source:** [Video Q37](https://www.youtube.com/watch?v=009gsmDn99U&t=3019s) · Obj 4.1 · Software Development

### 38. FP16 weight memory — C

**EN:** FP16 weights use 2 bytes per parameter: 70 billion times 2 is 140 billion bytes, or about 140 decimal GB (130.4 GiB). KV cache, activations, workspace and runtime overhead need additional memory.

**VI:** 70 × 10^9 tham số × 2 byte/tham số = 140 × 10^9 byte, khoảng 140 GB thập phân hoặc 130,4 GiB. Chỉ gồm weights FP16; cần thêm KV cache, activation, workspace và runtime overhead. Không dùng con số này làm tổng VRAM triển khai.

**Source:** [Video Q38](https://www.youtube.com/watch?v=009gsmDn99U&t=3098s) · Obj 4.1 · Software Development

### 39. Triton backends — D

**EN:** Triton supports multiple framework backends when installed and configured appropriately, including ONNX Runtime, PyTorch and TensorRT-LLM. Models need backend-compatible artifacts and configuration; the server does not automatically convert arbitrary models.

**VI:** Triton có nhiều backend như ONNX Runtime, PyTorch, TensorRT-LLM khi cài/cấu hình tương thích. Mỗi model cần artifact và cấu hình phù hợp; server không tự chuyển đổi mọi model. Guardrails kiểm soát tương tác; công cụ theo dõi experiment không thay serving stack.

**Source:** [Video Q39](https://www.youtube.com/watch?v=009gsmDn99U&t=3176s) · Obj 4.1 · Software Development

### 40. Grounded answers — B

**EN:** Context-only instructions plus an explicit insufficient-evidence response reduce unsupported answers. They do not guarantee grounding; evaluate retrieval, citation support and resistance to injected instructions.

**VI:** Chỉ dẫn trả lời theo context và cho phép nói không đủ thông tin giúp giảm câu trả lời thiếu căn cứ. Vẫn cần đánh giá retrieval, dẫn nguồn và chống prompt injection; chỉ dẫn không bảo đảm loại bỏ hallucination. Bỏ context hoặc tăng temperature không khắc phục thiếu bằng chứng.

**Source:** [Video Q40](https://www.youtube.com/watch?v=009gsmDn99U&t=3252s) · Obj 4.2 · Software Development

### 41. Conversation history — C

**EN:** In a basic chatbot, the application supplies conversation state. Trimming or summarizing history to fit the context window can lose earlier details. Ordinary inference does not update model weights, and temperature is not a memory setting.

**VI:** Trong chatbot cơ bản, ứng dụng phải cung cấp lại lịch sử hoặc quản lý trạng thái. Lịch sử bị cắt/tóm tắt để vừa context có thể mất chi tiết cũ. Temperature không điều khiển bộ nhớ và inference thông thường không cập nhật weights từ hội thoại.

**Source:** [Video Q41](https://www.youtube.com/watch?v=009gsmDn99U&t=3324s) · Obj 4.2 · Software Development

### 42. NIM API migration — B

**EN:** Given the stated compatibility and authentication assumptions, update the client base URL and requested model name. In a real migration also verify supported fields, streaming, tool calling, schemas, authentication and TLS.

**VI:** Nếu NIM hỗ trợ API/parameter ứng dụng dùng, thường đổi base_url và model là thay đổi chính. Kiểm tra authentication, TLS, schema, streaming, tool calling và tham số hỗ trợ; không khẳng định tương thích mọi API. Không cần retrain để đổi endpoint.

**Source:** [Video Q42](https://www.youtube.com/watch?v=009gsmDn99U&t=3396s) · Obj 4.2 · Software Development

### 43. Continuous batching — A

**EN:** Continuous batching schedules new requests as others complete, reducing idle batch slots in this scenario. Measure throughput and latency under representative load; low utilization can also arise from CPU or I/O bottlenecks.

**VI:** Continuous/in-flight batching thêm request mới khi request khác kết thúc, giảm khoảng trống so batch cố định trong tình huống này. Đo throughput và latency dưới tải đại diện; utilization thấp cũng có thể do CPU/I/O. Tắt KV cache gây tính lại, không giải quyết scheduling.

**Source:** [Video Q43](https://www.youtube.com/watch?v=009gsmDn99U&t=3471s) · Obj 4.3 · Software Development

### 44. Quantization evaluation — D

**EN:** Supported lower-precision formats can reduce weight memory and bandwidth demand. Re-evaluate quality, latency, throughput and total memory on compatible hardware and backends. KV cache and workspace remain separate memory costs.

**VI:** Precision thấp như FP8/INT4 có thể giảm bộ nhớ weights và băng thông; cần GPU/backend/model hỗ trợ và đánh giá lại chất lượng. Đo latency, throughput và tổng VRAM vì KV cache/workspace cũng đáng kể. FP32 tăng bộ nhớ; context dài thường tăng cache.

**Source:** [Video Q44](https://www.youtube.com/watch?v=009gsmDn99U&t=3550s) · Obj 4.3 · Software Development

### 45. Prefill and decode — A

**EN:** Prefill processes the prompt and contributes strongly to model-side TTFT; decode generates subsequent tokens and influences inter-token latency. End-to-end TTFT also includes queuing, networking and tokenization. Decode bottlenecks vary with workload and hardware.

**VI:** Khi chi phí ngoài model tương đương, prefill xử lý prompt và ảnh hưởng TTFT, decode sinh token tiếp theo và ảnh hưởng inter-token latency. TTFT end-to-end còn queue, network và tokenization; decode có thể bị giới hạn băng thông hoặc compute tùy workload/hardware.

**Source:** [Video Q45](https://www.youtube.com/watch?v=009gsmDn99U&t=3632s) · Obj 4.3 · Software Development

### 46. Triton model repository — C

**EN:** Triton loads artifacts from a model repository with numbered version subdirectories. A model-level config.pbtxt specifies configuration when needed; some backends can auto-generate supported minimal configuration, so hand-written configuration is not universally mandatory.

**VI:** Triton dùng model repository, thường mỗi model có thư mục tên model, thư mục version dạng số và config.pbtxt ở cấp model. Một số backend tự sinh cấu hình tối thiểu, nên config không luôn bắt buộc viết tay. Không lưu weights dưới dạng hàng embedding hay notebook chạy tuần tự.

**Source:** [Video Q46](https://www.youtube.com/watch?v=009gsmDn99U&t=3704s) · Obj 4.3 · Software Development

### 47. DCGM Exporter — B

**EN:** DCGM Exporter exposes supported GPU telemetry for Prometheus, including utilization, memory and temperature. Configure metrics and scraping appropriately. LoRA rank and model-scoring libraries are not fleet hardware monitors.

**VI:** DCGM Exporter công bố telemetry GPU cho Prometheus, theo dõi utilization, bộ nhớ và nhiệt độ trên thiết bị hỗ trợ. Cần cấu hình exporter, metric và scrape phù hợp; LoRA rank và scikit-learn metrics không phải giám sát phần cứng.

**Source:** [Video Q47](https://www.youtube.com/watch?v=009gsmDn99U&t=3779s) · Obj 4.4 · Software Development

### 48. Ingestion monitoring — D

**EN:** Track expected versus actual new-document and chunk/vector counts, successful upserts and freshness watermarks with anomaly alerts. Complement counts with content checks and retrieval probes against the serving index; successful job exit status is insufficient.

**VI:** Theo dõi document mới/đã xử lý, chunk/vector upsert thành công và watermark độ mới, cảnh báo khi lệch dự kiến. Count phát hiện bỏ sót nhưng chưa bảo đảm nội dung đúng; bổ sung truy vấn kiểm tra index phục vụ. Job exit code thành công không đủ.

**Source:** [Video Q48](https://www.youtube.com/watch?v=009gsmDn99U&t=3859s) · Obj 4.4 · Software Development

### 49. Robust endpoint clients — A

**EN:** Use bounded retries with backoff/jitter for transient failures, sensible timeouts and secure secret configuration. Respect Retry-After where provided; do not retry permanent errors indefinitely. Record failures and progress, and avoid duplicate side effects on retries.

**VI:** Timeout và retry có giới hạn với exponential backoff/jitter cho lỗi tạm thời, tôn trọng Retry-After. Không retry vô hạn lỗi cấu hình/xác thực; lưu trạng thái để tiếp tục, tránh tác dụng phụ trùng. Secret dùng biến môi trường/secret manager; không hard-code hay nuốt lỗi im lặng.

**Source:** [Video Q49](https://www.youtube.com/watch?v=009gsmDn99U&t=3934s) · Obj 4.5 · Software Development

### 50. Transparency — B

**EN:** Source references improve transparency by making supporting evidence inspectable. They must support the claim; citations do not expose all internal model decisions or independently guarantee safety, privacy or fairness.

**VI:** Dẫn nguồn hỗ trợ transparency vì người dùng kiểm tra được bằng chứng. Citation phải trỏ đúng và hỗ trợ kết luận; không bộc lộ đầy đủ cơ chế bên trong model hoặc tự bảo đảm privacy, fairness và an toàn.

**Source:** [Video Q50](https://www.youtube.com/watch?v=009gsmDn99U&t=4042s) · Obj 5.1 · Trustworthy AI

### 51. NIST AI RMF — C

**EN:** The AI RMF Core functions are Govern, Map, Measure and Manage. They interact throughout the AI lifecycle rather than forming a mandatory linear sequence.

**VI:** Bốn chức năng NIST AI RMF là Govern, Map, Measure, Manage. Chúng liên kết xuyên vòng đời, không nhất thiết là bốn bước tuyến tính. Các bộ từ còn lại không phải bốn chức năng AI RMF.

**Source:** [Video Q51](https://www.youtube.com/watch?v=009gsmDn99U&t=4115s) · Obj 5.1 · Trustworthy AI

### 52. Training data permissions — D

**EN:** Check that the training purpose is permitted under applicable consent, other legal bases and organizational policy, and minimize or mask personal information before processing. Support participation is not blanket training permission; masking alone does not guarantee anonymization.

**VI:** Kiểm tra quyền dùng dữ liệu huấn luyện, gồm consent khi được yêu cầu hoặc cơ sở pháp lý/chính sách áp dụng; tối thiểu hóa và loại/mask dữ liệu cá nhân trước xử lý. Đồng ý nhận hỗ trợ không mặc nhiên cho phép training. Masking không tự bảo đảm ẩn danh hay mọi nghĩa vụ.

**Source:** [Video Q52](https://www.youtube.com/watch?v=009gsmDn99U&t=4180s) · Obj 5.2 · Trustworthy AI

### 53. NeMo Guardrails — A

**EN:** Configured NeMo Guardrails rails and detector integrations support topic controls, jailbreak detection and PII masking. Configure relevant integrations and evaluate failure rates; no rail guarantees complete protection. Dataset preparation and quantization do not substitute for these controls.

**VI:** NeMo Guardrails hỗ trợ cấu hình input/output rails và tích hợp detector cho topic control, jailbreak, PII. Cần bật rail/dịch vụ và kiểm thử false positive/negative; chỉ cài thư viện không tự chặn mọi tấn công. Curator, cuDF và quantization không thay lớp kiểm soát này.

**Source:** [Video Q53](https://www.youtube.com/watch?v=009gsmDn99U&t=4252s) · Obj 5.3 · Trustworthy AI

### 54. Federated learning — C

**EN:** Federated learning, supported by NVIDIA FLARE, trains across sites without centralizing raw messages. Shared updates can still leak information; consider access control, secure aggregation and differential privacy according to the threat model.

**VI:** Federated learning như NVIDIA FLARE huấn luyện tại các site, chia sẻ cập nhật thay vì gom dữ liệu thô. Cập nhật vẫn có thể rò rỉ thông tin; cần xác thực, kiểm soát truy cập, cân nhắc secure aggregation/differential privacy theo threat model. Dữ liệu thô ở lại không bảo đảm privacy tuyệt đối.

**Source:** [Video Q54](https://www.youtube.com/watch?v=009gsmDn99U&t=4332s) · Obj 5.3 · Trustworthy AI

### 55. Group-level evaluation — B

**EN:** Measure errors by language group, investigate labels and representation, add suitable representative examples and re-evaluate on held-out data. Overall accuracy and removing the language field can hide disparities; neither a larger model nor more data alone guarantees fairness.

**VI:** Đo precision/recall/F1 hoặc misrouting theo nhóm ngôn ngữ, kiểm tra tính đại diện, bổ sung dữ liệu phù hợp và đánh giá lại trên holdout. Rà nhãn và nguyên nhân sai; thêm dữ liệu không bảo đảm xóa mọi bias. Accuracy tổng và bỏ trường ngôn ngữ có thể che chênh lệch.

**Source:** [Video Q55](https://www.youtube.com/watch?v=009gsmDn99U&t=4395s) · Obj 5.4 · Trustworthy AI

</details>

## Editorial notes and references

Đối chiếu ngày **2026-12-10**. Các nguồn dưới hỗ trợ phần hiệu chỉnh; video/bản chép lời là nguồn tình huống, không phải tài liệu thi chính thức.

- [NVIDIA certification overview](https://www.nvidia.com/en-us/learn/certification/generative-ai-llm-associate/): định dạng và tỷ trọng 5 miền kiến thức.
- [Hugging Face — Generation strategies](https://huggingface.co/docs/transformers/main/en/generation_strategies): greedy decoding chọn token có xác suất cao nhất (Q7). Khả năng tái lập giữa môi trường cần được kiểm tra riêng.
- [LoRA paper](https://arxiv.org/abs/2106.09685) và [QLoRA paper](https://arxiv.org/abs/2305.14314): base weights đóng băng, low-rank updates và base lượng tử hóa; mức VRAM còn phụ thuộc cấu hình (Q16, Q28–29).
- [NVIDIA NIM API reference](https://docs.nvidia.com/nim/large-language-models/latest/api-reference.html): API tương thích OpenAI ở phạm vi được hỗ trợ; kiểm tra từng tính năng khi chuyển endpoint (Q37, Q42).
- [Triton model configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton-inference-server-2580/user-guide/docs/user_guide/model_configuration.html): một số backend hỗ trợ auto-generated configuration, nên không mặc định mọi model cần tự viết config.pbtxt (Q46).
- [NeMo Guardrails — Guardrail types](https://docs.nvidia.com/nemo/guardrails/latest/about/rail-types.html): các loại rail và vị trí áp dụng; hiệu lực phụ thuộc cấu hình và detector (Q53).

Lưu ý thực hành bổ sung: TF-IDF/scaler chỉ fit trong training fold; nhóm gần trùng không được rơi vào cả train và test; R² âm so với trung bình của tập đang đánh giá; FP16 weights dùng GB thập phân và chưa gồm KV cache; federated learning không tự bảo đảm không rò rỉ qua cập nhật model. Các kỹ thuật và thư viện là nội dung ôn theo transcript, không phải cam kết đều xuất hiện trong đề thi thật.
