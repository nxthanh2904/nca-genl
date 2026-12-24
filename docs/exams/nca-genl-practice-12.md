# NCA-GENL Practice Exam 12 — AI in Publishing and Newsrooms

Đề song ngữ Anh–Việt gồm **55 câu một đáp án** trong **60 phút**. [Tải dữ liệu JSON](./nca-genl-practice-12.json).

## Hướng dẫn làm bài

- Chọn một phương án A–D cho mỗi câu. Mỗi câu đúng được 1 điểm. Câu bỏ trống được 0 điểm.
- Trên trang học tập, dùng nút dịch của từng câu để đổi ngôn ngữ. Nộp bài để xem điểm và lời giải. Khi làm trên Markdown, mở phần đáp án cuối đề sau khi hoàn thành.
- Mục tiêu tự luyện theo video là **39/55 (70,9%)**. Hãy dùng mã mục tiêu bên cạnh từng đáp án để ôn lại các câu sai.

| Miền kiến thức | Câu hỏi | Tỷ lệ trong đề |
| :--- | ---: | ---: |
| Core Machine Learning and AI Knowledge | 1–16 (16) | 29,1% |
| Data Analysis | 17–24 (8) | 14,5% |
| Experimentation | 25–36 (12) | 21,8% |
| Software Development | 37–49 (13) | 23,6% |
| Trustworthy AI | 50–55 (6) | 10,9% |

## Nguồn và hiệu chỉnh

Đề 12 biên soạn từ bản chép lời **Practice Exam 7** của **Core Concept Learning** do người dùng cung cấp. Đây là tài liệu tự luyện độc lập. Mỗi câu giữ thứ tự, mã mục tiêu và chữ cái đáp án của video. Mốc thời gian lấy từ dòng đầu của từng phân cảnh câu hỏi.

- Câu 19 làm rõ cách log loss phạt dự đoán sai với độ tự tin cao. Câu 21 xét tỷ lệ thẻ sai trong số thẻ đã gắn.
- Câu 16, 27, 38 và 45 nêu điều kiện về bộ nhớ hoặc tải suy luận. Câu 35 tối đa hóa thông lượng trong giới hạn độ trễ.
- Tài liệu đối chiếu cho câu 18, 39, 46 và 54 gồm [RAPIDS cuDF](https://docs.rapids.ai/api/cudf/stable/cudf_pandas/), [NVIDIA NIM](https://docs.nvidia.com/nim/large-language-models/reference/api-reference), [TensorRT-LLM](https://docs.nvidia.com/nemo-framework/user-guide/24.12/deployment/llm/optimized/tensorrt_llm.html) và [NeMo Guardrails](https://docs.nvidia.com/nemo/guardrails/configure-guardrails/colang/colang-1/tutorials/6-topical-rails).

## Câu hỏi

### 1. A publisher groups 2 million articles into topics without any labels. Which family of methods does this use?

**VI** · Một nhà xuất bản nhóm 2 triệu bài viết theo chủ đề mà không có nhãn sẵn. Đây là hình thức học nào?

- **A.** Reinforcement learning from page views. — Học tăng cường từ lượt xem trang.
- **B.** Unsupervised learning, such as clustering. — Học không giám sát, chẳng hạn như phân cụm.
- **C.** Regression on the article word counts. — Hồi quy dựa trên số từ của bài viết.
- **D.** Supervised learning with labelled topic data. — Học có giám sát với nhãn chủ đề.

### 2. A churn model for newspaper subscribers needs its regularization strength chosen. Where should this choice be made?

**VI** · Nhóm cần chọn mức điều chuẩn cho mô hình dự đoán độc giả ngừng đăng ký báo. Nên chọn dựa trên dữ liệu nào?

- **A.** On validation folds, never on the final test set. — Các phần validation trong kiểm định chéo, giữ riêng tập kiểm thử cuối.
- **B.** On the training set, choosing the lowest training loss. — Tập huấn luyện, chọn mức có loss huấn luyện thấp nhất.
- **C.** On production data after the model has been released. — Dữ liệu thực tế sau khi phát hành mô hình.
- **D.** On the test set, since it is the most honest data. — Tập kiểm thử vì đây là dữ liệu khách quan nhất.

### 3. A newsroom wants to count how often each organization is mentioned across this week's articles. Which steps fit BEST?

**VI** · Tòa soạn muốn đếm số lần từng tổ chức được nhắc đến trong các bài tuần này. Quy trình nào phù hợp nhất?

- **A.** Run K-means on article lengths, then count articles per cluster. — Chạy K-means trên độ dài bài rồi đếm bài trong từng cụm.
- **B.** Run TensorRT on the articles, then count the engine's layer names. — Chạy TensorRT trên các bài rồi đếm tên các lớp của engine.
- **C.** Run Keras image augmentation, then count the pixels per article. — Tăng cường dữ liệu ảnh bằng Keras rồi đếm pixel của từng bài.
- **D.** Run spaCy NER, keep ORG entities, then count them with pandas. — Dùng NER của spaCy, lọc thực thể ORG rồi đếm bằng pandas.

### 4. An associate needs element-wise maths on a 10,000 × 768 matrix of headline embeddings, such as normalizing each row. Which package is the natural choice on the CPU?

**VI** · Cần chuẩn hóa từng hàng của ma trận embedding tiêu đề kích thước 10.000 × 768 trên CPU. Thư viện nào phù hợp nhất?

- **A.** NLTK, with its stemmer applied to each number. — NLTK, áp dụng thuật toán tách gốc từ cho từng số.
- **B.** Matplotlib, with its colour maps applied to each value. — Matplotlib, áp bảng màu cho từng giá trị.
- **C.** NumPy, with vectorized operations and broadcasting. — NumPy với phép toán vector hóa và broadcasting.
- **D.** spaCy, with its dependency parser on each row. — spaCy, phân tích quan hệ cú pháp trên từng hàng.

### 5. A colleague asks why transformer blocks use residual connections. Which answer is BEST?

**VI** · Vì sao các khối Transformer dùng kết nối tắt (residual connection)?

- **A.** They store the residual errors of training so the model can replay them. — Để lưu sai số dư và phát lại khi huấn luyện.
- **B.** They pass each sub-layer's input forward, which helps deep networks train. — Để truyền đầu vào của từng lớp con về phía trước, giúp huấn luyện mạng sâu.
- **C.** They add random noise to activations so that the model avoids overfitting. — Để thêm nhiễu ngẫu nhiên vào các giá trị kích hoạt nhằm tránh quá khớp.
- **D.** They connect the tokenizer to the output layer, skipping all attention. — Để nối bộ tách token với lớp đầu ra và bỏ qua toàn bộ attention.

### 6. An image-generation tool for marketing creates pictures from text by starting with noise and removing it step by step. What type of model is this?

**VI** · Công cụ tiếp thị tạo ảnh từ mô tả văn bản bằng cách bắt đầu từ nhiễu rồi khử nhiễu từng bước. Đây là loại mô hình nào?

- **A.** A recurrent network. — Mạng hồi tiếp (RNN).
- **B.** An encoder-only model. — Mô hình chỉ có bộ mã hóa.
- **C.** A k-NN classifier. — Bộ phân loại k láng giềng gần nhất.
- **D.** A diffusion model. — Mô hình khuếch tán.

### 7. A headline generator uses sampling but produces nearly identical headlines across runs. Which change is most likely to increase variety?

**VI** · Khi lấy mẫu, mô hình tạo ra những tiêu đề nhạt nhẽo và gần giống nhau qua nhiều lần chạy. Thay đổi nào có khả năng tăng độ đa dạng nhất?

- **A.** Raise the temperature moderately. — Tăng nhiệt độ lấy mẫu ở mức vừa phải.
- **B.** Lower top-p to a very small value. — Giảm top-p xuống rất thấp.
- **C.** Disable the repetition penalty. — Tắt cơ chế phạt lặp.
- **D.** Switch to greedy decoding only. — Chỉ dùng giải mã tham lam.

### 8. A newsroom wants to recommend related articles. Which approach uses embeddings MOST directly?

**VI** · Tòa soạn muốn gợi ý các bài liên quan. Cách nào sử dụng embedding trực tiếp nhất?

- **A.** Recommend articles written by authors with similar sounding names. — Gợi ý bài của tác giả có tên nghe giống nhau.
- **B.** Recommend articles with the same word count as the current article. — Gợi ý bài có cùng số từ với bài đang đọc.
- **C.** Embed each article and recommend its nearest neighbours by cosine. — Tạo embedding cho mỗi bài và gợi ý các láng giềng gần nhất theo độ tương đồng cosine.
- **D.** Recommend the newest articles regardless of their topic or content. — Gợi ý bài mới nhất bất kể nội dung hay chủ đề.

### 9. A team must search across articles in English, Spanish and Hindi with one query box. What should the embedding model support?

**VI** · Nhóm cần tìm bài bằng tiếng Anh, Tây Ban Nha và Hindi qua một ô tìm kiếm xuyên ngôn ngữ. Mô hình embedding cần hỗ trợ gì?

- **A.** Multilingual embeddings that map all three languages into one space. — Ánh xạ cả ba ngôn ngữ vào cùng một không gian vector.
- **B.** English only, since queries can be typed in English by every reader. — Chỉ hỗ trợ tiếng Anh vì mọi độc giả đều có thể nhập tiếng Anh.
- **C.** Character counts per language, which compare texts in any language. — Đếm ký tự theo ngôn ngữ để so sánh mọi văn bản.
- **D.** A separate monolingual model per language with no shared vector space. — Mỗi ngôn ngữ dùng một mô hình đơn ngữ riêng với không gian vector độc lập.

### 10. A marketing team wants product copy in a specific brand voice. It has ten approved examples. Which approach should it try FIRST?

**VI** · Nhóm tiếp thị có mười mẫu nội dung sản phẩm đã duyệt và muốn viết đúng giọng thương hiệu. Nên thử cách nào trước?

- **A.** Training a diffusion model on the approved examples of the voice. — Huấn luyện mô hình khuếch tán trên các mẫu đã duyệt.
- **B.** Continued pretraining on the entire public web for brand voice. — Tiếp tục tiền huấn luyện trên toàn bộ web công khai để học giọng thương hiệu.
- **C.** Lowering the context window so the model writes in fewer words. — Thu nhỏ cửa sổ ngữ cảnh để mô hình viết ít từ hơn.
- **D.** Few-shot prompting with several approved examples in the prompt. — Đưa vài mẫu đã duyệt vào prompt (few-shot prompting).

### 11. A prompt asks a model to 'write a short summary'. Results vary from one line to two pages. Which prompt principle was missed?

**VI** · Với yêu cầu “viết bản tóm tắt ngắn”, đầu ra dao động từ một dòng đến hai trang. Người viết prompt đã bỏ qua nguyên tắc nào?

- **A.** Be vague: leave room for the model's own creativity. — Viết mơ hồ để mô hình tự sáng tạo.
- **B.** Be specific: state the length, audience and format. — Nêu cụ thể độ dài, độc giả và định dạng.
- **C.** Be brief: shorter prompts always produce better text. — Viết thật ngắn vì prompt ngắn luôn cho văn bản tốt hơn.
- **D.** Be repetitive: repeat the request ten times in a row. — Lặp lại yêu cầu mười lần liên tiếp.

### 12. A newsroom builds a RAG assistant over its archive. Reporters ask about articles published in a specific year. Which design helps retrieval MOST?

**VI** · Phóng viên dùng trợ lý RAG để tìm bài trong kho lưu trữ theo năm xuất bản. Thiết kế nào hỗ trợ truy xuất tốt nhất?

- **A.** Ask the LLM to ignore any article that isn't from the right year. — Yêu cầu LLM bỏ qua bài xuất bản sai năm.
- **B.** Remove all dates from the articles before embedding them. — Xóa mọi ngày tháng trước khi tạo embedding.
- **C.** Store publication dates as metadata and filter by date range. — Lưu ngày xuất bản trong metadata và lọc theo khoảng ngày.
- **D.** Embed each article twice so older stories rank higher. — Tạo embedding hai lần cho mỗi bài để ưu tiên tin cũ.

### 13. A media company wants a chatbot that answers questions about its subscription plans. The plans rarely change, but answers must be accurate and quoted. Which approach fits BEST?

**VI** · Chatbot phải trả lời chính xác và trích nguyên văn các gói đăng ký ít thay đổi của công ty truyền thông. Cách nào phù hợp nhất?

- **A.** RAG over the plan pages, quoting the retrieved text in answers. — Dùng RAG trên các trang giới thiệu gói và trích đoạn đã truy xuất.
- **B.** A model answering from pretraining, with no access to the plans. — Chỉ dựa vào kiến thức tiền huấn luyện, không truy cập thông tin gói.
- **C.** A diffusion model that produces images of the plan pricing pages. — Dùng mô hình khuếch tán tạo ảnh trang giá.
- **D.** A summarizer that rewrites the plans in different words each time. — Dùng bộ tóm tắt diễn đạt lại thông tin gói mỗi lần.

### 14. An archive has scanned magazine pages with photos, captions and tables. What must the text-only RAG ingestion pipeline handle first?

**VI** · Kho lưu trữ có các trang tạp chí quét chứa ảnh, chú thích và bảng. Với RAG dùng embedding văn bản, cần làm gì trước khi chia đoạn?

- **A.** Embed the raw scanned images with a text-only embedding model directly. — Đưa trực tiếp ảnh quét vào mô hình embedding chỉ nhận văn bản.
- **B.** Skip extraction, since vector databases read scans directly. — Bỏ qua trích xuất vì cơ sở dữ liệu vector đọc được bản quét trực tiếp.
- **C.** Delete any page that contains a photo, table or a caption. — Xóa mọi trang có ảnh, bảng hoặc chú thích.
- **D.** Extract text, captions and tables from the scans before chunking. — Trích xuất văn bản, chú thích và bảng từ bản quét trước khi chia đoạn.

### 15. A team chooses between a library such as FAISS and a vector database such as Milvus for an archive search product. What does the database add?

**VI** · Khi chọn giữa thư viện FAISS và cơ sở dữ liệu vector như Milvus cho sản phẩm tìm kiếm, cơ sở dữ liệu bổ sung gì?

- **A.** Nothing, because FAISS and Milvus are the same software package. — Không có gì vì FAISS và Milvus là cùng một phần mềm.
- **B.** Better embeddings, because databases retrain the embedding model nightly. — Embedding tốt hơn vì cơ sở dữ liệu huấn luyện lại mô hình mỗi đêm.
- **C.** Persistence, metadata filtering, updates and scaling as a service. — Dịch vụ lưu trữ bền vững, lọc metadata, cập nhật và mở rộng quy mô.
- **D.** Text generation, because databases include a built-in chat model. — Khả năng sinh văn bản nhờ mô hình hội thoại tích hợp sẵn.

### 16. A team hears that newer LLMs use Mixture of Experts and wonders about serving cost. Which statement is MOST accurate? Assume all weights stay resident across the serving devices.

**VI** · Nhóm muốn ước tính chi phí phục vụ LLM dùng Mixture of Experts (MoE). Nhận định nào chính xác nhất khi giữ toàn bộ trọng số trong bộ nhớ?

- **A.** MoE models need no GPUs, because each expert is a small CPU program. — MoE không cần GPU vì mỗi chuyên gia là một chương trình CPU nhỏ.
- **B.** Compute per token tracks active experts, but all experts must fit in memory. — Chi phí tính toán mỗi token phụ thuộc các chuyên gia được kích hoạt, còn bộ nhớ phải chứa mọi chuyên gia.
- **C.** Only active experts are loaded, so the memory needs match a small dense model. — Chỉ nạp chuyên gia đang hoạt động nên bộ nhớ tương đương mô hình đặc nhỏ.
- **D.** MoE models can't be served at all, because experts can't be batched. — Không thể triển khai MoE vì các chuyên gia không xử lý theo lô được.

### 17. An associate explores reader comments and wants the most frequent two-word phrases. Which technique fits?

**VI** · Muốn tìm các cụm hai từ xuất hiện nhiều nhất trong bình luận của độc giả, nên dùng kỹ thuật nào?

- **A.** Compute R-squared between comment lengths. — Tính R² giữa độ dài các bình luận.
- **B.** Plot a histogram of each comment's timestamp. — Vẽ histogram thời điểm gửi bình luận.
- **C.** Count word bigrams after tokenizing each comment. — Tách từ rồi đếm các cặp từ liền kề (bigram).
- **D.** Train a diffusion model on the comment text. — Huấn luyện mô hình khuếch tán trên bình luận.

### 18. An analyst wants to know whether article read time differs by device. The data has 30 million rows and pandas is slow. With a compatible GPU, which acceleration method should the analyst try with the least change?

**VI** · Một nhà phân tích so sánh thời gian đọc theo thiết bị trên 30 triệu dòng. pandas chạy chậm. Nếu có GPU tương thích, nên thử cách nào để ít sửa mã nhất?

- **A.** Run the same pandas code with cudf.pandas on a GPU. — Chạy mã pandas hiện có với cudf.pandas trên GPU.
- **B.** Sample 50 rows and compute the averages from those. — Chọn 50 dòng rồi tính trung bình từ mẫu đó.
- **C.** Rewrite the analysis as a Keras neural network model. — Viết lại phân tích thành mạng nơ-ron Keras.
- **D.** Convert the data to images and analyse those pixels. — Đổi bảng thành ảnh và phân tích pixel.

### 19. A headline click-prediction model outputs probabilities. Which of these metrics evaluates probability quality and heavily penalizes confident errors?

**VI** · Mô hình dự đoán lượt nhấp vào tiêu đề trả về xác suất. Trong các lựa chọn sau, chỉ số nào nhạy với dự đoán sai nhưng rất tự tin?

- **A.** The number of model layers. — Số lớp của mô hình.
- **B.** Log loss (cross-entropy). — Log loss (entropy chéo).
- **C.** Accuracy at one threshold. — Accuracy tại một ngưỡng.
- **D.** BLEU against references. — BLEU so với văn bản tham chiếu.

### 20. A translation model for article localization is evaluated against human reference translations. Which metric is the classic automatic choice?

**VI** · Nhóm so sánh bản dịch tự động của bài báo với bản dịch tham chiếu do con người viết. Chỉ số tự động kinh điển nào phù hợp?

- **A.** MAE score. — MAE.
- **B.** ROC AUC. — Diện tích dưới đường ROC.
- **C.** Recall@10. — Recall@10.
- **D.** BLEU score. — BLEU.

### 21. A team compares two article-tagging models. Model A has higher recall but lower precision than model B. Editors prioritize minimizing the fraction of assigned tags that are wrong. Which model fits?

**VI** · Mô hình gắn thẻ A có recall cao hơn nhưng precision thấp hơn B. Biên tập viên ưu tiên giảm tỷ lệ thẻ sai trong số thẻ đã gắn. Chọn mô hình nào?

- **A.** Model A, since higher recall means a lower fraction of incorrect tags. — A vì recall cao hơn đồng nghĩa tỷ lệ thẻ sai thấp hơn.
- **B.** Either model, since precision and recall are the same. — Mô hình nào cũng được vì precision và recall giống nhau.
- **C.** Model B, since higher precision means a lower fraction of incorrect tags. — B vì precision cao hơn tương ứng tỷ lệ thẻ sai thấp hơn.
- **D.** Neither model, since tags can't be measured with metrics. — Cả hai đều không phù hợp vì không thể đo chất lượng gắn thẻ.

### 22. A senior data scientist asks an associate to check whether a new recommendation widget increased reading time. Which approach is MOST sound?

**VI** · Cần kiểm tra xem tiện ích gợi ý mới có làm tăng thời gian đọc hay không. Thiết kế nào đáng tin cậy nhất?

- **A.** Compare reading time this month with last month's holiday period. — So sánh tháng này với kỳ nghỉ tháng trước.
- **B.** Report the highest daily value since the widget was launched. — Báo cáo giá trị ngày cao nhất kể từ lúc ra mắt.
- **C.** Ask five editors whether reading time feels like it has gone up. — Hỏi năm biên tập viên xem họ có cảm thấy thời gian đọc tăng lên.
- **D.** Compare a randomized test and control group over the same period. — Phân ngẫu nhiên độc giả vào nhóm thử nghiệm và đối chứng rồi so sánh cùng kỳ.

### 23. An associate shows how readers are split across five age groups for one newsletter. The audience is non-technical. Which chart fits BEST?

**VI** · Cần trình bày tỷ lệ độc giả của một bản tin theo năm nhóm tuổi cho người ít kiến thức kỹ thuật. Nên dùng biểu đồ nào?

- **A.** A sorted bar chart of the share in each age group. — Biểu đồ cột thể hiện tỷ lệ, sắp theo nhóm tuổi.
- **B.** A line chart linking the age groups in random order. — Biểu đồ đường nối các nhóm tuổi theo thứ tự ngẫu nhiên.
- **C.** A 3D surface plot of the age groups and their shares. — Biểu đồ bề mặt 3D của nhóm tuổi và tỷ lệ.
- **D.** A scatter plot of age group against reader ID. — Biểu đồ phân tán giữa nhóm tuổi và mã độc giả.

### 24. A study finds that readers who use the app's dark mode read more articles. A manager wants to force dark mode on everyone. What should the associate point out?

**VI** · Người dùng chế độ tối đọc nhiều bài hơn. Quản lý muốn buộc mọi người dùng chế độ này. Cần lưu ý điều gì?

- **A.** Correlation can't exist between a display setting and any behaviour. — Cài đặt hiển thị không thể tương quan với hành vi.
- **B.** Heavy readers may choose dark mode, so it may not cause more reading. — Người vốn đọc nhiều có thể chủ động chọn chế độ tối, nên chưa rõ chế độ này có làm họ đọc nhiều hơn hay không.
- **C.** Dark mode must cause more reading, since the correlation is strong. — Tương quan mạnh chứng minh chế độ tối làm tăng số bài đọc.
- **D.** The effect proves reading is unrelated to the app's interface at all. — Kết quả chứng minh việc đọc hoàn toàn độc lập với giao diện.

### 25. A team builds a corpus of articles for continued pretraining and finds syndicated stories duplicated across many sites with small edits. Which technique removes them?

**VI** · Trong tập bài dùng để tiếp tục tiền huấn luyện, nhiều trang đăng lại cùng một tin với vài chỉnh sửa. Cách nào giúp loại các bản gần trùng?

- **A.** Language identification, which detects syndicated stories by tone. — Nhận diện ngôn ngữ để phát hiện tin đăng lại qua giọng văn.
- **B.** Exact hashing only, which catches the stories with any small difference. — Chỉ so khớp chính xác để tìm cả những bản có thay đổi nhỏ.
- **C.** Sequence packing, which merges duplicates into one longer sequence. — Ghép chuỗi để biến các bản trùng thành một chuỗi dài.
- **D.** Fuzzy deduplication, such as MinHash with locality-sensitive hashing. — Khử trùng lặp gần đúng bằng MinHash kết hợp LSH.

### 26. A team wants an LLM to rate the quality of web pages so it can keep the best ones for pretraining. Which step is this?

**VI** · Nhóm dùng LLM chấm chất lượng trang web để chỉ giữ những trang tốt nhất cho tiền huấn luyện. Đây là bước nào?

- **A.** KV cache allocation for the batch inference run. — Cấp phát KV cache cho suy luận theo lô.
- **B.** Model-based quality filtering of the corpus. — Dùng mô hình lọc chất lượng tập văn bản.
- **C.** Tensor parallelism across several GPUs. — Song song hóa tensor trên nhiều GPU.
- **D.** Learning-rate warmup for the first epoch. — Tăng dần tốc độ học trong epoch đầu.

### 27. A team wants to fine-tune a 7-billion-parameter model to write in a house style on one GPU with 24 GB. Which method fits BEST?

**VI** · Nhóm muốn điều chỉnh mô hình 7 tỷ tham số theo văn phong tòa soạn trên một GPU 24 GB. Nên thử phương pháp nào?

- **A.** LoRA or QLoRA adapters on a frozen base. — Dùng adapter LoRA hoặc QLoRA trên mô hình nền đóng băng.
- **B.** Pretraining from scratch on the archive. — Tiền huấn luyện từ đầu trên kho bài.
- **C.** Full FP32 fine-tuning with Adam optimizer states. — Tinh chỉnh toàn bộ bằng FP32 với trạng thái Adam.
- **D.** Tensor parallelism across one GPU only. — Song song hóa tensor chỉ trên một GPU.

### 28. Training loss falls smoothly, but validation loss starts rising after epoch 2 of 6. If epoch 2 has the lowest validation loss, what should the associate recommend?

**VI** · Loss huấn luyện giảm đều nhưng loss validation bắt đầu tăng sau epoch 2 trong 6 epoch. Nên đề xuất gì nếu epoch 2 có loss validation thấp nhất?

- **A.** Raise the learning rate for all of the remaining epochs. — Tăng tốc độ học cho toàn bộ epoch còn lại.
- **B.** Delete the validation set so the gap disappears. — Xóa tập validation để mất đi chênh lệch.
- **C.** Keep the epoch-2 checkpoint and use early stopping. — Giữ checkpoint ở epoch 2 và áp dụng dừng sớm.
- **D.** Train for twelve epochs to push validation down. — Huấn luyện 12 epoch để ép loss validation giảm.

### 29. A team splits a model's layers into stages on different GPUs and streams micro-batches through them. What is this technique?

**VI** · Nhóm chia các lớp của mô hình thành các giai đoạn trên nhiều GPU và lần lượt đưa micro-batch qua các giai đoạn. Kỹ thuật này gọi là gì?

- **A.** Soft prompt tuning. — Tinh chỉnh prompt mềm.
- **B.** Pipeline parallelism. — Song song hóa theo đường ống.
- **C.** Data parallelism. — Song song hóa dữ liệu.
- **D.** Beam search decoding. — Giải mã bằng tìm kiếm chùm.

### 30. Editors will judge AI-written headlines for an alignment dataset. Some headlines cover violent news. What should the data-collection plan include?

**VI** · Biên tập viên sẽ chấm tiêu đề do AI viết để tạo dữ liệu căn chỉnh. Một số tiêu đề liên quan đến bạo lực. Kế hoạch thu thập cần có gì?

- **A.** Unpaid volunteer work, so that the dataset stays low cost. — Dùng tình nguyện viên không lương để giảm chi phí.
- **B.** Nothing special, because editors handle violent news every day. — Không cần biện pháp riêng vì biên tập viên xử lý tin bạo lực hằng ngày.
- **C.** Content warnings, consent, opt-outs and support for the editors. — Cảnh báo nội dung, lấy ý kiến đồng thuận, cho phép rút lui và hỗ trợ người chấm.
- **D.** Hidden topics, so that editors' ratings are not influenced. — Giấu chủ đề để tránh ảnh hưởng đến điểm số.

### 31. A team skips human labelling and uses a strong model to choose the better of two article summaries for alignment data. What should it still do?

**VI** · Nhóm dùng mô hình mạnh chọn bản tốt hơn giữa hai bản tóm tắt để tạo dữ liệu căn chỉnh. Nhóm vẫn cần làm gì?

- **A.** Check a sample of the AI labels against human judgements. — Đối chiếu một mẫu nhãn AI với nhận xét của con người.
- **B.** Delete the summaries the model is unsure about at random. — Xóa ngẫu nhiên các bản tóm tắt mà mô hình phân vân.
- **C.** Train on the labels twice, so that any errors cancel out. — Huấn luyện hai lần trên cùng nhãn để lỗi tự triệt tiêu.
- **D.** Nothing, since AI labels always match human preferences. — Không cần làm gì vì AI luôn chọn giống con người.

### 32. A summarization model for news briefs is being compared with the current one. Which evaluation combination is MOST complete?

**VI** · Nhóm so sánh mô hình tóm tắt bản tin mới với mô hình hiện tại. Tổ hợp đánh giá nào đầy đủ nhất?

- **A.** Word count alone, since shorter briefs are always better ones. — Chỉ đếm từ vì bản tin ngắn hơn luôn tốt hơn.
- **B.** Training loss alone, since lower loss means better news briefs. — Chỉ xem loss huấn luyện vì loss thấp hơn đồng nghĩa bản tin tốt hơn.
- **C.** ROUGE alone, since it captures both coverage and factual accuracy. — Chỉ dùng ROUGE vì chỉ số này đo cả độ bao phủ và độ chính xác của sự kiện.
- **D.** ROUGE on references, plus faithfulness checks and editor review. — Dùng ROUGE với bản tham chiếu, kiểm tra tính trung thực với nguồn và nhờ biên tập viên đánh giá.

### 33. A team uses LM Evaluation Harness to compare models but gets different MMLU scores from a published leaderboard. What is the MOST likely reason?

**VI** · Khi dùng LM Evaluation Harness, nhóm thu được điểm MMLU khác bảng xếp hạng đã công bố cho cùng mô hình. Nguyên nhân nào hợp lý nhất?

- **A.** Different few-shot counts, prompt formats or precision settings. — Khác số ví dụ few-shot, định dạng prompt hoặc độ chính xác số học.
- **B.** The harness only works on CPUs, which lowers every model's score. — Công cụ chỉ chạy trên CPU nên điểm mọi mô hình đều giảm.
- **C.** MMLU changes its questions every day for every user who runs it. — MMLU thay câu hỏi hằng ngày cho từng người chạy.
- **D.** Leaderboards never use real benchmarks, so scores can't match. — Bảng xếp hạng không bao giờ dùng benchmark thật nên điểm không thể trùng.

### 34. An associate tests whether adding a reranker improves an archive-search assistant. Which design is MOST sound?

**VI** · Cần kiểm tra tác dụng của bộ xếp hạng lại đối với trợ lý tìm kiếm kho bài. Thiết kế nào đáng tin cậy nhất?

- **A.** A new prompt and model added at the same time as the reranker. — Đổi cả prompt và mô hình khi thêm bộ xếp hạng lại.
- **B.** Only qualitative impressions from the associate's own tests. — Chỉ dựa vào cảm nhận của người tự thử.
- **C.** Different eval sets for each variant to cover more topics. — Dùng các tập đánh giá khác nhau cho từng phiên bản để bao phủ nhiều chủ đề.
- **D.** Same eval set and settings, with and without the reranker. — Dùng cùng tập đánh giá và cấu hình, lần lượt bật và tắt bộ xếp hạng lại.

### 35. A team measures an LLM endpoint at concurrency 1, 8, 32 and 64. Throughput rises, but latency climbs steeply after 32. How should it maximize throughput subject to a latency target?

**VI** · Thử endpoint LLM với 1, 8, 32 và 64 yêu cầu đồng thời. Thông lượng tăng nhưng độ trễ tăng mạnh sau 32. Để tối đa hóa thông lượng trong giới hạn độ trễ, nên chọn thế nào?

- **A.** Ignore latency, since users care only about total throughput. — Bỏ qua độ trễ vì người dùng chỉ quan tâm tổng thông lượng.
- **B.** Pick the highest concurrency that still meets the latency target. — Chọn mức đồng thời cao nhất đã thử vẫn đạt mục tiêu độ trễ.
- **C.** Always run at concurrency 1, since latency is lowest there. — Luôn chạy ở mức 1 vì độ trễ thấp nhất.
- **D.** Always run at concurrency 64, since the throughput is highest there. — Luôn chạy ở mức 64 vì thông lượng cao nhất.

### 36. A team must choose a model for a mobile news app that summarizes offline on the phone. Which factor is MOST decisive?

**VI** · Ứng dụng tin tức cần tóm tắt ngoại tuyến ngay trên điện thoại. Yếu tố nào quyết định nhất khi chọn mô hình?

- **A.** Whether the model has the highest score on a cloud GPU leaderboard. — Mô hình có đứng đầu bảng xếp hạng GPU đám mây hay không.
- **B.** Whether the model's name is popular among technology journalists. — Tên mô hình có được phóng viên công nghệ ưa chuộng hay không.
- **C.** Whether the model is small enough to run on the device's hardware. — Mô hình có đủ nhỏ để chạy trên phần cứng điện thoại hay không.
- **D.** Whether the model was trained on the most recent web snapshot. — Mô hình có được huấn luyện trên bản chụp web mới nhất hay không.

### 37. A publisher wants a pipeline that transcribes podcasts, summarizes them and stores the summaries for semantic search. Which components are needed?

**VI** · Nhà xuất bản muốn chép lời podcast, tóm tắt rồi lưu bản tóm tắt để tìm kiếm ngữ nghĩa. Cần những thành phần nào?

- **A.** Speech recognition, an LLM, an embedding model and a vector store. — Nhận dạng giọng nói, LLM, mô hình embedding và kho vector.
- **B.** A reranker only, since it can transcribe and summarize audio. — Chỉ cần bộ xếp hạng lại vì nó có thể chép lời và tóm tắt âm thanh.
- **C.** A diffusion model, a GPU monitor and a spreadsheet of all the episodes. — Mô hình khuếch tán, trình giám sát GPU và bảng tính các tập.
- **D.** An image classifier, a tokenizer and a load balancer only. — Chỉ cần bộ phân loại ảnh, bộ tách token và bộ cân bằng tải.

### 38. A newsroom tool must run on a single workstation GPU with 16 GB. For a short context and GPU-resident weights, which model choice fits BEST?

**VI** · Công cụ tòa soạn phải suy luận trên một GPU 16 GB, giữ trọng số trên GPU. Với ngữ cảnh ngắn, lựa chọn nào khả thi nhất?

- **A.** A 30-billion-parameter model in FP32 precision. — Mô hình 30 tỷ tham số ở FP32.
- **B.** A 70-billion-parameter model stored in FP16 precision. — Mô hình 70 tỷ tham số ở FP16.
- **C.** A 405-billion-parameter model in FP16 on that same GPU. — Mô hình 405 tỷ tham số ở FP16 trên chính GPU đó.
- **D.** A model of about 7 to 8 billion parameters in INT4 or INT8. — Mô hình khoảng 7–8 tỷ tham số ở INT4 hoặc INT8.

### 39. A media company wants its developers to test several LLMs through one API before choosing. Which option fits BEST?

**VI** · Công ty muốn lập trình viên thử nhiều LLM qua cùng giao diện API trước khi chọn. Giải pháp nào phù hợp nhất?

- **A.** A Grafana dashboard that answers prompts with each of the models. — Dashboard Grafana trả lời prompt bằng từng mô hình.
- **B.** A separate custom API written by hand for every candidate model. — Tự viết một API riêng cho từng mô hình ứng viên.
- **C.** NVIDIA NIM endpoints with the same OpenAI-compatible API for each model. — Các endpoint NVIDIA NIM hỗ trợ cùng API tương thích OpenAI cho từng mô hình.
- **D.** A vector database that runs each LLM as a stored procedure. — Cơ sở dữ liệu vector chạy từng LLM như thủ tục lưu trữ.

### 40. A team builds a social-media caption generator that must never exceed 280 characters. Which implementation is MOST reliable?

**VI** · Ứng dụng tạo chú thích mạng xã hội phải giữ mọi bài đăng trong giới hạn 280 ký tự. Cách nào đáng tin cậy nhất?

- **A.** Trust the prompt instruction and post the output directly. — Tin vào yêu cầu trong prompt rồi đăng ngay đầu ra.
- **B.** Ask for at most 280 characters and validate length before posting. — Yêu cầu tối đa 280 ký tự và kiểm tra độ dài trước khi đăng.
- **C.** Set top-k to 280 so that outputs have 280 characters. — Đặt top-k bằng 280 để đầu ra có 280 ký tự.
- **D.** Use an embedding model to shorten each caption on its own. — Dùng mô hình embedding tự rút ngắn từng chú thích.

### 41. A newsroom chatbot must answer questions about stories published in the last hour. Which architecture supports this?

**VI** · Chatbot tòa soạn phải trả lời về các bài đăng trong một giờ qua. Kiến trúc nào hỗ trợ yêu cầu này?

- **A.** Continuous ingestion into the RAG index as stories are published. — Cập nhật liên tục chỉ mục RAG ngay khi có bài mới.
- **B.** Monthly fine-tuning of the LLM on the newest published stories. — Tinh chỉnh LLM hằng tháng bằng tin mới.
- **C.** A static index built once when the chatbot is first launched. — Dùng chỉ mục tĩnh tạo một lần khi phát hành chatbot.
- **D.** A larger model whose pretraining contains next week's stories. — Dùng mô hình lớn hơn đã tiền huấn luyện trên tin tuần sau.

### 42. A team wants an assistant that drafts article outlines and then searches the archive for supporting sources. Which pattern fits?

**VI** · Trợ lý cần soạn dàn ý bài viết rồi tìm nguồn trong kho lưu trữ để củng cố các luận điểm. Mẫu thiết kế nào phù hợp?

- **A.** A diffusion model that draws the outline and finds the sources. — Mô hình khuếch tán vẽ dàn ý rồi tìm nguồn.
- **B.** A single zero-shot prompt with no tools and no access to the archive. — Một prompt zero-shot không có công cụ hay quyền truy cập kho bài.
- **C.** A fixed template that lists the same sources for every outline. — Mẫu cố định liệt kê cùng nguồn cho mọi dàn ý.
- **D.** An agent-style loop with an archive-search tool the model can call. — Vòng lặp tác tử cho phép mô hình gọi công cụ tìm kiếm kho bài.

### 43. A breaking-news spike sends ten times the usual traffic to a summarization endpoint. Which design keeps it responsive?

**VI** · Tin nóng khiến lưu lượng đến dịch vụ tóm tắt tăng gấp mười. Thiết kế nào giúp dịch vụ tiếp tục phản hồi kịp thời?

- **A.** Turning off health checks so that replicas never restart. — Tắt kiểm tra sức khỏe để các bản sao không khởi động lại.
- **B.** Autoscaling replicas with request queuing and rate limits. — Tự động tăng giảm số bản sao, kết hợp hàng đợi và giới hạn tốc độ yêu cầu.
- **C.** One replica with no queue, rejecting requests at random. — Dùng một bản sao không có hàng đợi và từ chối yêu cầu ngẫu nhiên.
- **D.** Switching to FP32 so that each request is more accurate. — Chuyển sang FP32 để mỗi yêu cầu chính xác hơn.

### 44. A team quantizes its headline model's weights to INT4 with AWQ. What should it verify before switching production traffic?

**VI** · Nhóm dùng AWQ lượng tử hóa trọng số mô hình tạo tiêu đề sang INT4. Cần xác minh điều gì trước khi chuyển lưu lượng thực tế?

- **A.** The GPU's driver version matches the article publish date. — Phiên bản trình điều khiển GPU trùng ngày đăng bài.
- **B.** The tokenizer now uses four bits for each token it makes. — Bộ tách token đã chuyển sang dùng bốn bit cho mỗi token.
- **C.** Quality on the eval set stays within the agreed tolerance. — Chất lượng trên tập đánh giá vẫn nằm trong mức sai lệch cho phép.
- **D.** The model file has exactly the same size as the FP16 one. — Tệp mô hình có kích thước bằng đúng tệp FP16.

### 45. Why is autoregressive LLM decoding at small batch sizes often limited by GPU memory bandwidth?

**VI** · Khi giải mã tự hồi quy với batch nhỏ, vì sao tốc độ sinh token của LLM thường bị giới hạn bởi băng thông bộ nhớ GPU?

- **A.** Each new token retrains the model, which needs more memory. — Mỗi token mới huấn luyện lại mô hình nên cần thêm bộ nhớ.
- **B.** Each new token is written to disk before it is returned. — Mỗi token mới được ghi vào đĩa trước khi trả về.
- **C.** Each new token is embedded and stored in a vector index. — Mỗi token mới được tạo embedding rồi lưu vào chỉ mục vector.
- **D.** Each decoding step reads model weights and the KV cache from memory. — Mỗi bước sinh token phải đọc trọng số và KV cache từ bộ nhớ.

### 46. A team serves an LLM on a newer GPU with FP8 support. Which tool builds an optimized FP8 engine for it?

**VI** · Nhóm triển khai LLM trên GPU hỗ trợ FP8. Công cụ nào có thể xây dựng engine suy luận FP8 tối ưu cho cấu hình tương thích?

- **A.** TensorRT-LLM. — TensorRT-LLM.
- **B.** Matplotlib. — Matplotlib.
- **C.** pandas API. — API pandas.
- **D.** NLTK tools. — Bộ công cụ NLTK.

### 47. A content-tagging service's tag distribution suddenly shifts: 'politics' tags drop by half overnight. What should the associate check first?

**VI** · Tỷ lệ nhãn “chính trị” của dịch vụ gắn thẻ đột ngột giảm một nửa sau một đêm. Nên kiểm tra gì đầu tiên?

- **A.** The GPU fan speed during the overnight batch tagging run. — Tốc độ quạt GPU trong lần chạy đêm.
- **B.** Recent changes to the model, prompt or input pipeline. — Các thay đổi gần đây ở mô hình, prompt hoặc quy trình xử lý đầu vào.
- **C.** The number of editors who logged in that evening. — Số biên tập viên đăng nhập tối đó.
- **D.** The colour of the dashboard showing the tag counts. — Màu của bảng theo dõi số nhãn.

### 48. A team runs an experiment pipeline that writes results to a shared table. Which monitoring catches a run that silently wrote no rows?

**VI** · Một quy trình thử nghiệm ghi kết quả vào bảng chung. Cách giám sát nào phát hiện lần chạy kết thúc bình thường nhưng không ghi dòng nào?

- **A.** Count the number of Python files in the pipeline's repo. — Đếm số tệp Python trong kho mã.
- **B.** Compare the run's start time with the team's calendar. — Đối chiếu giờ bắt đầu với lịch của nhóm.
- **C.** Alert when a run writes zero or unusually few result rows. — Cảnh báo nếu số dòng kết quả ghi được bằng 0 hoặc thấp bất thường.
- **D.** Check the run's GPU memory use against the previous run's use. — So sánh bộ nhớ GPU với lần chạy trước.

### 49. An associate's script reads API settings, such as the endpoint URL and model name, for a captioning tool. Where should these settings live?

**VI** · Script tạo chú thích đọc URL endpoint và tên mô hình để gọi API. Nên đặt các thiết lập này ở đâu?

- **A.** In a configuration file or environment variables. — Trong tệp cấu hình hoặc biến môi trường.
- **B.** Hard-coded in each function that calls the model. — Ghi cứng trong từng hàm gọi mô hình.
- **C.** In the vector database next to each article chunk. — Trong cơ sở dữ liệu vector cạnh mỗi đoạn bài.
- **D.** In the model's system prompt so it can change them. — Trong system prompt để mô hình có thể tự thay đổi.

### 50. A news site labels articles drafted with AI help and explains its editorial review process. Which principle does this support?

**VI** · Trang tin gắn nhãn bài có AI hỗ trợ soạn thảo và giải thích quy trình biên tập viên duyệt bài. Việc này thể hiện nguyên tắc nào?

- **A.** Scalability. — Khả năng mở rộng.
- **B.** Transparency. — Tính minh bạch.
- **C.** Portability. — Khả năng chuyển đổi giữa các nền tảng.
- **D.** Throughput. — Thông lượng.

### 51. A media company names an editor accountable for each AI tool and keeps a log of decisions about its use. Which NIST AI RMF function does this MOST directly reflect?

**VI** · Công ty chỉ định biên tập viên chịu trách nhiệm cho từng công cụ AI và ghi lại quyết định sử dụng. Hoạt động này phản ánh trực tiếp nhất chức năng nào của NIST AI RMF?

- **A.** The Map core function. — Map – xác định bối cảnh.
- **B.** The Measure function. — Measure – đo lường.
- **C.** The Govern function. — Govern – quản trị.
- **D.** The Manage function. — Manage – quản lý rủi ro.

### 52. A publisher wants to train a recommendation model on reading histories. Which approach respects privacy BEST?

**VI** · Nhà xuất bản muốn dùng lịch sử đọc để huấn luyện mô hình gợi ý. Phương án nào bảo vệ quyền riêng tư tốt nhất trong các lựa chọn sau?

- **A.** Use all users' data, since reading articles is public behaviour. — Dùng dữ liệu của mọi người vì hành vi đọc báo là công khai.
- **B.** Use the data and inform users only if a complaint arrives later. — Dùng dữ liệu rồi chỉ thông báo khi có khiếu nại.
- **C.** Use full names and addresses so recommendations feel personal. — Dùng họ tên và địa chỉ đầy đủ để gợi ý có vẻ cá nhân hơn.
- **D.** Use pseudonymized IDs, minimal fields and consented users only. — Dùng mã định danh giả, chỉ giữ trường cần thiết và chỉ dùng dữ liệu của người đã đồng ý.

### 53. A magazine wants viewers to learn how its AI-generated images were made even after sharing. Which approach best supports this goal?

**VI** · Tạp chí muốn người xem biết ảnh AI được tạo thế nào ngay cả sau khi chia sẻ. Cách nào hỗ trợ mục tiêu này tốt nhất?

- **A.** A higher JPEG compression that hides the generation artifacts. — Tăng mức nén JPEG để che dấu vết tạo ảnh.
- **B.** Removing all metadata so the images load faster on websites. — Xóa toàn bộ metadata để ảnh tải nhanh hơn.
- **C.** Content provenance metadata such as C2PA, plus visible labels. — Kết hợp metadata nguồn gốc như C2PA với nhãn hiển thị trên ảnh.
- **D.** Adding random noise so that detectors cannot classify them. — Thêm nhiễu ngẫu nhiên để tránh công cụ phát hiện.

### 54. A newsroom chatbot must avoid giving opinions on elections and redirect users to official sources. Which tool fits BEST?

**VI** · Chatbot tòa soạn cần tránh bình luận về bầu cử và hướng người hỏi đến nguồn chính thức. Công cụ nào phù hợp nhất?

- **A.** A larger LLM, which knows to avoid election topics. — LLM lớn hơn tự biết tránh chủ đề bầu cử.
- **B.** NeMo Guardrails topical rails with a redirect response. — Cấu hình quy tắc chủ đề trong NeMo Guardrails với câu trả lời chuyển hướng.
- **C.** A smaller embedding model for the election coverage. — Mô hình embedding nhỏ hơn cho tin bầu cử.
- **D.** A higher temperature so that opinions are less clear. — Tăng nhiệt độ để ý kiến kém rõ ràng hơn.

### 55. A headline-recommendation model mostly surfaces stories about large cities because most clicks came from city readers. What is the BEST mitigation?

**VI** · Mô hình gợi ý tiêu đề chủ yếu hiển thị tin thành phố lớn vì đa số lượt nhấp đến từ độc giả thành thị. Nên giảm thiên lệch bằng cách nào?

- **A.** Rebalance training data or add diversity constraints, then audit by region. — Cân bằng lại dữ liệu huấn luyện hoặc thêm ràng buộc đa dạng rồi kiểm tra theo vùng.
- **B.** Remove rural stories from the site, since few readers click on them. — Gỡ tin nông thôn vì ít người nhấp.
- **C.** Do nothing, because click data reflects readers' true preferences. — Giữ nguyên vì lượt nhấp phản ánh đúng sở thích thực.
- **D.** Use clicks only from the largest city, since it has the most data. — Chỉ dùng lượt nhấp từ thành phố lớn nhất vì có nhiều dữ liệu nhất.

## Đáp án và giải thích

<details>
<summary>Mở đáp án và lời giải song ngữ</summary>

### 1. Clustering — B

**EN** · Clustering groups related articles without target labels. Supervised learning needs targets, regression predicts a number and reinforcement learning uses rewards.

**VI** · Phân cụm tìm các nhóm từ độ tương đồng giữa các bài. Học có giám sát cần nhãn đích, hồi quy dự đoán giá trị số, còn học tăng cường cần tín hiệu thưởng.

Core Machine Learning and AI Knowledge · Mục tiêu 1.1 · Video 1:39 · `GENL-P12-001`

### 2. Hyperparameter selection — A

**EN** · Tune regularization on validation folds and reserve the test set for a final estimate. Repeatedly using test scores to select settings can bias that estimate.

**VI** · So sánh các mức điều chuẩn trên các phần validation. Nếu dùng điểm test để chọn cấu hình, kết quả test cuối có thể lạc quan quá mức.

Core Machine Learning and AI Knowledge · Mục tiêu 1.1 · Video 2:35 · `GENL-P12-002`

### 3. Named entity recognition — D

**EN** · A spaCy model with the ORG label can identify organizations for counting in pandas. Normalize aliases if several names refer to the same organization.

**VI** · Mô hình NER có nhãn ORG giúp tìm tên tổ chức. Có thể chuẩn hóa tên viết tắt trước khi đếm để gộp các cách gọi cùng một tổ chức.

Core Machine Learning and AI Knowledge · Mục tiêu 1.2 · Video 3:31 · `GENL-P12-003`

### 4. NumPy broadcasting — C

**EN** · NumPy can divide rows by their respective norms using broadcasting. Handle zero-norm rows separately to avoid dividing by zero.

**VI** · NumPy có thể chia từng hàng cho chuẩn tương ứng nhờ broadcasting. Khi chuẩn hóa L2, cần xử lý riêng hàng có chuẩn bằng 0 để tránh chia cho 0.

Core Machine Learning and AI Knowledge · Mục tiêu 1.2 · Video 4:30 · `GENL-P12-004`

### 5. Residual connections — B

**EN** · The sum x + F(x) gives signals and gradients a direct path through deep networks while retaining the contribution of the sub-layer.

**VI** · Phép cộng x + F(x) tạo đường truyền trực tiếp cho cả tín hiệu và gradient qua nhiều lớp. Nhánh F vẫn đóng góp vào kết quả.

Core Machine Learning and AI Knowledge · Mục tiêu 1.3 · Video 5:31 · `GENL-P12-005`

### 6. Diffusion models — D

**EN** · Diffusion models learn to reverse a gradual noising process. The text conditions the denoising steps that produce the image.

**VI** · Mô hình khuếch tán học cách đảo ngược quá trình thêm nhiễu dần dần. Mô tả văn bản định hướng quá trình khử nhiễu để tạo ảnh.

Core Machine Learning and AI Knowledge · Mục tiêu 1.3 · Video 6:31 · `GENL-P12-006`

### 7. Sampling temperature — A

**EN** · Higher temperature spreads probability over more tokens during sampling. A tiny top-p or greedy decoding restricts choices. Repetition penalties primarily affect repeats within a sequence.

**VI** · Tăng nhiệt độ làm phân phối xác suất bớt tập trung vào các token đứng đầu. Top-p quá nhỏ hoặc giải mã tham lam lại thu hẹp lựa chọn. Phạt lặp chủ yếu tác động trong từng chuỗi.

Core Machine Learning and AI Knowledge · Mục tiêu 1.3 · Video 7:21 · `GENL-P12-007`

### 8. Semantic recommendations — C

**EN** · With a suitable embedding model, high cosine similarity suggests related content. Author names, length and recency are weaker proxies for topic.

**VI** · Với mô hình embedding phù hợp, các bài gần nhau trong không gian vector thường có nội dung liên quan. Tên tác giả, độ dài và thời điểm đăng ít phản ánh chủ đề hơn.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · Video 8:14 · `GENL-P12-008`

### 9. Multilingual embeddings — A

**EN** · A shared, aligned space puts similar meanings near each other across languages. Distances between vectors in unrelated spaces are unreliable.

**VI** · Không gian chung đã căn chỉnh giúp truy vấn và bài viết tương đồng về nghĩa nằm gần nhau dù khác ngôn ngữ. Khoảng cách giữa các vector từ hai hệ tọa độ độc lập thiếu ý nghĩa.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · Video 9:09 · `GENL-P12-009`

### 10. Few-shot prompting — D

**EN** · A few examples demonstrate vocabulary and tone at low cost. Reducing the context window only limits the amount of input the model can use.

**VI** · Một vài mẫu cho thấy trực tiếp cách chọn từ và giọng điệu mong muốn với chi phí thử nghiệm thấp. Giảm ngữ cảnh chỉ giới hạn lượng thông tin mô hình nhận được.

Core Machine Learning and AI Knowledge · Mục tiêu 1.5 · Video 10:11 · `GENL-P12-010`

### 11. Prompt specificity — B

**EN** · “Short” is ambiguous. Asking for three bullets of up to 20 words each for general readers gives a concrete target.

**VI** · “Ngắn” có nhiều cách hiểu. Yêu cầu ba gạch đầu dòng, mỗi dòng tối đa 20 từ, dành cho độc giả phổ thông giúp xác định rõ kết quả cần đạt.

Core Machine Learning and AI Knowledge · Mục tiêu 1.5 · Video 11:11 · `GENL-P12-011`

### 12. Metadata filtering — C

**EN** · A date filter restricts candidates during retrieval. Filtering only after retrieval can leave the model without relevant articles from the requested year.

**VI** · Bộ lọc giới hạn ứng viên theo thời gian ngay khi tìm kiếm. Nếu chỉ nhắc LLM lọc sau đó, bài đúng năm có thể đã bị loại khỏi nhóm kết quả đầu.

Core Machine Learning and AI Knowledge · Mục tiêu 1.6 · Video 12:10 · `GENL-P12-012`

### 13. Grounded quotation — A

**EN** · Retrieval supplies current plan text for direct quotations. Verify each quote against its source passage to catch generation errors.

**VI** · Truy xuất từ trang đang có hiệu lực cung cấp văn bản để trích dẫn. Nên kiểm tra từng trích dẫn với đoạn nguồn để tránh sai lệch khi sinh câu trả lời.

Core Machine Learning and AI Knowledge · Mục tiêu 1.6 · Video 13:11 · `GENL-P12-013`

### 14. Document ingestion — D

**EN** · OCR recovers text, while layout analysis helps preserve table structure and caption associations. A text-only embedding model needs these extracted passages.

**VI** · OCR nhận dạng chữ, còn phân tích bố cục giúp giữ quan hệ giữa ô bảng, ảnh và chú thích. Nhờ đó từng đoạn văn bản có đủ ngữ cảnh để lập chỉ mục.

Core Machine Learning and AI Knowledge · Mục tiêu 1.6 · Video 14:14 · `GENL-P12-014`

### 15. Vector search infrastructure — C

**EN** · FAISS supplies indexes and similarity search algorithms. Milvus integrates data management, filtered queries and distributed operations into a database service.

**VI** · FAISS cung cấp cấu trúc chỉ mục và thuật toán tìm kiếm. Milvus tích hợp quản lý dữ liệu, truy vấn có bộ lọc và vận hành phân tán ở cấp dịch vụ.

Core Machine Learning and AI Knowledge · Mục tiêu 1.7 · Video 15:20 · `GENL-P12-015`

### 16. Mixture of Experts — B

**EN** · Routing activates a subset of experts per token. In a fully resident deployment even inactive experts occupy memory, potentially distributed across devices.

**VI** · Bộ định tuyến chọn một số chuyên gia cho mỗi token. Với cách triển khai giữ sẵn trọng số, các chuyên gia còn lại vẫn chiếm bộ nhớ, có thể phân bố trên nhiều thiết bị.

Core Machine Learning and AI Knowledge · Mục tiêu 1.8 · Video 16:22 · `GENL-P12-016`

### 17. Bigram frequency — C

**EN** · With word tokens, adjacent pairs form bigrams. Count within each comment and aggregate to avoid inventing phrases across comment boundaries.

**VI** · Với token là từ, mỗi cặp từ liên tiếp tạo một bigram. Đếm trong từng bình luận rồi cộng tần suất để tránh tạo cặp giả ở ranh giới hai bình luận.

Data Analysis · Mục tiêu 2.1 · Video 18:04 · `GENL-P12-017`

### 18. RAPIDS cuDF — A

**EN** · cudf.pandas accelerates supported operations on the GPU and can fall back to pandas on the CPU. Benchmark the actual workload to measure the gain.

**VI** · cudf.pandas tăng tốc các phép toán được hỗ trợ trên GPU và có thể chuyển về pandas trên CPU cho thao tác khác. Cần đo thời gian trên dữ liệu thực để biết mức tăng tốc.

Data Analysis · Mục tiêu 2.1 · Video 18:55 · `GENL-P12-018`

### 19. Probabilistic scoring — B

**EN** · Log loss penalizes low probability assigned to the observed outcome. It reflects both discrimination and calibration. A reliability diagram helps examine calibration separately.

**VI** · Log loss tăng mạnh khi xác suất gán cho kết quả thực rất nhỏ. Chỉ số này phản ánh cả khả năng phân biệt và hiệu chuẩn. Dùng thêm biểu đồ độ tin cậy để xem riêng độ hiệu chuẩn.

Data Analysis · Mục tiêu 2.2 · Video 19:57 · `GENL-P12-019`

### 20. Translation metrics — D

**EN** · BLEU combines clipped n-gram precision with a brevity penalty. Meaning and fluency deserve additional evaluation.

**VI** · BLEU kết hợp precision n-gram có giới hạn số lần khớp với hệ số phạt bản dịch quá ngắn. Cần đánh giá thêm nếu muốn kiểm tra nghĩa và độ tự nhiên.

Data Analysis · Mục tiêu 2.2 · Video 20:48 · `GENL-P12-020`

### 21. Tagging precision — C

**EN** · Precision is the fraction of assigned tags that are correct. The incorrect fraction is 1 − precision. Recall measures the fraction of all relevant tags found.

**VI** · Precision là tỷ lệ thẻ đúng trong số thẻ đã gắn. Tỷ lệ thẻ sai bằng 1 − precision. Recall đo phần thẻ đúng cần có mà mô hình tìm được.

Data Analysis · Mục tiêu 2.2 · Video 21:34 · `GENL-P12-021`

### 22. Randomized experiments — D

**EN** · Random assignment helps balance pre-existing differences. Concurrent measurement reduces the influence of seasonality and news events.

**VI** · Phân nhóm ngẫu nhiên giúp cân bằng các khác biệt sẵn có. Đo cùng thời gian giúp giảm ảnh hưởng của mùa vụ và các sự kiện tin tức.

Data Analysis · Mục tiêu 2.3 · Video 22:38 · `GENL-P12-022`

### 23. Categorical visualization — A

**EN** · Bars with a common baseline make proportions easy to compare. Ordering the groups by age makes the distribution easy to follow.

**VI** · Các cột có chung đường gốc giúp so sánh tỷ lệ trực tiếp. Sắp theo tuổi giúp người xem theo dõi phân bố từ trẻ đến lớn tuổi.

Data Analysis · Mục tiêu 2.4 · Video 23:35 · `GENL-P12-023`

### 24. Correlation and causation — B

**EN** · Self-selection can explain the observed difference. A randomized experiment can help estimate the causal effect of dark mode.

**VI** · Việc độc giả tự chọn chế độ hiển thị có thể tạo ra chênh lệch quan sát được. Thử nghiệm ngẫu nhiên có thể giúp ước lượng tác động của chế độ tối.

Data Analysis · Mục tiêu 2.5 · Video 24:31 · `GENL-P12-024`

### 25. Near-duplicate detection — D

**EN** · MinHash estimates similarity between sets of shingles. Locality-sensitive hashing finds candidate pairs for verification. Exact matching can miss small edits.

**VI** · MinHash ước lượng độ tương đồng giữa các tập n-gram. LSH giúp tìm nhanh cặp ứng viên để kiểm tra trước khi loại bản trùng. So khớp nguyên văn dễ bỏ sót bản đã sửa.

Experimentation · Mục tiêu 3.1 · Video 26:17 · `GENL-P12-025`

### 26. Corpus quality filtering — B

**EN** · A model score determines which documents to retain. Compare a sample against human criteria to check for unintended exclusions.

**VI** · Điểm do mô hình gán quyết định tài liệu được giữ lại. Nên đối chiếu một mẫu với tiêu chí của người duyệt để phát hiện việc loại nhầm tài liệu tốt.

Experimentation · Mục tiêu 3.1 · Video 27:24 · `GENL-P12-026`

### 27. Parameter-efficient fine-tuning — A

**EN** · LoRA trains low-rank matrices. QLoRA also quantizes the base weights. Actual memory use depends on sequence length, batch size and activations.

**VI** · LoRA chỉ huấn luyện các ma trận hạng thấp. QLoRA còn lượng tử hóa trọng số nền. Mức dùng bộ nhớ thực tế phụ thuộc độ dài chuỗi, kích thước batch và các giá trị kích hoạt.

Experimentation · Mục tiêu 3.2 · Video 28:22 · `GENL-P12-027`

### 28. Early stopping — C

**EN** · Diverging losses suggest overfitting. Early stopping restores the best validation checkpoint and leaves the test set for final evaluation.

**VI** · Hai đường loss đi ngược chiều gợi ý quá khớp. Dừng sớm cho phép khôi phục checkpoint tốt nhất theo validation và dành tập test cho đánh giá cuối.

Experimentation · Mục tiêu 3.2 · Video 29:24 · `GENL-P12-028`

### 29. Pipeline parallelism — B

**EN** · Each stage runs a group of layers and passes activations to the next. Different stages can process different micro-batches concurrently.

**VI** · Mỗi giai đoạn thực hiện một nhóm lớp và chuyển kết quả cho giai đoạn kế. Nhiều micro-batch có thể đi qua các giai đoạn khác nhau cùng lúc.

Experimentation · Mục tiêu 3.2 · Video 30:19 · `GENL-P12-029`

### 30. Annotator welfare — C

**EN** · Advance warnings support informed consent. Editors should be able to skip distressing items, obtain support and receive fair compensation.

**VI** · Cảnh báo trước giúp người chấm quyết định có tham gia hay không. Cần cho phép bỏ qua nội dung gây khó chịu, hỗ trợ khi cần và trả công công bằng.

Experimentation · Mục tiêu 3.3 · Video 31:08 · `GENL-P12-030`

### 31. AI preference labels — A

**EN** · An AI judge can favor a particular style or length. Independent human review of a representative sample helps detect systematic disagreements before training.

**VI** · Mô hình chấm có thể thiên vị một văn phong hoặc độ dài. So sánh trên mẫu đại diện do người chấm độc lập giúp phát hiện sai lệch trước khi dùng nhãn.

Experimentation · Mục tiêu 3.3 · Video 32:12 · `GENL-P12-031`

### 32. Summarization evaluation — D

**EN** · ROUGE measures textual overlap. Checking the original article catches factual errors, and editors can judge clarity and relevance.

**VI** · ROUGE đo mức trùng khớp văn bản. Đối chiếu với bài gốc giúp phát hiện sai sự kiện, còn biên tập viên đánh giá độ rõ ràng và tầm quan trọng của ý được chọn.

Experimentation · Mục tiêu 3.4 · Video 33:13 · `GENL-P12-032`

### 33. Benchmark reproducibility — A

**EN** · Even identical weights can yield different results when inputs or numerical settings change. Compare task revisions, example counts, prompt templates and data types.

**VI** · Cùng trọng số vẫn có thể cho kết quả khác nếu đầu vào hoặc cách tính thay đổi. Cần đối chiếu phiên bản tác vụ, số ví dụ, mẫu prompt và kiểu dữ liệu.

Experimentation · Mục tiêu 3.4 · Video 34:15 · `GENL-P12-033`

### 34. Reranker ablation — D

**EN** · Keeping queries, index and scoring fixed isolates the effect of reranking. Changing several components at once confounds the comparison.

**VI** · So sánh trên cùng truy vấn, chỉ mục và tiêu chí chấm giúp quy chênh lệch kết quả cho bước xếp hạng lại. Đổi nhiều thành phần cùng lúc gây nhiễu.

Experimentation · Mục tiêu 3.5 · Video 35:19 · `GENL-P12-034`

### 35. Concurrency tuning — B

**EN** · When throughput increases with load, exclude configurations that violate the latency target and select the fastest remaining one. The actual target determines whether 64 qualifies.

**VI** · Khi thông lượng tăng theo tải, hãy loại các mức vi phạm mục tiêu độ trễ rồi chọn mức có thông lượng cao nhất còn lại. Cần biết ngưỡng cụ thể mới kết luận được mức 32 hay 64.

Experimentation · Mục tiêu 3.6 · Video 36:13 · `GENL-P12-035`

### 36. On-device inference — C

**EN** · The phone needs sufficient memory and supported operations. Measure latency and peak memory on the target hardware to confirm usability.

**VI** · Điện thoại cần đủ bộ nhớ và hỗ trợ các phép toán của mô hình. Đo độ trễ và mức dùng bộ nhớ trên thiết bị đích cho biết trải nghiệm thực tế.

Experimentation · Mục tiêu 3.7 · Video 37:20 · `GENL-P12-036`

### 37. Podcast search — A

**EN** · Speech recognition produces a transcript for the LLM to summarize. The embedding model encodes the summary for similarity search in the vector store.

**VI** · Nhận dạng giọng nói chuyển âm thanh thành chữ để LLM tóm tắt. Mô hình embedding mã hóa bản tóm tắt thành vector, sau đó kho vector hỗ trợ tìm kiếm theo độ tương đồng.

Software Development · Mục tiêu 4.1 · Video 38:54 · `GENL-P12-037`

### 38. Inference memory — D

**EN** · Eight billion weights take about 4 GB at INT4 or 8 GB at INT8 before quantization overhead. Allow room for the KV cache and workspace. Even 30B FP32 weights alone require about 120 GB.

**VI** · Với 8 tỷ tham số, riêng trọng số cần khoảng 4 GB ở INT4 hoặc 8 GB ở INT8 trước phụ phí lượng tử hóa. Cần dự trù thêm bộ nhớ cho KV cache và vùng làm việc. Riêng trọng số 30B FP32 đã cần khoảng 120 GB.

Software Development · Mục tiêu 4.1 · Video 40:02 · `GENL-P12-038`

### 39. NVIDIA NIM — C

**EN** · NIM endpoints supporting the same chat operation allow reuse of client code by changing the base URL and model name. Check model-specific parameters and capabilities.

**VI** · Với các endpoint hỗ trợ cùng thao tác chat, nhóm có thể dùng lại mã máy khách và đổi cấu hình URL cùng tên mô hình. Cần kiểm tra tham số và tính năng riêng của mỗi mô hình.

Software Development · Mục tiêu 4.1 · Video 41:14 · `GENL-P12-039`

### 40. Output validation — B

**EN** · Count characters according to the platform's rules and block or regenerate overlong outputs. Top-k limits candidate tokens at each sampling step.

**VI** · Ứng dụng cần đếm theo quy tắc của nền tảng và chặn hoặc yêu cầu viết lại khi quá dài. Top-k giới hạn số token ứng viên ở mỗi bước lấy mẫu.

Software Development · Mục tiêu 4.2 · Video 42:19 · `GENL-P12-040`

### 41. Index freshness — A

**EN** · Indexing each story soon after publication enables timely retrieval. Monitor the delay between publication and search availability.

**VI** · Đưa bài vào chỉ mục ngay sau khi đăng giúp truy xuất tin mới. Cần theo dõi khoảng trễ từ lúc xuất bản đến khi bài có thể tìm thấy.

Software Development · Mục tiêu 4.2 · Video 43:21 · `GENL-P12-041`

### 42. Tool use — D

**EN** · An agent can turn outline points into queries, call search and attach relevant sources. A fixed source list can miss evidence for individual claims.

**VI** · Tác tử có thể chuyển từng ý thành truy vấn, gọi công cụ và dùng kết quả để gắn nguồn phù hợp. Danh sách cố định dễ bỏ sót nguồn liên quan đến từng ý.

Software Development · Mục tiêu 4.2 · Video 44:18 · `GENL-P12-042`

### 43. Traffic spikes — B

**EN** · More replicas add capacity. A bounded queue and rate limits control load and waiting times while new replicas start.

**VI** · Tăng số bản sao bổ sung năng lực xử lý. Trong thời gian chờ khởi động, hàng đợi có giới hạn và giới hạn tốc độ giúp kiểm soát tải và thời gian chờ.

Software Development · Mục tiêu 4.3 · Video 45:20 · `GENL-P12-043`

### 44. AWQ evaluation — C

**EN** · Weight quantization can reduce quality. Compare against the original model with the same evaluation set and generation settings to test the agreed threshold.

**VI** · Lượng tử hóa trọng số có thể làm giảm chất lượng. So sánh với bản gốc trên cùng tập đánh giá và cấu hình sinh để kiểm tra ngưỡng chấp nhận đã thống nhất.

Software Development · Mục tiêu 4.3 · Video 46:17 · `GENL-P12-044`

### 45. Decode bandwidth — D

**EN** · At small batch sizes each weight read supports relatively little arithmetic. Transferring weights and cached keys and values can dominate decode time.

**VI** · Với batch nhỏ, mỗi lần đọc trọng số phục vụ ít phép tính. Thời gian chuyển trọng số và KV cache có thể chiếm phần lớn thời gian một bước giải mã.

Software Development · Mục tiêu 4.3 · Video 47:17 · `GENL-P12-045`

### 46. TensorRT-LLM — A

**EN** · TensorRT-LLM supports optimized LLM engines on compatible hardware. Matplotlib plots data, pandas handles tables and NLTK processes language.

**VI** · TensorRT-LLM hỗ trợ xây dựng engine tối ưu cho LLM trên phần cứng tương thích. Matplotlib dùng để vẽ, pandas xử lý bảng và NLTK xử lý ngôn ngữ.

Software Development · Mục tiêu 4.3 · Video 48:15 · `GENL-P12-046`

### 47. Output drift — B

**EN** · Compare deployment versions and sample inputs before and after the shift to distinguish pipeline errors from a real change in the news mix.

**VI** · So sánh phiên bản triển khai và mẫu đầu vào trước và sau thời điểm thay đổi giúp phân biệt lỗi xử lý với thay đổi thực trong chủ đề tin tức.

Software Development · Mục tiêu 4.4 · Video 49:04 · `GENL-P12-047`

### 48. Pipeline completeness — C

**EN** · Counting committed rows by run ID directly checks output. Total table counts can mask a failed run while other jobs are writing.

**VI** · Đếm số dòng đã ghi thành công theo mã lần chạy giúp kiểm tra trực tiếp đầu ra. Chỉ đếm tổng số dòng của bảng chung có thể che mất lỗi khi tác vụ khác vẫn ghi dữ liệu.

Software Development · Mục tiêu 4.4 · Video 50:03 · `GENL-P12-048`

### 49. Application configuration — A

**EN** · External configuration lets the application switch endpoints and models across environments without editing each API call.

**VI** · Tách cấu hình khỏi mã cho phép đổi endpoint hoặc tên mô hình giữa các môi trường mà không phải sửa từng hàm gọi API.

Software Development · Mục tiêu 4.5 · Video 51:01 · `GENL-P12-049`

### 50. Transparency — B

**EN** · Disclosure helps readers understand where AI contributed and how people reviewed the article.

**VI** · Công khai vai trò của AI và các bước con người kiểm tra giúp độc giả hiểu bài viết được tạo và duyệt như thế nào.

Trustworthy AI · Mục tiêu 5.1 · Video 52:29 · `GENL-P12-050`

### 51. NIST AI RMF — C

**EN** · Govern establishes roles, accountability and policies. Map identifies context, Measure assesses risks and Manage prioritizes and responds to those risks.

**VI** · Govern xác định vai trò, trách nhiệm giải trình và chính sách. Map làm rõ bối cảnh, Measure đánh giá rủi ro, còn Manage ưu tiên và xử lý rủi ro.

Trustworthy AI · Mục tiêu 5.1 · Video 53:12 · `GENL-P12-051`

### 52. Data minimization — D

**EN** · Limiting data fields and respecting the agreed purpose reduce exposure. Pseudonymous histories can still be linked to individuals and require access controls.

**VI** · Giới hạn mục đích và trường dữ liệu giúp giảm mức phơi lộ thông tin. Dữ liệu dùng mã giả vẫn có thể liên kết lại với cá nhân nên cần kiểm soát quyền truy cập.

Trustworthy AI · Mục tiêu 5.2 · Video 54:02 · `GENL-P12-052`

### 53. Content provenance — C

**EN** · C2PA can document origin and editing history. A visible label helps if a platform removes metadata, although cropping can remove the label too.

**VI** · C2PA có thể ghi nhận nguồn gốc và lịch sử chỉnh sửa. Nhãn trên ảnh bổ sung thông tin cho người xem khi nền tảng chia sẻ loại metadata. Nhãn vẫn có thể bị cắt khỏi ảnh.

Trustworthy AI · Mục tiêu 5.3 · Video 55:04 · `GENL-P12-053`

### 54. Topical guardrails — B

**EN** · Topical rails can detect requests for opinions and redirect readers to official sources. Test paraphrases as well as permitted factual questions.

**VI** · Quy tắc chủ đề giúp nhận diện yêu cầu nêu quan điểm và hướng người dùng tới nguồn chính thức. Nên kiểm thử cả yêu cầu diễn đạt khác đi và câu hỏi tra cứu thông tin được phép.

Trustworthy AI · Mục tiêu 5.3 · Video 56:07 · `GENL-P12-054`

### 55. Representation bias — A

**EN** · Readers can only click stories they see. Rebalancing or diversifying recommendations can reduce feedback loops. Audit both exposure and relevance by region.

**VI** · Độc giả chỉ có thể nhấp vào tin được hiển thị. Cân bằng dữ liệu hoặc đa dạng hóa gợi ý giúp giảm vòng lặp thiên lệch. Cần theo dõi cả mức hiển thị và chất lượng gợi ý theo vùng.

Trustworthy AI · Mục tiêu 5.4 · Video 57:04 · `GENL-P12-055`

</details>
