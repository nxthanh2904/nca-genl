# NCA-GENL Practice Exam 02

25 original practice questions inspired by the supplied sample. Not official exam questions.

## Questions

### Question 1: cuDF

A pandas workflow spends most of its time joining tables and aggregating millions of rows. Which RAPIDS library provides GPU-accelerated DataFrame operations?

- A. cuGraph
- B. cuDF
- C. cuML
- D. Triton

### Question 2: Batching latency trade-off

An inference server increases its maximum batching queue delay. What trade-off should the team measure?

- A. Accuracy necessarily increases
- B. Throughput may improve but waiting latency may increase
- C. Model weights become smaller automatically
- D. All requests become faster regardless of load

### Question 3: Hugging Face Transformers

A developer wants to load a pretrained Transformer, tokenize a dataset, and fine-tune the model using a Python library. Which library is designed for these tasks?

- A. Pandas
- B. Hugging Face Transformers
- C. cuGraph
- D. TensorRT

### Question 4: Triton dynamic batching

A stateless inference service receives independent requests at irregular intervals. Which Triton capability combines compatible requests to improve GPU utilization?

- A. Gradient accumulation
- B. Weight pruning
- C. Prompt tuning
- D. Dynamic batching

### Question 5: RAG evaluation

Which two measurements assess RAG quality rather than serving speed? (Select two.)

- A. Context recall
- B. Response relevancy
- C. Generator latency
- D. GPU utilization
- E. Request throughput

### Question 6: Pinned host memory

A profiler shows substantial time spent transferring pageable host buffers to a discrete GPU. Which technique can improve suitable asynchronous host-to-device transfers?

- A. Increase the tokenizer vocabulary
- B. Add more model layers
- C. Use pinned host memory
- D. Increase sampling temperature

### Question 7: CPU–GPU transfer bottleneck

Two GPUs have different compute performance but use the same effective host-device link bandwidth. A workload is limited by host-to-device copies. Which two changes directly target this bottleneck? (Select two.)

- A. Increase the training epoch count
- B. Upgrade compute cores alone while keeping the same link
- C. Increase the number of generated tokens
- D. Keep reusable intermediate tensors resident on the GPU
- E. Use a faster supported host-device interconnect

### Question 8: Confidential computing

A company encrypts stored files and network traffic but also wants to protect sensitive inputs while an AI workload processes them. Which technology addresses this additional requirement?

- A. Model pruning
- B. Dynamic batching
- C. Data augmentation
- D. Confidential computing using a trusted execution environment

### Question 9: RAG citations

A compliance assistant must provide answers that auditors can verify against source documents. Which design best supports this requirement?

- A. Return answers with citations linked to retrieved passages
- B. Remove document identifiers before generation
- C. Increase maximum output length
- D. Use a higher temperature to produce detailed explanations

### Question 10: Response relevancy and faithfulness

A RAG assistant answers the question directly but invents a policy exception not supported by any retrieved passage. Which metric most directly detects the unsupported claim?

- A. Faithfulness to retrieved context
- B. Response relevancy
- C. Retriever latency
- D. Tokens per second

### Question 11: Prompt learning

Which two approaches can adapt model behavior while keeping the original pretrained weights frozen? (Select two.)

- A. Full fine-tuning
- B. LoRA with a frozen base model
- C. Replacing the pretrained model with random weights
- D. Soft prompt tuning
- E. Training from scratch

### Question 12: Chunking

A retrieval system indexes entire 80-page manuals as single documents. Search results contain too much unrelated text. What change should be tried first?

- A. Quantize the generator
- B. Split manuals into coherent, searchable passages
- C. Remove all metadata and headings
- D. Increase the generation temperature

### Question 13: RAPIDS pipeline

Which two design choices can improve a large RAPIDS data science pipeline? (Select two.)

- A. Use supported multi-GPU processing when appropriate
- B. Keep compatible intermediate data on the GPU
- C. Increase CPU frequency as the sole optimization
- D. Copy every intermediate result to the CPU
- E. Disable GPU parallelism

### Question 14: RAG retrieval

An internal assistant answers questions about policies updated every week. Which approach makes new policy content available without retraining the LLM?

- A. Increase the temperature
- B. Increase the number of attention heads
- C. Refresh the retrieval index and supply relevant passages at query time
- D. Freeze the document index and fine-tune once

### Question 15: NVIDIA NeMo

A team needs to customize a pretrained language model using parameter-efficient fine-tuning. Which NVIDIA framework is most directly intended for this development task?

- A. NVIDIA TensorRT
- B. NVIDIA NeMo
- C. NVIDIA cuDF
- D. NVIDIA Triton Inference Server

### Question 16: XGBoost

A team wants to train gradient-boosted decision trees using supported GPU acceleration. Which tool is most appropriate?

- A. cuGraph
- B. TensorRT
- C. A text tokenizer
- D. XGBoost

### Question 17: Container reproducibility

A training workflow works on one GPU server but fails on another because Python dependencies differ. Which action best improves environment consistency?

- A. Remove GPU drivers from both hosts
- B. Increase batch size on the second server
- C. Pin the container image version or digest and verify host compatibility
- D. Use the same floating latest tag without recording versions

### Question 18: Triton versus TensorRT

Which two statements correctly distinguish Triton Inference Server from TensorRT? (Select two.)

- A. Triton is primarily a gradient-based training framework
- B. TensorRT is a catalog of pretrained models
- C. Triton can expose models through inference APIs
- D. Triton automatically quantizes every deployed model
- E. TensorRT optimizes supported models for efficient inference

### Question 19: NeMo Guardrails

An enterprise chatbot should refuse requests outside an approved topic and apply predefined response policies. Which NVIDIA tool is designed for this purpose?

- A. NeMo Guardrails
- B. NGC Catalog
- C. TensorRT
- D. cuDF

### Question 20: Training versus inference

A model has been fine-tuned using Hugging Face Transformers with PyTorch on NVIDIA GPUs. Which tool is most directly associated with optimizing a compatible model for inference rather than training?

- A. PyTorch autograd
- B. An Adam optimizer
- C. A training data collator
- D. TensorRT

### Question 21: NGC Catalog

A developer needs a prebuilt GPU-optimized AI container instead of manually assembling libraries. Which NVIDIA resource is most relevant?

- A. A model tokenizer
- B. NGC Catalog
- C. cuML
- D. NeMo Guardrails

### Question 22: Memory pooling

A GPU preprocessing pipeline repeatedly allocates and frees temporary device buffers. Which technique most directly reduces allocation overhead?

- A. Use a larger language model
- B. Convert all arrays into Python strings
- C. Reuse allocations through a device memory pool
- D. Increase the CPU clock rate

### Question 23: cuML

After preprocessing a dataset on a GPU, a data scientist wants to run GPU-accelerated K-means clustering. Which library is most appropriate?

- A. NeMo Guardrails
- B. NGC Catalog
- C. cuDF
- D. cuML

### Question 24: Retrieval precision

A retriever returns ten passages, of which only two are relevant. Which metric directly measures the fraction of relevant retrieved passages?

- A. Perplexity
- B. Time to first token
- C. Recall@10
- D. Precision@10

### Question 25: Inference benchmarking

A team enables dynamic batching and observes higher requests per second but worse p95 latency. What is the best next step?

- A. Tune batch size and queue delay against the latency target
- B. Declare the change successful based only on throughput
- C. Increase the queue delay without measuring again
- D. Retrain the model to reduce classification loss

## Answer key and explanations

### Question 1 — B

**Domain:** Data Analysis and Visualization | **Difficulty:** fundamental

- **A (Incorrect):** Provides graph algorithms.
- **B (Correct):** Accelerates DataFrame joins and aggregations.
- **C (Incorrect):** Provides machine learning algorithms.
- **D (Incorrect):** Serves inference requests.

**Overall:** Accelerates DataFrame joins and aggregations.

### Question 2 — B

**Domain:** Experimentation | **Difficulty:** intermediate

- **A (Incorrect):** Batching does not inherently improve accuracy.
- **B (Correct):** Waiting can form larger batches but adds queue delay.
- **C (Incorrect):** Batching does not compress weights.
- **D (Incorrect):** Latency depends on workload and configuration.

**Overall:** Waiting can form larger batches but adds queue delay.

### Question 3 — B

**Domain:** Software Development | **Difficulty:** fundamental

- **A (Incorrect):** Pandas provides tabular data manipulation.
- **B (Correct):** Provides pretrained models, tokenizers and training utilities.
- **C (Incorrect):** cuGraph provides graph analytics.
- **D (Incorrect):** TensorRT is an inference optimization SDK.

**Overall:** Provides pretrained models, tokenizers and training utilities.

### Question 4 — D

**Domain:** Software Development | **Difficulty:** intermediate

- **A (Incorrect):** Accumulates gradients during training.
- **B (Incorrect):** Removes model parameters or structures.
- **C (Incorrect):** Learns prompt representations.
- **D (Correct):** Forms batches from queued compatible inference requests.

**Overall:** Forms batches from queued compatible inference requests.

### Question 5 — A, B

**Domain:** Experimentation | **Difficulty:** intermediate

- **A (Correct):** Measures coverage of required relevant evidence.
- **B (Correct):** Measures alignment with the query.
- **C (Incorrect):** Measures execution time.
- **D (Incorrect):** Measures resource use.
- **E (Incorrect):** Measures requests processed per unit time.

**Overall:** Measures coverage of required relevant evidence. Measures alignment with the query.

### Question 6 — C

**Domain:** Software Development | **Difficulty:** intermediate

- **A (Incorrect):** Does not address transfer mechanics.
- **B (Incorrect):** Increases computation rather than improving transfers.
- **C (Correct):** Page-locked buffers can support efficient DMA and asynchronous copies.
- **D (Incorrect):** Affects generated token selection.

**Overall:** Page-locked buffers can support efficient DMA and asynchronous copies.

### Question 7 — D, E

**Domain:** Software Development | **Difficulty:** advanced

- **A (Incorrect):** Adds training passes.
- **B (Incorrect):** Compute capacity alone does not increase transfer bandwidth.
- **C (Incorrect):** Adds generation work.
- **D (Correct):** Avoids redundant transfers.
- **E (Correct):** Can increase available transfer bandwidth.

**Overall:** Avoids redundant transfers. Can increase available transfer bandwidth.

### Question 8 — D

**Domain:** Trustworthy AI | **Difficulty:** intermediate

- **A (Incorrect):** Reduces model size or computation.
- **B (Incorrect):** Groups inference requests.
- **C (Incorrect):** Creates training data variations.
- **D (Correct):** Protects data in use within an isolated execution environment under its threat model.

**Overall:** Protects data in use within an isolated execution environment under its threat model.

### Question 9 — A

**Domain:** Trustworthy AI | **Difficulty:** intermediate

- **A (Correct):** Traceable sources allow auditors to inspect supporting evidence.
- **B (Incorrect):** This makes source tracing harder.
- **C (Incorrect):** Longer output is not evidence of correctness.
- **D (Incorrect):** Randomness does not establish provenance.

**Overall:** Traceable sources allow auditors to inspect supporting evidence.

### Question 10 — A

**Domain:** Experimentation | **Difficulty:** intermediate

- **A (Correct):** Faithfulness evaluates whether claims are supported by the context.
- **B (Incorrect):** An answer can be relevant while unsupported.
- **C (Incorrect):** Latency measures time.
- **D (Incorrect):** This measures generation throughput.

**Overall:** Faithfulness evaluates whether claims are supported by the context.

### Question 11 — B, D

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** intermediate

- **A (Incorrect):** Updates the original model weights.
- **B (Correct):** Trains low-rank adapter parameters rather than original weights.
- **C (Incorrect):** Discards learned knowledge.
- **D (Correct):** Learns prompt embeddings while freezing base weights.
- **E (Incorrect):** Learns model weights from initialization.

**Overall:** Trains low-rank adapter parameters rather than original weights. Learns prompt embeddings while freezing base weights.

### Question 12 — B

**Domain:** Software Development | **Difficulty:** intermediate

- **A (Incorrect):** Quantization changes numerical precision, not chunk boundaries.
- **B (Correct):** Smaller meaningful chunks improve retrieval granularity.
- **C (Incorrect):** This can discard useful retrieval signals.
- **D (Incorrect):** This affects sampling rather than retrieval granularity.

**Overall:** Smaller meaningful chunks improve retrieval granularity.

### Question 13 — A, B

**Domain:** Data Analysis and Visualization | **Difficulty:** intermediate

- **A (Correct):** Can distribute suitable workloads across GPUs.
- **B (Correct):** Avoids unnecessary host-device transfers.
- **C (Incorrect):** Does not exploit GPU processing.
- **D (Incorrect):** Adds transfer overhead.
- **E (Incorrect):** Removes a key acceleration mechanism.

**Overall:** Can distribute suitable workloads across GPUs. Avoids unnecessary host-device transfers.

### Question 14 — C

**Domain:** Software Development | **Difficulty:** intermediate

- **A (Incorrect):** Sampling randomness does not update knowledge.
- **B (Incorrect):** Architecture changes do not expose new documents.
- **C (Correct):** RAG makes updated external evidence available during generation.
- **D (Incorrect):** A frozen index cannot reflect subsequent changes.

**Overall:** RAG makes updated external evidence available during generation.

### Question 15 — B

**Domain:** Software Development | **Difficulty:** fundamental

- **A (Incorrect):** TensorRT focuses on inference optimization.
- **B (Correct):** NeMo supports model development and customization.
- **C (Incorrect):** cuDF handles DataFrame operations.
- **D (Incorrect):** Triton serves trained models.

**Overall:** NeMo supports model development and customization.

### Question 16 — D

**Domain:** Data Analysis and Visualization | **Difficulty:** fundamental

- **A (Incorrect):** Focuses on graph analytics.
- **B (Incorrect):** Optimizes neural network inference.
- **C (Incorrect):** Splits text into tokens.
- **D (Correct):** Supports gradient-boosted trees with GPU acceleration.

**Overall:** Supports gradient-boosted trees with GPU acceleration.

### Question 17 — C

**Domain:** Software Development | **Difficulty:** intermediate

- **A (Incorrect):** GPU workloads still need compatible drivers.
- **B (Incorrect):** Does not resolve dependency mismatches.
- **C (Correct):** A pinned image fixes packaged dependencies; host compatibility remains necessary.
- **D (Incorrect):** The tag can change over time.

**Overall:** A pinned image fixes packaged dependencies; host compatibility remains necessary.

### Question 18 — C, E

**Domain:** Software Development | **Difficulty:** intermediate

- **A (Incorrect):** Triton is a serving system.
- **B (Incorrect):** NGC Catalog distributes model artifacts.
- **C (Correct):** Triton supports production serving interfaces.
- **D (Incorrect):** Serving does not imply automatic quantization.
- **E (Correct):** This is its primary purpose.

**Overall:** Triton supports production serving interfaces. This is its primary purpose.

### Question 19 — A

**Domain:** Trustworthy AI | **Difficulty:** fundamental

- **A (Correct):** Supports programmable controls for LLM application behavior.
- **B (Incorrect):** Distributes software artifacts.
- **C (Incorrect):** Optimizes inference rather than conversation policy.
- **D (Incorrect):** Provides DataFrame processing.

**Overall:** Supports programmable controls for LLM application behavior.

### Question 20 — D

**Domain:** Software Development | **Difficulty:** intermediate

- **A (Incorrect):** Computes gradients for training.
- **B (Incorrect):** Updates trainable parameters.
- **C (Incorrect):** Prepares training batches.
- **D (Correct):** Optimizes supported models for inference.

**Overall:** Optimizes supported models for inference.

### Question 21 — B

**Domain:** Software Development | **Difficulty:** fundamental

- **A (Incorrect):** Converts text into tokens.
- **B (Correct):** Distributes GPU-optimized containers and other AI artifacts.
- **C (Incorrect):** Implements classical ML algorithms.
- **D (Incorrect):** Provides application guardrails.

**Overall:** Distributes GPU-optimized containers and other AI artifacts.

### Question 22 — C

**Domain:** Software Development | **Difficulty:** intermediate

- **A (Incorrect):** Increases resource demand.
- **B (Incorrect):** Adds conversion overhead.
- **C (Correct):** Reuses allocated memory and reduces allocation overhead.
- **D (Incorrect):** Does not directly eliminate device allocations.

**Overall:** Reuses allocated memory and reduces allocation overhead.

### Question 23 — D

**Domain:** Data Analysis and Visualization | **Difficulty:** fundamental

- **A (Incorrect):** Controls application behavior.
- **B (Incorrect):** Distributes software artifacts.
- **C (Incorrect):** Prepares tabular data but is not the clustering library.
- **D (Correct):** Provides GPU-accelerated classical ML including clustering.

**Overall:** Provides GPU-accelerated classical ML including clustering.

### Question 24 — D

**Domain:** Experimentation | **Difficulty:** intermediate

- **A (Incorrect):** Perplexity evaluates token prediction likelihood.
- **B (Incorrect):** TTFT measures response timing.
- **C (Incorrect):** Recall measures coverage of relevant items, not their fraction among retrieved items.
- **D (Correct):** Precision is relevant retrieved items divided by retrieved items.

**Overall:** Precision is relevant retrieved items divided by retrieved items.

### Question 25 — A

**Domain:** Experimentation | **Difficulty:** intermediate

- **A (Correct):** Benchmarking the trade-off helps meet the service objective.
- **B (Incorrect):** This ignores latency requirements.
- **C (Incorrect):** Further delay may violate the target.
- **D (Incorrect):** Training loss does not directly address queue delay.

**Overall:** Benchmarking the trade-off helps meet the service objective.
