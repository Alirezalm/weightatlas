# Methods

This page describes how Weight Atlas calculates its numbers. The [README](../README.md) explains what the tool does and how to use it.

## Limits of speed

### One request

Each pass over the model reads the weights and the KV cache from GPU memory once, and performs a known number of FLOPs. It takes at least the longer of the two times:

```
t_pass ≥ max( (weight bytes + KV cache bytes) / memory bandwidth, FLOPs / compute )
```

The pass over the prompt already yields the first token. So a request with *n* output tokens needs this pass and *n* − 1 decode steps, one after another:

```
t_alone ≥ t_prompt + (n − 1) × t_step
```

### Several requests

When *c* requests are in flight, an engine can put the prompts of some and the replies of others into the same pass, as vLLM does by default. Memory and compute are then busy at the same time, and only the totals count. While one request makes its *n* passes, the weights are read *n* times, and on average each of the *c* users has one request processed:

```
t_together ≥ max( (n × weight bytes + c × (n − 1) × KV cache bytes) / memory bandwidth,
                  c × (prompt FLOPs + (n − 1) × FLOPs per token) / compute )
```

The average latency is at least the longer of `t_alone` and `t_together`. Throughput per request is *n* divided by the latency. It includes the time for the prompt, so decoding alone can be faster.

### Assumptions

Bandwidth and compute come from the benchmark. A test lets simulated engines try to beat the limits. None does, and the best ones come within 5%. The limits take for granted that:

- No engine uses the GPU better than the best run of the benchmark. Several GPUs count with the sum of their speeds, and the time for sending data between them is left out.
- A pass yields one token for each request, so there is no speculative decoding. Layers that a checkpoint contains only for this purpose count neither as traffic nor as memory.
- No prompt is in the prefix cache already.
- The model is much larger than the caches of the GPU.

Where something is not known, the limit uses the fastest case or leaves it out:

- **Mixture of experts**: a step reads at least the experts of one token, because all requests can be routed to the same ones. The app also shows what a step reads when they share as few as possible. A shared expert works on every token, so it counts like a dense layer.
- **KV cache**: 16 bits for each number, unless the checkpoint asks for another precision, the model was trained with fewer bits, or you choose a precision yourself. Engines can have another default, so choose the precision that yours uses.
- **Lookup tables**, as in DeepSeek V4.1: a token needs only a few rows of them, and engines can keep them in main memory. They count neither as traffic nor as GPU memory.
- **Arithmetic with fewer than 16 bits**: the benchmark measures only 16 bits. Engines compute FP8, int8, FP4 and NVFP4 checkpoints with fewer, so their limits count only memory traffic. When you choose 8 or 4 bits yourself, the limits say that they are for 16-bit arithmetic.
- **Memory**: the engine also needs some for itself, so fewer requests fit than the app shows. On a Mac, what macOS recommends for the GPU counts as available. On a Jetson, all of the shared memory counts, although the system uses a part of it.

### Types of attention

What a token keeps in the cache and what later tokens read from it depends on the architecture:

- **Keys and values for each head**, as in Llama and Qwen3. A layer with a sliding window keeps and reads only the tokens in the window.
- **Latent attention**, as in DeepSeek V3, Kimi K2 and GLM-4.7-Flash. The keys and values of all heads are made from one short vector. Engines such as vLLM keep only this vector and calculate with it. Others, such as Transformers, keep all keys and values, which takes much more memory but fewer FLOPs. The limits count the memory of the first way and the FLOPs of the second, so they hold for both.
- **Sparse attention**, as in DeepSeek V3.2 and GLM-5. An index selects up to 2,048 earlier tokens, and attention reads only those. For this, the cache also holds a short key for each token, with 8 bits for each number and one 32-bit scale. A new token is compared with all of these keys, as soon as there are more tokens than the index selects. The limits count the memory traffic for this but not the FLOPs, because engines use 8 bits or fewer, and the benchmark measures only 16. The Roofline page states how many they are.
- **Compressed attention**, as in DeepSeek V4 and V4.1. One vector is the key and the value for all heads. A layer sees the last 128 tokens one by one, and earlier ones in groups that have one entry together. Some layers have an index that selects up to 512 of these groups. In V4.1, layers also use the entries or the selection of an earlier layer. A step reads them only once, so they count for the layer that made them. The models were trained with 4 or 8 bits for most of these numbers, and the limits count them like this. Tokens at the end that do not fill a group yet are left out.

- **Linear attention**, as in three of four layers of Qwen3-Next, Qwen3.5 and Qwen3.6. These layers do not keep the keys and values of earlier tokens. Each head has a matrix of 128 × 128 numbers instead, the state, and every token changes it. The layer also keeps the last three inputs of a convolution. So its part of the cache has the same size for any context length. The number of bits of the state is the one in the config, 32 for Qwen3.5 and Qwen3.6. If the config does not state it, or if you choose a precision for the KV cache, the state has 16 bits, the fewest that engines offer. The limits count that a step reads the state, but not that it writes it back, because engines can collect the changes of several tokens first, like vLLM with its option ReplaySSM. They also leave out the FLOPs for the state, because engines calculate it with 32 bits, and the benchmark measures only 16. The Roofline page states how many they are.

### Architecture and cost of a tensor

The model type in `config.json` decides what each tensor does and how far each layer looks back. The sizes in the config must agree with the tensors, and every tensor needs a known purpose. Otherwise there is no estimate.

The cost per tensor follows the same rules and adds up to the total of the model. KV cache traffic and attention FLOPs are attributed to the matrices that make the keys and values. All experts of a layer share the least that a step reads. Embedding lookups count as zero.

## Benchmark

The GPU benchmark copies and reads large blocks of memory, multiplies two square matrices, and multiplies a 512 MB matrix with batches of 1 to 1,024 vectors. The last one is the core operation of LLM inference, and its results are the points in the roofline diagram. Everything uses FP16 or BF16.

The best run is the limit, because other programs can only make a run slower. The app also shows the median, how busy the GPU was before the start, and on NVIDIA GPUs which programs used it, if the system reports them.

For the storage, the benchmark reads the largest model file without using the file cache of the system.

The result stays on the machine that was measured: in `~/Library/Application Support/weightatlas` on macOS and in `~/.local/state/weightatlas` on Linux, or in `$XDG_STATE_HOME/weightatlas` if that is set.

Spec sheet values for reference are included for Apple M1 to M5, B200, H200, H100 SXM and NVL, A100 80GB, L40S, A10 and L4.

## Weight statistics

Statistics are exact: every element is read, in chunks, so models can be larger than memory.

- **SQNR** is `10 log10(signal energy / error energy)`. About 6 dB corresponds to one bit.
- **FP8 and int8 weights** are the stored numbers times a scale, which belongs to the whole matrix, a row, or a block. If the scale is missing or does not fit, the app shows no values.
- **Simulated quantization**: int4 is asymmetric with group size 32, int8 is symmetric per row. Both use plain rounding, so GPTQ or AWQ will do better. The numbers describe the error of the weights, not the accuracy of the model.
- **Thumbnails** show the RMS of 64 × 64 blocks on a log scale. Tensors with more than two dimensions are flattened to a matrix.
- **Quantiles** in the Layers view come from exponent histograms, interpolated within each power of two.
- **Singular values** use every value of the matrix. They are available when the short side is at most 2048 and no value is NaN or infinity. A large embedding table can take a few minutes.
- **Directions above noise**: random noise has none in more than 99% of all cases. Rows and columns are first scaled to the same size. This keeps the rank, and without it, rounding errors in large rows look like structure. The limit is the Marchenko–Pastur edge plus the 99.9% point of the Tracy–Widom law. It depends on the energy of the whole matrix, so weak directions next to strong ones can be missing.

The browser keeps the 40 newest results, up to 1 GB in total, and scans a file again when it has changed. For files opened from the page, the browser hides their folder, so their results are kept only until the page is closed.
