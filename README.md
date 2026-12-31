# Weight Atlas

**Inspect LLM weights and inference cost, locally.** Weight Atlas is a web app for ML systems engineers and researchers. It visualizes `.safetensors` checkpoints down to single weights, estimates inference performance with a roofline model, and compares the estimate with a running vLLM server.

![Weight atlas of Qwen3-0.6B: one column per layer, one row per weight matrix](docs/atlas.png)

## Features

- **Weight atlas**: every weight matrix of a model in one view, by layer and projection, zoomable to exact values.
- **Quantization analysis**: outliers, kurtosis, and simulated int8 and int4 SQNR for each tensor.
- **Model diff**: relative change, SQNR and cosine distance between two checkpoints, for example a base model and its fine-tuned or quantized version.
- **Checkpoint validation**: NaN and Inf, missing shards, dead rows and columns, duplicate tensors. Also runs in CI from the command line.
- **Inference cost by tensor**: memory traffic, FLOPs and KV cache per decode step, by precision, sequence length and concurrency.
- **Roofline estimates**: upper bounds for throughput and lower bounds for TTFT and end-to-end latency on your machine, from the measured speed of its GPU. Includes MoE and sliding-window models.
- **Hardware view**: GPU, CPU, NUMA, interconnect and network, with a benchmark that measures the GPU's roofline.
- **Serving**: live vLLM metrics, a closed-loop load test, and bottleneck analysis against the roofline.

No runtime dependencies, no account, no telemetry. Checkpoints are read in place and never uploaded. The app contacts only the inference server you enter.

## Installation

Requires [Node.js](https://nodejs.org) 22.18 or newer. Clone this repository, then run in its folder:

```sh
npm install    # installs the build tools and builds the app
```

## Quick start

```sh
npm start                  # opens your Hugging Face cache
npm start -- ~/models      # or any folders and .safetensors files
```

Folders with the same name are listed with their parent folder, such as `run1/ckpt` and `run2/ckpt`. A file that you give directly is read with the `config.json` next to it.

On macOS the app opens in your browser. On Linux, open the link that is printed in the terminal, such as `http://127.0.0.1:4747/#token=…`. Without a checkpoint at hand, select **Load demo model** for a small synthetic model with planted defects.

The token in the link is new for every start. Without it, other users of the same machine could read your checkpoints through the port. The page keeps it until you close the tab, so use the link again for a second tab.

To run it on a remote GPU server:

```sh
npm start -- --no-open --port 4747          # on the server
ssh -L 4747:127.0.0.1:4747 user@server      # on your machine
```

Then open the link from the server's terminal on your machine.

## Usage

### Inspect weights

The **Atlas** shows layers from left to right and one row per projection. Each cell is an RMS thumbnail of its matrix. Where shapes allow, the hidden dimension is vertical, so an outlier feature forms a line across layers. Select a metric on the left to color the map, and double-click a matrix to open its heatmap.

![Heatmap of one MLP matrix of Qwen3-0.6B](docs/tensor.png)

The **Layers** view plots the quantiles of |w| for each projection over depth.

![Weight magnitude quantiles by layer](docs/depth.png)

The other views are **Treemap** (size on disk), **Findings** (validation results) and **Tensors** (all statistics as a table). The detail panel shows the distribution, the dynamic range against low-precision formats, and the singular value spectrum.

### Compare two models

Select a second checkpoint at the top. Tensors with the same name and shape are compared element by element. MLX, FP8 and int8 weights are unpacked on the fly, so a quantized model can be compared with its original.

![Relative change after 4-bit quantization of Qwen3-0.6B](docs/compare.png)

The **Compare** view also works across architectures. It contrasts attention type, KV heads, KV cache per token, MoE configuration, memory traffic and throughput bounds.

![Llama 3.2 3B and Qwen3 0.6B side by side](docs/versus.png)

### Estimate inference cost

The metrics under **Per decode step** color the atlas by memory traffic, FLOPs or KV cache. Change precision, prompt length or concurrency below the map to see what dominates, for example: "Above concurrency 13, KV cache traffic exceeds weight traffic."

![Memory traffic per matrix of Llama 3.2 3B at concurrency 32](docs/cost.png)

**Roofline** shows what the model needs: memory, bytes read and FLOPs for a prompt and for each decode step. After the benchmark it also shows the limits of your machine: maximum concurrency, throughput, TTFT, end-to-end latency, and throughput against concurrency. Choose the precision of weights and KV cache to see what quantization could gain.

Speed limits need the benchmark, because a spec sheet states what a GPU could reach, not what yours does. There is no estimate for hardware that you do not have.

![Roofline estimate for Llama 3.2 3B](docs/speed.png)

The roofline diagram places decode and prefill of the selected model on the measured ceilings of the GPU. It also shows the points of the benchmark, and the last load test of the same model on a local server.

![Roofline diagram with benchmark points, workload bounds and load test results](docs/roofline.png)

### Benchmark the hardware

**Hardware** shows utilization, clocks, power, throttling, PCIe and NVLink topology, NUMA nodes and network links. **Run benchmark** measures the memory bandwidth and the FP16/BF16 compute of every GPU, one after another, and also host memory bandwidth and storage throughput. For the storage it reads the largest model file, around the file cache. On a MacBook Pro with M5 Pro it takes 7 seconds. It also measures points along the roofline by multiplying a 512 MB matrix with batches of 1 to 1,024 vectors, the core operation of LLM inference.

All speed limits use these values. To judge how good they are, the page shows:

- **Best and median run.** The best run is the limit, because other programs can only make a run slower. If the median is far below it, something disturbed the benchmark, and the app says so.
- **What used the GPU before the start**: how busy it was, how much memory was in use, and on NVIDIA GPUs also by which programs.
- **The spec sheet** as a reference, where one is known.

The limit for several GPUs is the sum of what each of them reached. Choose on the Roofline page how many of them serve the model. To keep the benchmark away from GPUs that others use, set `CUDA_VISIBLE_DEVICES` before you start Weight Atlas.

The result stays on the machine that was measured: in `~/Library/Application Support/weightatlas` on macOS and in `~/.local/state/weightatlas` on Linux, or in `$XDG_STATE_HOME/weightatlas` if that is set.

![Bandwidth hierarchy and measured roofline of an Apple M5 Pro](docs/hardware.png)

### Test a vLLM server

**Serving** connects to vLLM and shows throughput, TTFT, ITL, queue and KV cache usage. The load test raises concurrency step by step, finds the highest throughput within your TTFT and ITL targets, and compares each level with the roofline. It also works with other OpenAI-compatible servers, without the live metrics. For these, choose the precision of the KV cache yourself.

![Load test of vLLM compared with the roofline](docs/server.png)

### Command line

```sh
npm start -- check ./my-model                                # print findings
npm start -- check ./my-model --baseline ./original          # and compare with another checkpoint
npm start -- check ./my-model --json --output report.json    # and save all statistics
```

To pass the report to another program, use `npm start --silent -- check ./my-model --json`. Without `--silent`, npm prints two lines of its own before it.

`check` exits with code 1 on a critical finding, so it can gate a CI pipeline. Change this with `--fail-on warning` or `--fail-on never`. Run `npm link` once to get a `weightatlas` command.

### Keyboard shortcuts

| Key | Action |
|---|---|
| Scroll, drag | Zoom, pan |
| Double-click, Enter | Open the tensor heatmap |
| `+` `-` `0` | Zoom in, zoom out, fit |
| `1` to `6` | Atlas, Treemap, Layers, Findings, Tensors, Compare |
| `[` `]` | Same tensor in the previous or next layer |
| `/` | Filter tensors |
| Esc | Back |

## Supported platforms

| | NVIDIA on Linux | Apple Silicon |
|---|---|---|
| Hardware and live metrics | through `nvidia-smi` | yes, but macOS hides power, clocks and temperature |
| GPU benchmark | needs PyTorch: start from your vLLM environment, or set `WEIGHTATLAS_PYTHON` | needs the Xcode command line tools |
| vLLM | yes | with [vllm-metal](https://github.com/vllm-project/vllm-metal) |

> [!NOTE]
> NVIDIA support was written against the documented output of `nvidia-smi` and has not been tested on real hardware yet. Reports are welcome.

Spec-sheet figures for reference are included for Apple M1 to M5, B200, H200, H100 SXM and NVL, A100 80GB, L40S, A10 and L4. Other GPUs show only the measurement.

## How it works

**Weight statistics** are exact: every element is read, in chunks, so models can be larger than memory. A result takes about 26 KB per matrix. The browser keeps the 40 newest results, up to 1 GB in total, and scans a file again when it has changed. For files opened from the page, the browser hides their folder, so their results are kept only until the page is closed.

**Roofline model.** Each pass over the model reads the weights and the KV cache from GPU memory once, and performs a known number of FLOPs. It takes at least the longer of the two times:

```
t_pass ≥ max( (weight bytes + KV cache bytes) / memory bandwidth, FLOPs / compute )
```

The pass over the prompt already yields the first token. So a request with *n* output tokens needs this pass and *n* − 1 decode steps, one after another:

```
t_alone ≥ t_prompt + (n − 1) × t_step
```

When *c* requests are in flight, an engine can put the prompts of some and the replies of others into the same pass, as vLLM does by default. Memory and compute are then busy at the same time, and only the totals count. While one request makes its *n* passes, the weights are read *n* times, and on average each of the *c* users has one request processed:

```
t_together ≥ max( (n × weight bytes + c × (n − 1) × KV cache bytes) / memory bandwidth,
                  c × (prompt FLOPs + (n − 1) × FLOPs per token) / compute )
```

The average latency is at least the longer of `t_alone` and `t_together`. Throughput per request is *n* divided by the latency. It includes the time for the prompt, so decoding alone can be faster.

Bandwidth and compute come from the benchmark. These are limits, not predictions. A test lets simulated engines try to beat them. None does, and the best ones come within 5%. The limits take for granted that:

- No engine uses the GPU better than the best run of the benchmark. Several GPUs count with the sum of their speeds.
- A pass yields one token for each request, so there is no speculative decoding.
- No prompt is in the prefix cache already.
- The model is much larger than the caches of the GPU.

Where something is not known, the limit uses the fastest case or leaves it out:

- **MoE**: a step reads at least the experts of one token, because all requests can be routed to the same ones. The app also shows what a step reads when they share as few as possible.
- **KV cache**: 16 bits for each number, unless the checkpoint asks for fewer or you choose another precision. For a load test, the type that vLLM reports counts.
- **Arithmetic with fewer than 16 bits**: the benchmark measures only 16 bits. Engines compute FP8, int8 and NVFP4 checkpoints with fewer, so their limits count only memory traffic. When you choose 8 or 4 bits yourself, the limits say that they are for 16-bit arithmetic.
- **Memory**: the engine also needs some for itself, so fewer requests fit than the app shows. On a Mac, what macOS recommends for the GPU counts as available.

**Validation so far.** vLLM 0.36 on an Apple M5 Pro reached 81 to 89% of the single-request bound with Llama 3.2 3B (4-bit), depending on prompt and output length. With Qwen3 0.6B (4-bit) it reached about 50%, and the analysis attributed the gap to a fixed overhead of about 1.5 ms per step.

<details>
<summary>Method details</summary>

- **Architectures**: the model type in `config.json` decides what each tensor does and how far each layer looks back. The sizes in the config must agree with the tensors, and every tensor needs a known purpose. Otherwise there is no estimate.
- **Cost per tensor** follows the same rules and adds up to the model total. KV cache traffic and attention FLOPs are attributed to the K and V projections. All experts of a layer share the least that a step reads. Embedding lookups count as zero.
- **SQNR** is `10 log10(signal energy / error energy)`; about 6 dB corresponds to one bit.
- **FP8 and int8 weights** are the stored numbers times a scale, which belongs to the whole matrix, a row, or a block. If the scale is missing or does not fit, the app shows no values.
- **Simulated quantization**: int4 is asymmetric with group size 32, int8 is symmetric per row. Both use plain rounding, so GPTQ or AWQ will do better. The numbers describe weight error, not model accuracy.
- **Load test**: closed loop with random token IDs, so prompts have an exact length and miss the prefix cache. Each level runs for at least 4 seconds after a warm-up.
- **Thumbnails** are 64 × 64 block RMS on a log scale. Tensors with more than two dimensions are flattened to a matrix.
- **Quantiles** in the Layers view come from exponent histograms, interpolated within each power of two.
- **Singular values** use every value of the matrix. They are available when the short side is at most 2048 and no value is NaN or infinity. A large embedding table can take a few minutes.
- **Directions above noise**: random noise has none in more than 99% of all cases. Rows and columns are first scaled to the same size. This keeps the rank, and without it, rounding errors in large rows look like structure. The limit is the Marchenko–Pastur edge plus the 99.9% point of the Tracy–Widom law. It depends on the energy of the whole matrix, so weak directions next to strong ones can be missing.

</details>

## Limitations

- Only `.safetensors`. GGUF and PyTorch pickle files are not supported.
- Quantized weights are unpacked for MLX, FP8 and int8. For GPTQ, AWQ, MXFP4 and the 4-bit weights of bitsandbytes and compressed-tensors, the app shows their size and number, but no values. The findings say how much of a model was not checked.
- For any other packing, such as BitNet, the NVFP4 files of NVIDIA, or the 4-bit experts of DeepSeek V4, the number of weights is unknown and there is no estimate.
- Estimates of speed and cost need a supported architecture: Llama, Mistral, Mixtral, Qwen2, Qwen2.5-VL, Qwen3, Qwen3-MoE, Gemma 2, Gemma 3, gpt-oss or GPT-2. For other models, such as DeepSeek V3 or Qwen3-Next, the app states why there is no estimate. Statistics, findings and comparisons work for every model.
- For checkpoints that engines compute with fewer than 16 bits, such as FP8, int8 and NVFP4, the limits count only memory traffic, and TTFT is unknown.
- For models that also read images, the estimate covers text only. The vision tower counts as memory, but not as work.
- Folders opened from the browser may miss symbolic links. Pass the Hugging Face cache on the command line instead.

## Development

```sh
npm run dev            # dev server with live reload
npm run format         # format all files
npm run lint           # check code and formatting
npm run build          # type check and production build
npm test
npm run test:browser   # tests the built app, needs Google Chrome
```

`src/core` contains parsing and analysis without browser or Node.js dependencies, `src/ui` the web app, and `src/node` the command line and local server.

## Contributing

Issues and pull requests are welcome. Most useful right now are results from NVIDIA hardware: the output of `nvidia-smi` and `nvidia-smi topo -m`, a screenshot of the Hardware page, and load test results. Remove anything confidential first. Please run `npm run lint`, `npm run build`, `npm test` and `npm run test:browser` before opening a pull request.

One commit only reformatted the code. To skip it in `git blame`, run `git config blame.ignoreRevsFile .git-blame-ignore-revs` once.

## License

[Apache License 2.0](LICENSE). Copyright 2026 Weight Atlas contributors. The bundled typeface, [Archivo](https://github.com/Omnibus-Type/Archivo), is licensed under the SIL Open Font License.
