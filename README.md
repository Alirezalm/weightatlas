# Weight Atlas

Weight Atlas inspects the weights of large language models and the machine that they should run on. It reads downloaded checkpoints in the `.safetensors` format, measures how fast the GPU of the machine really is, and calculates from both how fast the model could run there at best.

It is a web app that runs on your own computer or GPU server, together with a command line tool for scripts. Checkpoints are read where they are and are never uploaded.

![The weights of Qwen3-0.6B: one column for each layer, one row for each type of weight matrix](docs/atlas.png)

## Why use it

Weight Atlas helps researchers and ML systems engineers to answer questions such as:

- Is this checkpoint complete and healthy, or does it contain NaN values, missing files or dead rows?
- What did fine-tuning or quantization change, and in which layers?
- Which matrices have outliers that make them hard to quantize?
- How much memory do the weights and the KV cache need for my prompt length and number of users?
- What is the highest throughput and the lowest latency that this model can reach on this machine?
- Is the model limited by memory bandwidth or by compute, and would quantization help?

It does not tell you how good the answers of a model are, or how much accuracy quantization costs. It also does not test a running server. For that, use a load testing tool such as the benchmark of vLLM or AIPerf, and compare its result with the limits shown here.

## What it does

The app has three pages.

### Models

This page shows what is inside a checkpoint.

- The **Atlas** draws every weight matrix of the model in one picture, with the layers from left to right. You can color it by magnitude, outliers, kurtosis, quantization error or cost, and zoom in until you see single values.
- The **Treemap** shows which tensors use the most space on disk. The **Layers** view shows how the size of the weights changes over the depth of the model.
- The **Findings** view lists problems: NaN and infinite values, missing files, dead rows and columns, duplicate tensors and unusual layers.
- The **Tensors** view is a table with all statistics. For a single matrix, the app also shows the distribution of its values, its singular values, and the simulated error of int8 and int4 quantization.
- The **Architecture** view draws one layer of the model as a diagram. It shows the steps in their real order, such as norms, attention and the feed-forward network, with the size of every matrix. Select a step to see its weights.
- The **Compare** view puts two models side by side. If they have the same tensors, for example a base model and its quantized version, every weight is compared with its counterpart.

### Hardware

This page describes the machine: GPUs, CPU, memory, network, and the connections between several GPUs. It shows live values such as utilization, clocks and temperature where the system provides them.

A short benchmark measures what limits inference in practice. It measures the memory bandwidth and the 16-bit compute of every GPU, the bandwidth of the main memory, and the speed of the storage that holds the models.

### Roofline

This page combines the model with the measured machine. You choose the prompt length, the output length, the number of concurrent requests and the precision. The page then shows:

- the highest possible throughput, for one request and for all requests together,
- the lowest possible time to first token (TTFT) and end-to-end latency,
- how many requests fit in the GPU memory,
- whether memory bandwidth or compute is the bottleneck.

These values are limits and not predictions. A real engine is slower, because it also needs time for scheduling, sampling and less efficient operations.

## Where the numbers come from

Weight Atlas does not guess. Every number has one of four sources:

| Source | Meaning |
|---|---|
| Read | Taken from the checkpoint, its configuration, or the operating system |
| Measured | Result of the benchmark on this machine |
| Calculated | Arithmetic on numbers that were read or measured |
| Entered | Typed by you, such as the prompt length |

If something is not known, the app says so and explains why. For example, there are no speed limits before the benchmark has run, and there is no estimate for a model architecture that is not supported. Values from a spec sheet are shown only as a reference next to a measurement.

## Installation

You need [Node.js](https://nodejs.org) 22.18 or newer, on macOS or Linux. Download the code, then install the build tools and build the app:

```sh
git clone https://github.com/Alirezalm/weightatlas.git
cd weightatlas
npm install
```

The app has no other dependencies at run time. Only the GPU benchmark needs one more tool:

| Machine | The GPU benchmark needs |
|---|---|
| Mac with Apple Silicon | the Xcode command line tools: `xcode-select --install` |
| Linux with NVIDIA GPUs | the NVIDIA driver, and Python with a version of PyTorch that can use the GPU |

## Usage

### Open a model

```sh
npm start                  # opens the models in your Hugging Face cache
npm start -- ~/models      # opens all models in a folder
```

Large models consist of many `.safetensors` files. The app shows them as one model if their names have numbers, such as `model-00001-of-00048.safetensors`, or if the file `model.safetensors.index.json` next to them lists them.

On macOS, the app opens in your browser. On Linux, open the link that is printed in the terminal. The link contains an access token that is new for every start.

If you have no checkpoint at hand, select **Load demo model**. It is a small synthetic model with some defects, so that you can see what the findings look like.

### Measure the machine

Open the **Hardware** page and select **Run benchmark**. It uses the GPU at full load, so stop other programs that use it first. The benchmark takes 7 seconds on a MacBook Pro with M5 Pro and about half a minute on a Jetson Orin NX.

The page shows the best run and the median run. If the two are far apart, another program has disturbed the measurement, and the app tells you. The result is stored on the machine, so you need to run the benchmark only once.

On a machine with NVIDIA GPUs, the benchmark uses the `python3` of your terminal. If PyTorch is installed in another environment, name its interpreter:

```sh
WEIGHTATLAS_PYTHON=~/my-env/bin/python npm start
```

### Use a remote GPU server

Weight Atlas has to run on the machine that has the GPUs. You can use it from your own computer through an SSH tunnel. Install it on the server and start it there:

```sh
npm start -- --no-open --port 4747
```

Then open a tunnel on your own computer, and open the link from the terminal of the server in your browser:

```sh
ssh -L 4747:127.0.0.1:4747 user@server
```

If the server has several GPUs, the benchmark measures each of them on its own, one after another. On the Roofline page, you choose how many of them serve the model. The limits then use the sum of their measured speeds and memory.

On a shared server, set `CUDA_VISIBLE_DEVICES` to keep the benchmark away from GPUs that other people use:

```sh
CUDA_VISIBLE_DEVICES=0,1 npm start -- --no-open --port 4747
```

### Use the command line

The `check` command scans a model without the app and prints the findings:

```sh
npm start -- check ./my-model                               # print the findings
npm start -- check ./my-model --baseline ./original         # also compare with another model
npm start -- check ./my-model --json --output report.json   # also save all statistics
```

It ends with exit code 1 if there is a critical finding, so you can use it in a CI pipeline to reject broken checkpoints. The option `--fail-on warning` makes it stricter, and `--fail-on never` turns this off. Run `npm start -- --help` to see all options.

If you run `npm link` once, you can use the command `weightatlas` in every folder instead of `npm start --`.

### Keyboard shortcuts

| Key | Action |
|---|---|
| Scroll, drag | Zoom and move the map |
| Double-click, Enter | Open the selected matrix |
| `+` `-` `0` | Zoom in, zoom out, show everything |
| `1` to `7` | Switch between the views of a model |
| `[` `]` | Go to the same matrix in the previous or next layer |
| `/` | Search for a tensor |
| Esc | Go back |

## How the limits are calculated

To generate one token, a GPU has to read all active weights and the KV cache from its memory, and to perform a known number of floating point operations (FLOPs). Both can happen at the same time, so one step takes at least as long as the slower of the two:

```
t_step ≥ max( bytes read / memory bandwidth, FLOPs / compute )
```

This is the roofline model. The bytes and the FLOPs follow from the tensors in the checkpoint and the architecture of the model. The bandwidth and the compute come from the benchmark. Where the exact cost depends on the engine or the input, the calculation uses the fastest case, so that the result stays a limit.

The limits assume that the engine produces one token for each request in a step, without speculative decoding, and that no part of the prompt is cached already. [Methods](docs/methods.md) describes the formulas, all assumptions, and how the weight statistics are calculated.

The limits have been compared with these real runs:

| Model | Machine | Engine | Reached throughput |
|---|---|---|---|
| Llama 3.2 3B, 4-bit | Apple M5 Pro | vLLM 0.36 | 81 to 89% of the limit |
| Qwen3 0.6B, 4-bit | Apple M5 Pro | vLLM 0.36 | about 50% of the limit |
| Qwen3 0.6B, BF16 | NVIDIA Jetson Orin NX 16 GB | Transformers 5.20 | 19% with 1 request, 22% with 16 requests |

No run was faster than its limit. How close an engine comes depends on how well it is optimized: Transformers is made for flexibility, vLLM for speed. For small models, the fixed overhead of each step also has a large effect.

## Supported models and hardware

### Model architectures

Statistics, findings and comparisons work for every model in the `.safetensors` format. Estimates of speed and memory traffic and the diagram of a layer need to know what each tensor does, so they work only for these architectures:

- Llama, Mistral and Mixtral
- Qwen2, Qwen2.5-VL (text only), Qwen3 and Qwen3-MoE
- Qwen3-Next, Qwen3.5 and Qwen3.6 (text only)
- Gemma 2 and Gemma 3
- gpt-oss
- DeepSeek V3, V3.1, V3.2, V4, V4.1 (text only) and R1
- Kimi K2 and Kimi K2.5 (text only)
- Muse Spark Open (text only)
- GLM-4.5, GLM-4.6, GLM-4.7, GLM-4.7-Flash and GLM-5
- MiniMax M2
- GPT-2

### Weight formats

| Format | Weight values | Speed limits |
|---|---|---|
| BF16 and FP16 | yes | yes |
| MLX quantization | yes | yes |
| FP8 and int8 | yes | from memory bandwidth only, without TTFT |
| GPTQ, AWQ, MXFP4, and 4-bit weights of bitsandbytes and compressed-tensors | no, only their number and size | yes |
| NVFP4, and the FP4 experts of DeepSeek V4 | no, only their number and size | from memory bandwidth only, without TTFT |
| Others, such as BitNet | no | no |

### Hardware

| Platform | Support | Tested on |
|---|---|---|
| Apple Silicon, macOS | Hardware page, benchmark and limits. macOS does not show power, clocks and temperature of the GPU to normal users. | M5 Pro |
| NVIDIA Jetson, Linux | Hardware page, benchmark and limits. CPU and GPU share the memory, and the system does not report how much of it the GPU uses. | Orin NX 16 GB with JetPack 6 |
| NVIDIA GPUs in workstations and servers, Linux | Hardware page, benchmark and limits, for one or several GPUs. | Not on real hardware yet. The automated tests simulate a server with eight GPUs. |
| Other machines | The Models page. There are no speed limits without a supported GPU. | |

## Limitations

- GGUF files and PyTorch `.bin` files are not supported.
- Models with other kinds of layers, such as Qwen4, GLM-5.4, Kimi K3 and Nemotron 3, have no speed estimate and no diagram yet.
- For FP8, int8, FP4 and NVFP4 checkpoints, the limits count only memory traffic. The benchmark measures 16-bit compute, and engines compute these models with 8 or 4 bits.
- For checkpoints with 32-bit weights, such as GPT-2, select a weight precision of 16 bits on the Roofline page. Engines such as vLLM load them with 16 bits, so they can be faster than the limits for the stored precision.
- For models that also read images or sound, the estimate covers only the text part.
- Some checkpoints contain extra layers for speculative decoding. The app names them, but the estimates leave them out.
- DeepSeek V4.1 has lookup tables with 197 billion parameters. The estimates do not count them as GPU memory, because an engine can keep them in main memory.
- DeepSeek V4 and V4.1 are supported with the original names of the tensors. MLX versions use others, so they have no estimate yet.
- For several GPUs, the time for sending data between them is not counted. The limits are still valid, but real systems can be further away from them.
- GPUs that are split into instances (MIG) cannot be measured.
- AMD and Intel GPUs are not supported, and Windows has not been tested.
- The browser cannot follow symbolic links when you open a folder from the page. For the Hugging Face cache, give the path on the command line instead.

## Privacy and security

Weight Atlas has no account and no telemetry, and it does not contact any other server. The local server accepts connections only from the same machine, which is why remote use needs an SSH tunnel. Every request for data needs the access token from the link, so other users of a shared machine cannot read your checkpoints through the open port. Keep the link private.

## Development

The project is written in TypeScript and has no runtime dependencies.

| Folder | Contents |
|---|---|
| `src/core` | File parsing, statistics and the cost model. All numbers come from here. |
| `src/node` | Command line, local server, hardware readings and benchmark |
| `src/ui` | Web app |
| `test` | Unit tests, and browser tests in `test/browser` |

```sh
npm run dev            # app with live reload, without the local server
npm run build          # check the types and build the app
npm run lint           # check the code and its formatting
npm run format         # format all files
npm test               # unit tests
npm run test:browser   # tests of the built app, needs Google Chrome
```

## Contributing

Bug reports, ideas and pull requests are welcome in the [issues](https://github.com/Alirezalm/weightatlas/issues) of this repository.

The most useful contributions at the moment are results from machines with NVIDIA GPUs in workstations and servers. Please include a screenshot of the Hardware page, the output of `nvidia-smi` and `nvidia-smi topo -m`, and, if you have it, the throughput that your engine reaches with a supported model. Remove confidential information first.

Before you open a pull request, please run `npm run lint`, `npm run build`, `npm test` and `npm run test:browser`. If you change how a number is calculated, please add a test that compares it with an independent source, such as numpy or the values that the authors of a model state.

One commit in the history only changed the formatting. Run `git config blame.ignoreRevsFile .git-blame-ignore-revs` once, and `git blame` will skip it.

## License

Weight Atlas is available under the [Apache License 2.0](LICENSE). You can use, change and distribute it, also commercially, under the terms of this license.

The app contains the typeface [Archivo](https://github.com/Omnibus-Type/Archivo), which is available under the SIL Open Font License 1.1.

## Developer

Weight Atlas is developed by Alireza Olama ([@Alirezalm](https://github.com/Alirezalm)).
