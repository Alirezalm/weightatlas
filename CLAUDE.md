# Weight Atlas

A local web app and command line tool that inspects downloaded LLM checkpoints (`.safetensors`), measures the machine it runs on, and calculates how fast the model could run there.

Testing or monitoring a running inference server is out of scope. Other tools, such as the benchmark of vLLM and AIPerf, do that.

## The rule that decides everything: no guessed numbers

People use this tool to make decisions, so a missing number is better than a wrong one. Every number shown must be one of:

| Source | Meaning |
|---|---|
| Read | Taken from the checkpoint, its config, or the operating system |
| Measured | Benchmark on this machine |
| Calculated | Exact arithmetic on numbers that were read or measured |
| Entered | Typed by the user, such as prompt length or concurrency |

- If a model architecture, layer type, or weight format is not explicitly supported, say so and show no estimate. Never fall back to a default.
- Call something an upper or lower bound only if it holds in every case. An average or a typical value is not a bound.
- Label simulated results as simulated, for example int4 SQNR.
- Speed limits use only what the benchmark measured on this machine. A spec sheet may stand next to a measurement for reference, and nowhere else.

Some existing code does not follow this yet. New code must.

## Commands

```sh
npm install                        # also builds the app
npm run build                      # type check, then build dist/
npm run typecheck
npm run lint                       # lint and formatting, changes nothing
npm run format                     # format all files
npm test                           # all tests except the browser tests
npm run test:browser               # built app in Google Chrome, run the build first
node --test test/core.test.ts      # one file
npm start -- ~/models              # run the built app
npm start -- check ./my-model      # print findings
npm run dev                        # live reload, but without the local server
```

- `npm start` runs `dist/`. Run `npm run build` first, or you will test old code.
- `npm run dev` has no `/api`. Use it for the demo model and for files opened in the page. Hardware and models passed on the command line need `npm run build && npm start`.
- `npm run test:browser` also tests `dist/`. It needs Google Chrome and fails on any console error.
- `test/machine.test.ts` takes about 7 seconds because it waits for slow system commands that describe the machine. `test/bench.test.ts` takes about 9 seconds because it runs the benchmark with fake GPUs. `test/core.test.ts` takes about 6 seconds because of one large matrix. `test/arch.test.ts` takes about 10 seconds, and `diagram`, `cost`, `perf` and `bounds` take 4 to 7, because they load the names of all tensors of every published model. The other files take 2 seconds or less. `npm test` runs them at the same time.

## Layout

| Folder | Contents | May import |
|---|---|---|
| `src/core` | Parsing, statistics, cost model. All numbers come from here. | Nothing from Node.js or the DOM |
| `src/node` | Command line, local server, hardware readings, benchmark | `src/core`, Node.js |
| `src/ui` | Web app without a framework. Should not calculate model numbers itself. | `src/core`, the DOM |
| `test` | Tests with the Node.js test runner, and Playwright tests in `test/browser` | |

`npm run lint` enforces these imports, except for the DOM in `src/core`.

How a scan flows: `discover.ts` groups files into models, `model.ts` reads headers into tensors, `packed.ts` finds out how quantized ones are stored and which scale they need, `jobs.ts` defines the work, workers run it (`src/ui/worker.ts` or `src/node/worker.ts`), `scan.ts` calculates the statistics, and `findings.ts` turns them into findings.

How an estimate flows: `arch.ts` has an adapter for each supported `model_type`. It gives every tensor a role, states what every layer keeps of earlier tokens, and checks the sizes in the config against the tensors. If something does not fit, it returns the reason as a sentence, and the app shows it instead of an estimate. `perf.ts` turns the result into a `Shape`, then `estimate` applies the roofline. `diagram.ts` puts the tensors of one layer into the order in which data passes them. `cost.ts` splits the same total over single tensors. The two must always add up, and `test/cost.test.ts` checks it. In `test/bounds.test.ts`, simulated engines try to beat the limits. Extend it when a limit changes.

To support another architecture:

1. Store the config and tensor names of a published model with `test/models/fetch.ts`. The tests of all supported models then include it, also the one for the diagram of a layer.
2. Add the adapter. Take the default values and the rules for the layers from the source code of Hugging Face Transformers, not from memory.
3. Add the numbers that the authors state to `test/arch.test.ts`, and the name to the supported architectures in `README.md`.

## Workflow

1. Work on a branch: `fix/...`, `feat/...`, or `chore/...`. One topic per branch.
2. For a bug, first write a test that fails because of it.
3. Make the change. Keep unrelated cleanup out of it.
4. Run `npm run lint`, `npm run build`, `npm test`, and `npm run test:browser`. For UI changes, also open the built app and check the page.
5. Update `README.md` in the same change if behavior, commands, or limitations changed, and `docs/methods.md` if a calculation changed. Run every command you document.
6. Commit and push only when asked. CI runs the same four commands on Linux and macOS, with Node.js 22.18 and 24.

If `PLAN.md` exists in the root folder, it is the local work plan. Read it before starting a task and tick off finished items. It is ignored by Git and must stay that way.

## Checking numbers

- Compare a new or changed statistic with an independent calculation, such as numpy on a real checkpoint. A test that repeats the formula from the code proves nothing.
- For a new weight format, compare the unpacked weights with the original model. The difference must be the rounding error of the format and nothing more.
- Test estimates with the configs and tensor names of published models. Made-up configs miss fields that real ones leave out.
- When a result changes, bump `CACHE` in `src/ui/app.ts`. Otherwise browsers keep showing old results.

## Conventions

- No runtime dependencies. Development dependencies need a good reason.
- Imports include the `.ts` extension, and types use `import type`. Node.js runs the tests without compiling, so enums, namespaces, and constructor parameter properties are not allowed.
- Read tensors in chunks (`rowsPerChunk`). Never load a whole tensor, because models can be larger than memory.
- Handle NaN and infinity in every loop over values. Broken checkpoints are what this tool is for.
- Comments explain why, not what.
- Text in the app uses short, plain sentences and says what to do next when something is missing.

## Security

- The server listens on `127.0.0.1` only and rejects foreign `Host` headers.
- Model files are addressed by index. Absolute paths never reach the browser.
- Every `/api` request needs the access token in the `X-Weight-Atlas` header, which other websites cannot send. Actions are POST requests.
- The token is random for every start and part of the printed link. Never put it on a command line, because other users can read those, or in the path or query of a URL. The link uses `127.0.0.1`, because Chrome tries `::1` first for `localhost`, and there another user could listen.
- The app contacts no other server.
