# Local Windows deployment and benchmark notes

The current deployment is **`NINF-Q4-ARJ-004`**, based on upstream `22fefbb3`.
`L:\Temp\ninfer\testDeploy` contains `ninfer.exe`, `ninfer-serve.exe`,
`ninfer-perplexity.exe`, and their runtime DLLs. Each executable reports the
deployment ID at startup, through `--version`, and in Windows file metadata.
Increment the ID on each deployment.

`startServer.cmd` serves Qwen4-35B-A3B as `qwen4-35b-a3b` on
`0.0.0.0:11435`, using a 262,144-token window, eight lanes, FP8 KV, Vision,
and DFlash2 with a seven-token draft window. To test through llama-swap,
point its Qwen4 launch command at the deployed `ninfer-serve.exe`, add
`--thinking-loop-kick` if desired, and check the startup banner.

## Validation

- The bundled zlib-enabled FFmpeg DLLs decoded a red PNG in a Vision chat
  request with DFlash2 enabled.
- The original `qwen3_8_27b_nvfp4full.ninfer` passed the embedded DFlash2 smoke
  test. The tested NVFP4 linear projections matched an independent CPU
  reference. Qwen4 and the separate Qwen3.8 DFlash2 artifact also passed
  smoke tests.
- Fixed a clang-cl alignment fault that caused `0xC0000005` in the
  context-cache recovery evaluator under sustained concurrency. The fix
  passed ten rounds each of **4 × 32K** and **8 × 16K**, completing all
  120 streaming requests.
- The phase-change regression test and 20 mixed concurrent requests passed
  with DFlash2, covering natural and budget-forced thinking closure.

## Long-context results

The [public benchmark tables](../README.md#rtx-5090-measurements) use direct
loopback measurements rather than llama-swap. All 48 long-context retrieval
requests completed without a crash.

## Reasoning-loop kick experiment

The 36-request DFlash2 comparison showed no clear answer-quality gain.
In the first pass of the 15-task coding run, one
request triggered 15 times and still used all 22,000 output tokens thinking.
Other requests stalled without an activation. All 13 retries with a
1,024-token thinking budget produced source without a kick. The retries
also changed the prompt and output budget, so they do not isolate the
effect of the thinking budget.
