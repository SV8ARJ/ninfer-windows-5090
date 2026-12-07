@echo off
setlocal
TITLE Ninfer Qwen-4
set "MODEL=L:\LLM_Models\Ninfer\models\qwen4_35b_a3b.ninfer"
if not exist "%MODEL%" (
    >&2 echo Model not found: "%MODEL%"
    exit /b 1
)

"%~dp0ninfer-serve.exe" "%MODEL%" ^
    --host 0.0.0.0 --port 11435 --model-id qwen4-35b-a3b ^
    --max-context 370000 --context-capacity auto --kv-dtype fp8 ^
    --memory-headroom 1GiB --prefill-chunk 4096 --max-concurrency 8 ^
    --vision --vision-memory-budget 1GiB ^
    --spec dflash2 --draft-tokens 7 --proposal-head full
	--host-cache-capacity 40GiB
exit /b %errorlevel%
