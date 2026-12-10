@echo off
title Strata qwen4-35b-a3b-TheBi11iona1re/Qwen4-35B-A3B-OBLITERATED-Looped-Q4_K_M-GGUF
cd /d "D:\AI\Strata-SM_86\terminal"
"D:\AI\Strata-SM_86\terminal\.venv\Scripts\python.exe" "D:\AI\Strata-SM_86\terminal\serve\server.py" "--engine" "strata" "--config" "D:\AI\Strata-SM_86\terminal\strata-qwen4-35b-a3b-thebi11iona1re\qwen4-35b-a3b-obliterated-looped-q4_k_m-gguf.json" "--port" "11072" "--open"
if errorlevel 1 pause
