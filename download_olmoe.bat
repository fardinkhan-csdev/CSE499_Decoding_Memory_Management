@echo off
title OLMoE-1B-7B Downloader (D:\hf_cache)
set HF_HOME=D:\hf_cache
set HF_HUB_CACHE=D:\hf_cache\hub
python "%~dp0scripts\download_olmoe.py"
echo.
pause
