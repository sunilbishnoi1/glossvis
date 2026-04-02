@echo off
REM Annotate a PDF with GlossVis

if "%~1"=="" (
    echo Usage: .\scripts\annotate.bat ^<paper.pdf^> [--api] [--api-key KEY]
    goto :eof
)

python src/start.py annot --pdf %1 %2 %3 %4 %5 %6 %7 %8 %9
