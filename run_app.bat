@echo off
echo Starting AI Research Assistant...
call .\.venv\Scripts\activate.bat
call streamlit run frontend.py
pause
