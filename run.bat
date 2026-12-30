@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\activate.bat" (
    echo Virtual environment not found.
    echo First run: py -3.13 -m venv venv
    echo Then: venv\Scripts\activate
    echo Then: pip install -r requirements.txt
    pause
    exit /b 1
)
call venv\Scripts\activate.bat
streamlit run app.py
