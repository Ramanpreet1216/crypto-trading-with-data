@echo off
title Super Bot Unified Quant Terminal (Localhost Paper Mode)
cd /d "%~dp0"
echo Starting MariaDB if not running...
python -c "import pymysql; pymysql.connect(host='127.0.0.1', port=3307, user='root', password='').close()" 2>nul || (
    start "" /B "C:\wamp64\bin\mariadb\mariadb11.4.9\bin\mysqld.exe" --defaults-file="C:\wamp64\bin\mariadb\mariadb11.4.9\my.ini"
    timeout /t 3 /nobreak >nul
)
echo Launching Super Bot Dashboard on http://127.0.0.1:8500 ...
python app.py
pause
