@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
echo === Перевод звонка: запуск ===
echo Папка: %CD%
echo.
".venv\Scripts\python.exe" scripts\live_translate.py %*
if errorlevel 1 (
  echo.
  echo Запуск завершился ошибкой — см. сообщения выше.
)
echo.
echo Окно закрыто. Нажмите любую клавишу, чтобы закрыть консоль.
pause >nul
