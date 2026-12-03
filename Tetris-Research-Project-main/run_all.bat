@echo off
REM Runs the whole experiment in order and stops at the first step that fails.
REM Start it from PowerShell in the project folder with:
REM     .\run_all.bat 2>&1 | Tee-Object run_log.txt
cd /d "%~dp0"

echo === [1/7] Tests ===
python -u -m unittest test_rl_env test_lookahead || goto :fail

echo === [2/7] Genetic algorithm, without and with the well ===
python -u genetic_algorithm.py || goto :fail

echo === [3/7] RL training ===
python -u train_rl.py || goto :fail

echo === [4/7] Evaluation: every agent except the two slow search agents ===
python -u evaluate.py --agents greedy_lee greedy_lee_well greedy_ga greedy_ga_well rl_well rl_kate_s123 rl_kate_s456 rl_kate_s789 hybrid_kate hybrid_well || goto :fail
python -u plot_results.py || goto :fail

echo === [5/7] Evaluation: Felix's search, without the well ===
python -u evaluate.py --append --agents search_ga || goto :fail

echo === [6/7] Evaluation: Felix's search, with the well ===
python -u evaluate.py --append --agents search_ga_well || goto :fail

echo === [7/7] Figures ===
python -u plot_results.py || goto :fail

echo.
echo === ALL DONE ===
exit /b 0

:fail
echo.
echo === STOPPED: the step above failed. See the error just before this line. ===
exit /b 1
