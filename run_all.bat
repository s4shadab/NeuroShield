@echo off
rem Reruns every experiment in the manuscript. Safe to restart: finished runs are skipped.
rem Edit the three dataset folders below if yours differ.
set UNSW=C:\data\UNSW-NB15
set CIC17=C:\data\CIC-IDS2017
set CIC18=C:\data\CIC-IDS2018
set OUT=rerun

if not exist cache\unsw.npz  python prepare.py unsw "%UNSW%" cache
if not exist cache\cic.npz   python prepare.py cic "%CIC17%" cache
if not exist cache\cicp.npz  python prepare.py cicp "%CIC17%" cache
if not exist cache\cic18.npz python prepare18.py "%CIC18%" cache

python run.py --ds unsw cic --methods frozen finetune replay derpp gram neuroshield ns2 ns2_oe ns2_rec --out %OUT%\results_v2
python run.py --ds cic --methods ns2_gauss --out %OUT%\results_v2
python run.py --ds cic cicp --alpha 0.06 --methods replay derpp ns2 --out %OUT%\results_a06
python run.py --ds cic --alpha 0.06 --methods ns2_gauss --out %OUT%\results_a06
python run.py --ds cicp --methods replay derpp ns2 --out %OUT%\results_ports
python run.py --ds cic18 --methods replay derpp gram neuroshield ns2 ns2_gauss --out %OUT%\results18
python run.py --ds cic18 --alpha 0.06 --methods replay derpp ns2 ns2_gauss --out %OUT%\results18_a06

python run.py --ds cic --alpha 0.06 --methods ns2_oe ns2_rec --out %OUT%\results_a06
python run.py --ds cic18 --alpha 0.06 --methods ns2_oe ns2_rec --out %OUT%\results18_a06
python run.py --ds cic cic18 --methods replay derpp ns2 --out %OUT%\results_sweep

python compare.py reference %OUT%
