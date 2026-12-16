set -e
cd "$(dirname "$0")"
python src/step4_methods.py fit TKY 20000 > logs/s4_fit_TKY.log 2>&1
python src/step4_methods.py apply TKY val,test 1.0 > logs/s4_TKY.log 2>&1
python src/step4_methods.py apply NYC val,test 1.0 > logs/s4_NYC.log 2>&1
python src/step5_metrics.py > logs/s5_metrics.log 2>&1
python src/merge_final.py > logs/merge.log 2>&1
echo DONE
