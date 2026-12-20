#!/bin/bash
echo "---PROCS---"
ps aux | grep python3 | grep -v grep | awk '{print $2, $3, $4, $11, $12, $13}'
echo "---LOGS---"
ls -la /opt/shd/committee/final_top4x.log /opt/shd/committee/final_top3x.log 2>/dev/null
echo "---CONTENT---"
cat /opt/shd/committee/final_top4x.log 2>/dev/null | tail -15
echo "---GPU---"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
echo "DIAG2 DONE"
