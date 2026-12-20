#!/bin/bash
echo "---PROCS---"
ps aux | grep -E "committee|python3" | grep -v grep | awk '{print $2, $11, $12, $13, $14}'
echo "---FILES---"
ls -la /opt/shd/committee/*.log /opt/shd/committee/*.json 2>/dev/null
echo "---TOPKLOG---"
cat /opt/shd/committee/topk_runner.log 2>/dev/null
echo "---BRACKETLOG---"
cat /opt/shd/committee/bracket_runner.log 2>/dev/null
echo "---TOP3LOG---"
cat /opt/shd/committee/eval_top3.log 2>/dev/null | tail -10
echo "DIAG DONE"
