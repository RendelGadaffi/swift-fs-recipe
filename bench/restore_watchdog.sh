#!/bin/bash
# Watchdog: restore swift-fs serving in a probe-free window, then py-spy
# sample the EngineCore during counting. Safe for the parallel router session:
# if a probe allocates mid-load, kernel OOM kills ONLY this newcomer (retry).
chmod +x /tmp/pyspy/py_spy-0.4.4.data/scripts/py-spy 2>/dev/null
for attempt in $(seq 1 10); do
  while pgrep -f eval_probe > /dev/null 2>&1; do sleep 30; done
  sleep 10
  SPEC=1 bash ~/serve-flashstates-dflash.sh CONFIRM=1 > /tmp/launch_wd.log 2>&1
  healthy=0
  for i in $(seq 1 36); do
    sleep 10
    H=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:18010/v1/models)
    if [ "$H" = "200" ]; then healthy=1; break; fi
    if ! docker ps --filter name=flashstates --format "{{.Names}}" | grep -q flashstates; then break; fi
  done
  if [ "$healthy" = "1" ]; then
    echo "HEALTHY on attempt $attempt"
    EPID=$(docker exec flashstates ps -eo pid,cmd | grep -i "EngineCore" | grep -v grep | awk '{print $1}' | head -1)
    echo "EngineCore pid: $EPID"
    python3 /tmp/prof_cw.py > /tmp/wd_counting.log 2>&1 &
    WLPID=$!
    sleep 45
    docker cp /tmp/pyspy/py_spy-0.4.4.data/scripts/py-spy flashstates:/tmp/py-spy
    docker exec flashstates /tmp/py-spy record --pid "$EPID" --duration 25 --rate 200 --format speedscope --output /tmp/pyspy_counting.json --nonblocking 2>/tmp/pyspy_err.log
    docker cp flashstates:/tmp/pyspy_counting.json /tmp/pyspy_counting.json 2>/dev/null
    wait $WLPID
    tail -2 /tmp/wd_counting.log
    python3 /tmp/suite.py wd_restored > /tmp/wd_suite.log 2>&1
    tail -7 /tmp/wd_suite.log
    echo "WATCHDOG_DONE"
    exit 0
  fi
  echo "attempt $attempt failed (preflight/OOM), retrying in 60s"
  sleep 60
done
echo "WATCHDOG_EXHAUSTED"
exit 1
