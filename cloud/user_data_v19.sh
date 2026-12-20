#!/bin/bash
set -uo pipefail
exec > /var/log/shd.log 2>&1
echo "ES-FA SHD v19 cloud run starting $(date -u +%FT%TZ)"
shutdown -h +1440 "watchdog" || true
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y python3-pip curl gzip zip ca-certificates
pip3 install --break-system-packages --quiet awscli || echo "awscli install failed"
export AWS_DEFAULT_REGION=us-east-1
BUCKET="${ESFA_BUCKET:?set ESFA_BUCKET to the private run bucket}"
RUN=shd/20260927-160854
(
  while true; do
    sleep 600
    cp /var/log/shd.log /tmp/shd_heartbeat.log 2>/dev/null || true
    aws s3 cp /tmp/shd_heartbeat.log "s3://$BUCKET/$RUN/shd_console.log" --no-progress 2>/dev/null || true
    if [ -d /opt/shd/results ]; then
      rm -f /tmp/shd_results_latest.zip
      (cd /opt/shd && zip -qr /tmp/shd_results_latest.zip results) 2>/dev/null || true
      aws s3 cp /tmp/shd_results_latest.zip "s3://$BUCKET/$RUN/shd_results_latest.zip" --no-progress 2>/dev/null || true
    fi
  done
) &
HEARTBEAT_PID=$!
mkdir -p /opt/shd && cd /opt/shd
aws s3 cp "s3://$BUCKET/$RUN/shd_bundle.tgz" bundle.tgz --no-progress
tar xzf bundle.tgz
aws s3 cp "s3://$BUCKET/$RUN/run_shd.sh" run_shd.sh --no-progress
chmod +x run_shd.sh
mkdir -p data/SHD
aws s3 cp "s3://$BUCKET/data/shd_train.h5" data/SHD/shd_train.h5 --no-progress
aws s3 cp "s3://$BUCKET/data/shd_test.h5" data/SHD/shd_test.h5 --no-progress
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "GPU present"
  DEVICE=cuda
  THREADS=0
else
  echo "no GPU"
  DEVICE=cpu
  THREADS=$(nproc)
fi
bash run_shd.sh "$DEVICE" "$THREADS" "rsfa"
mkdir -p /opt/out
cp -r results /opt/out/ 2>/dev/null || echo "WARNING: no results directory to copy"
(cd /opt/out && zip -qr /opt/shd_results.zip results) 2>/dev/null || echo "WARNING: final zip failed"
kill "$HEARTBEAT_PID" 2>/dev/null || true
sleep 2
cp /var/log/shd.log /opt/shd_console.log
aws s3 cp /opt/shd_results.zip "s3://$BUCKET/$RUN/shd_results.zip" --no-progress || echo "WARNING: results upload failed"
aws s3 cp /opt/shd_console.log "s3://$BUCKET/$RUN/shd_console.log" --no-progress || echo "WARNING: final log upload failed"
echo "ES-FA SHD v19 done $(date -u +%FT%TZ)"
shutdown -h now
