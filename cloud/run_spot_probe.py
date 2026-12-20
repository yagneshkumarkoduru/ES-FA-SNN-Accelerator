"""ES-FA SHD spot probe.

Verifies that the g5.xlarge spot pool in us-east-1a can actually deliver an
instance right now.  Launches one spot instance with a trivial user data
script that does a training-like benchmark for two minutes, then shuts down.

Output is captured in the system console log and printed to stdout.

Usage:
    .venv-cloud\\Scripts\\python.exe cloud\\run_spot_probe.py
"""

import base64
import json
import time
import boto3

REGION = "us-east-1"
AMI = "ami-012ba162b9cd2729c"
INSTANCE_TYPE = "g5.xlarge"
SUBNET = "subnet-0de53e7b6d7caa40b"  # us-east-1a
SG = "sg-0b4d5550356f45927"
PROFILE = "esfa-shd-runner"
SPOT_PRICE = "0.60"

USER_DATA = """#!/bin/bash
set -e
exec > /var/log/probe.log 2>&1
echo "probe started $(date -u +%FT%TZ)"
echo "instance type: $(curl -s http://169.254.169.254/latest/meta-data/instance-type)"
echo "az: $(curl -s http://169.254.169.254/latest/meta-data/placement/availability-zone)"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -L
  echo "GPU present"
else
  echo "no nvidia-smi"
fi
python3 - <<'PY'
import torch, time
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    x = torch.randn(1024, 1024, device="cuda")
    t = time.time()
    for _ in range(50):
        x = x @ x
    torch.cuda.synchronize()
    print("gemm 50x", time.time() - t, "s")
PY
echo "probe done"
shutdown -h now
"""


def main() -> None:
    ec2 = boto3.client("ec2", region_name=REGION)
    print(f"Requesting spot {INSTANCE_TYPE} in {SUBNET} (max ${SPOT_PRICE}/h) ...")
    resp = ec2.run_instances(
        ImageId=AMI,
        InstanceType=INSTANCE_TYPE,
        MinCount=1,
        MaxCount=1,
        SubnetId=SUBNET,
        SecurityGroupIds=[SG],
        InstanceMarketOptions={
            "MarketType": "spot",
            "SpotOptions": {
                "MaxPrice": SPOT_PRICE,
                "SpotInstanceType": "one-time",
                "InstanceInterruptionBehavior": "stop",
            },
        },
        InstanceInitiatedShutdownBehavior="stop",
        IamInstanceProfile={"Name": PROFILE},
        MetadataOptions={
            "HttpEndpoint": "enabled",
            "HttpTokens": "required",
            "HttpPutResponseHopLimit": 1,
        },
        BlockDeviceMappings=[
            {
                "DeviceName": "/dev/sda1",
                "Ebs": {
                    "VolumeSize": 40,
                    "VolumeType": "gp3",
                    "Encrypted": True,
                    "DeleteOnTermination": True,
                },
            }
        ],
        UserData=base64.b64encode(USER_DATA.encode("utf-8")).decode("ascii"),
        TagSpecifications=[
            {
                "ResourceType": "instance",
                "Tags": [
                    {"Key": "Name", "Value": "esfa-shd-spot-probe"},
                    {"Key": "Project", "Value": "ES-FA"},
                ],
            }
        ],
    )
    iid = resp["Instances"][0]["InstanceId"]
    print(f"Spot instance launched: {iid}")

    # Wait for the instance to finish and stop (user data shuts it down).
    print("Waiting for probe to complete (up to 15 min) ...")
    deadline = time.time() + 900
    while time.time() < deadline:
        time.sleep(15)
        inst = ec2.describe_instances(InstanceIds=[iid])["Reservations"][0]["Instances"][0]
        state = inst["State"]["Name"]
        if state == "stopped":
            break
        print(f"  state: {state}")
    else:
        print("Timed out waiting for stop.")
        return

    print("Fetching console log ...")
    time.sleep(30)
    out = ec2.get_console_output(InstanceId=iid)
    log = out.get("Output", "")
    print("--- CONSOLE LOG ---")
    print(log[-4000:])
    print("--- END ---")
    ec2.terminate_instances(InstanceIds=[iid])
    print("Probe instance terminated.")


if __name__ == "__main__":
    main()
