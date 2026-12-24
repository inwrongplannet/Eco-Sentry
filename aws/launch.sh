#!/usr/bin/env bash
# Creates the key pair, firewall rule and N servers (launch.sh <type> <count>). Uses money or credits: run only after approval.
set -euo pipefail
export AWS_PROFILE=ecosentry AWS_REGION=us-east-1 AWS_PAGER=""
TYPE="${1:-m7i-flex.large}"; N="${2:-4}"; NAME=ecosentry-rerun; KEY="$HOME/.ssh/$NAME"
TAG="Tags=[{Key=Name,Value=$NAME},{Key=project,Value=$NAME}]"
[ -f "$KEY" ] || ssh-keygen -q -t ed25519 -N "" -C "$NAME" -f "$KEY"
IP=$(curl -fsS https://checkip.amazonaws.com)
AMI=$(aws ec2 describe-images --owners 099720109477 --filters 'Name=name,Values=ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*' \
      --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
if [ "${DRY:-}" ]; then aws ec2 run-instances --dry-run --image-id "$AMI" --instance-type "$TYPE" 2>&1 | tail -1; exit; fi
aws ec2 describe-key-pairs --key-names $NAME >/dev/null 2>&1 || \
  aws ec2 import-key-pair --key-name $NAME --public-key-material "fileb://$KEY.pub" --tag-specifications "ResourceType=key-pair,$TAG" >/dev/null
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=$NAME --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = None ]; then
  SG=$(aws ec2 create-security-group --group-name $NAME --description "SSH from one address" --vpc-id "$VPC" \
       --tag-specifications "ResourceType=security-group,$TAG" --query GroupId --output text)
fi
allow() { aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 "$@" 2>&1 | grep -i error | grep -v Duplicate || true; }
allow --cidr "$IP/32"          # this computer
allow --source-group "$SG"     # the servers among themselves, to share the audio
IDS=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --count "$N" --key-name $NAME --security-group-ids "$SG" \
     --instance-initiated-shutdown-behavior stop --metadata-options HttpTokens=required \
     --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=40,VolumeType=gp3,Encrypted=true,DeleteOnTermination=true}' \
     --tag-specifications "ResourceType=instance,$TAG" "ResourceType=volume,$TAG" --query 'Instances[].InstanceId' --output text)
aws ec2 wait instance-status-ok --instance-ids $IDS
aws ec2 describe-instances --instance-ids $IDS --query 'Reservations[].Instances[].[InstanceId,PublicIpAddress,PrivateIpAddress]' --output text
