#!/usr/bin/python3
"""Keep the A record of the coordination server's name pointing at this site's public IPv4 address
(roadmap 3y). Run as root by a systemd timer; uses an AWS key that may change only this record and
its certificate-challenge record.

    ddns.py ZONE_ID NAME        e.g. ddns.py Z0123... vpn.numericalsolution.com
"""
import sys
import urllib.request

import boto3

zone, name = sys.argv[1], sys.argv[2].rstrip(".") + "."
ip = urllib.request.urlopen("https://checkip.amazonaws.com", timeout=15).read().decode().strip()
r53 = boto3.client("route53")
found = r53.list_resource_record_sets(HostedZoneId=zone, StartRecordName=name, StartRecordType="A", MaxItems="1")["ResourceRecordSets"]
old = found[0]["ResourceRecords"][0]["Value"] if found and found[0]["Name"] == name and found[0]["Type"] == "A" else None
if old == ip:
    sys.exit(0)
r53.change_resource_record_sets(
    HostedZoneId=zone,
    ChangeBatch={"Changes": [{"Action": "UPSERT", "ResourceRecordSet": {"Name": name, "Type": "A", "TTL": 300, "ResourceRecords": [{"Value": ip}]}}]},
)
print(f"{name} -> {ip} (was {old})")
