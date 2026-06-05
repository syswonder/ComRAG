#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
	echo "Usage: $0 {start|stop}"
	exit 1
fi

case "$1" in
	start)
		sudo systemctl start elasticsearch
		echo "Elasticsearch started"
		;;
	stop)
		sudo systemctl stop elasticsearch
		echo "Elasticsearch stopped"
		;;
	*)
		echo "Unknown argument: $1"
		echo "Usage: $0 {start|stop}"
		exit 1
		;;
esac
