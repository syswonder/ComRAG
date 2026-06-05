#!/bin/bash
set -e

# 1. Update the system and install dependencies
sudo apt update
sudo apt install -y apt-transport-https ca-certificates curl software-properties-common gnupg

# 2. Import the Elasticsearch GPG key
curl -fsSL https://artifacts.elastic.co/GPG-KEY-elasticsearch | sudo gpg --dearmor -o /usr/share/keyrings/elasticsearch-archive-keyring.gpg

# 3. Add the Elasticsearch APT repository (8.x)
echo "deb [signed-by=/usr/share/keyrings/elasticsearch-archive-keyring.gpg] https://artifacts.elastic.co/packages/8.x/apt stable main" | sudo tee /etc/apt/sources.list.d/elasticsearch.list

# 4. Update APT and install Elasticsearch
sudo apt update
sudo apt install -y elasticsearch

# 5. Configure Elasticsearch for local development (disable security for single-node testing)
sudo sed -i 's/#xpack.security.enabled: true/xpack.security.enabled: false/' /etc/elasticsearch/elasticsearch.yml

# 6. Start Elasticsearch and enable startup on boot
sudo systemctl enable elasticsearch
sudo systemctl start elasticsearch

# 7. Wait 5 seconds and test the installation
sleep 5
curl -X GET "localhost:9200/" || echo "Elasticsearch is not running; check the logs"