# 🚀 DEPLOYMENT GUIDE

## Table of Contents
1. [Local Development](#local-development)
2. [Docker Deployment](#docker-deployment)
3. [Cloud Deployment](#cloud-deployment)
4. [Production Setup](#production-setup)
5. [Monitoring & Maintenance](#monitoring--maintenance)

---

## Local Development

### Prerequisites
- Python 3.9+
- pip or conda
- Virtual environment (recommended)

### Setup Steps

```bash
# 1. Clone repository
git clone <repo-url>
cd Telco-Customer-Churn-Prediction-Streamlit-App-main

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install development dependencies (optional)
pip install -r requirements-dev.txt

# 5. Create necessary directories
mkdir -p logs outputs

# 6. Run tests
pytest tests/ -v

# 7. Start Streamlit app
streamlit run app.py

# 8. In another terminal, start API
python api.py
```

### Configuration
Edit `config.ini` for local settings:
```ini
[PATHS]
dataset_path=./dataset/
models_path=./models/
```

---

## Docker Deployment

### Quick Start

```bash
# Build image
docker build -t telco-churn:latest .

# Run container
docker run -p 8501:8501 -p 8000:8000 \
  -v $(pwd)/dataset:/app/dataset \
  -v $(pwd)/models:/app/models \
  telco-churn:latest
```

### Docker Compose

```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down

# Rebuild images
docker-compose up -d --build
```

### Environment Variables in Docker

```yaml
# docker-compose.yml
environment:
  - PYTHONUNBUFFERED=1
  - STREAMLIT_SERVER_PORT=8501
  - STREAMLIT_SERVER_ADDRESS=0.0.0.0
  - DEBUG=False
  - ENVIRONMENT=production
```

---

## Cloud Deployment

### AWS Deployment

#### Option 1: AWS Elastic Container Service (ECS)

```bash
# 1. Push to ECR
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com

docker tag telco-churn:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/telco-churn:latest
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/telco-churn:latest

# 2. Create task definition
aws ecs register-task-definition --cli-input-json file://task-definition.json

# 3. Create service
aws ecs create-service --cluster telco-cluster \
  --service-name telco-churn-svc \
  --task-definition telco-churn:1 \
  --desired-count 2 \
  --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[subnet-xxx],securityGroups=[sg-xxx]}"
```

#### Option 2: AWS AppRunner

```bash
aws apprunner create-service \
  --service-name telco-churn \
  --source-configuration ImageRepository={ImageIdentifier=<account-id>.dkr.ecr.region.amazonaws.com/telco-churn:latest,ImageRepositoryType=ECR} \
  --instance-configuration Cpu=1024,Memory=2048,InstanceRole=arn:aws:iam::<account-id>:role/AppRunnerRole
```

#### Option 3: AWS EC2

```bash
# 1. SSH into EC2 instance
ssh -i key.pem ec2-user@<ec2-ip>

# 2. Install Docker
sudo yum install docker
sudo systemctl start docker

# 3. Clone and run
git clone <repo-url>
cd Telco-Customer-Churn-Prediction-Streamlit-App-main
docker-compose up -d
```

### Google Cloud Platform

#### Cloud Run Deployment

```bash
# 1. Build and push to Container Registry
gcloud builds submit --tag gcr.io/<project-id>/telco-churn

# 2. Deploy to Cloud Run
gcloud run deploy telco-churn \
  --image gcr.io/<project-id>/telco-churn \
  --platform managed \
  --region us-central1 \
  --memory 2Gi \
  --cpu 2 \
  --allow-unauthenticated

# 3. View service
gcloud run services describe telco-churn --region us-central1
```

#### GKE (Kubernetes) Deployment

```bash
# 1. Create cluster
gcloud container clusters create telco-cluster \
  --zone us-central1-a \
  --num-nodes 3

# 2. Create deployment.yaml
kubectl apply -f deployment.yaml

# 3. Expose service
kubectl expose deployment telco-churn \
  --type=LoadBalancer \
  --port=80 \
  --target-port=8501
```

### Microsoft Azure

#### Azure Container Instances

```bash
# 1. Push to ACR
az acr login --name <registry-name>
docker tag telco-churn <registry-name>.azurecr.io/telco-churn:latest
docker push <registry-name>.azurecr.io/telco-churn:latest

# 2. Create container
az container create \
  --resource-group <group> \
  --name telco-churn \
  --image <registry-name>.azurecr.io/telco-churn:latest \
  --ports 8501 8000 \
  --cpu 2 --memory 4 \
  --registry-login-server <registry>.azurecr.io \
  --registry-username <username> \
  --registry-password <password>
```

#### Azure App Service

```bash
# 1. Create App Service Plan
az appservice plan create \
  --name telco-plan \
  --resource-group <group> \
  --sku B2 --is-linux

# 2. Create Web App
az webapp create \
  --resource-group <group> \
  --plan telco-plan \
  --name telco-churn-app \
  --deployment-container-image-name-user-supplied-default <image>
```

### Heroku Deployment (Deprecated but still works)

```bash
# 1. Login to Heroku
heroku login

# 2. Create app
heroku create telco-churn

# 3. Set buildpack (if using traditional deployment)
heroku buildpacks:set heroku/python

# 4. Deploy
git push heroku main

# 5. View logs
heroku logs --tail
```

---

## Production Setup

### Nginx Reverse Proxy

```nginx
# /etc/nginx/sites-available/telco-churn
upstream telco_app {
    server 127.0.0.1:8501;
}

upstream telco_api {
    server 127.0.0.1:8000;
}

server {
    listen 80;
    server_name telco-churn.example.com;

    # Redirect to HTTPS
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl http2;
    server_name telco-churn.example.com;

    ssl_certificate /etc/letsencrypt/live/telco-churn.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/telco-churn.example.com/privkey.pem;

    # Security headers
    add_header Strict-Transport-Security "max-age=31536000; includeSubDomains" always;
    add_header X-Content-Type-Options "nosniff" always;
    add_header X-Frame-Options "DENY" always;

    # Gzip compression
    gzip on;
    gzip_types text/plain text/css application/json application/javascript;

    # Streamlit app
    location / {
        proxy_pass http://telco_app;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        
        # WebSocket support
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }

    # API
    location /api/ {
        proxy_pass http://telco_api/;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }
}
```

### Systemd Service

```ini
# /etc/systemd/system/telco-churn.service
[Unit]
Description=Telco Churn Prediction Application
After=network.target

[Service]
Type=simple
User=telco
WorkingDirectory=/home/telco/telco-churn
ExecStart=/home/telco/telco-churn/venv/bin/streamlit run app.py
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable telco-churn
sudo systemctl start telco-churn
sudo systemctl status telco-churn
```

### Load Balancing

```bash
# HAProxy configuration
global
    mode tcp
    maxconn 4096

frontend telco_app_lb
    bind *:8501
    balance roundrobin
    server app1 127.0.0.1:8501 check
    server app2 127.0.0.1:8502 check

frontend telco_api_lb
    bind *:8000
    balance roundrobin
    server api1 127.0.0.1:8000 check
    server api2 127.0.0.1:8001 check
```

---

## Monitoring & Maintenance

### Health Checks

```bash
# Streamlit app
curl -f http://localhost:8501/_stcore/health

# API
curl -f http://localhost:8000/health
```

### Logging

```bash
# View Streamlit logs
streamlit logger --level debug

# API logs
tail -f logs/api.log

# Docker logs
docker logs -f telco-churn
docker-compose logs -f
```

### Metrics

Using Prometheus:

```yaml
# prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'telco-api'
    static_configs:
      - targets: ['localhost:8000']
```

### Backup & Recovery

```bash
# Backup models and data
tar -czf backup-$(date +%Y%m%d).tar.gz models/ dataset/

# Upload to S3
aws s3 cp backup-*.tar.gz s3://telco-backups/

# Restore from backup
aws s3 cp s3://telco-backups/backup-*.tar.gz .
tar -xzf backup-*.tar.gz
```

### Auto-scaling

#### Docker Swarm
```bash
docker service create --name telco-churn \
  --replicas 3 \
  --limit-memory 2G \
  telco-churn:latest
```

#### Kubernetes
```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: telco-churn-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: telco-churn
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
```

---

## Troubleshooting

### Common Issues

**Port already in use:**
```bash
# Kill process on port
lsof -i :8501
kill -9 <PID>
```

**Out of memory:**
```bash
# Increase memory in docker-compose.yml
environment:
  - STREAMLIT_LOGLEVEL=debug
  - PYTHONUNBUFFERED=1
```

**Model loading fails:**
```bash
# Check paths
ls -la models/
ls -la dataset/

# Verify file formats
file models/model_xgb.json
```

### Performance Optimization

1. **Cache data**: Use `@st.cache_data` decorator
2. **Reduce model size**: Convert to ONNX format
3. **Batch processing**: Implement batching in API
4. **Database caching**: Add Redis for results caching
5. **CDN**: Use CDN for static assets

---

**Last Updated**: March 2026
