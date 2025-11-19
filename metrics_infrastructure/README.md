# AIONIQ Metrics Infrastructure

Comprehensive Prometheus metrics and Grafana dashboards for all AIONIQ microservices.

## 📊 Overview

This infrastructure provides:

- **Unified Metrics Library** - Shared Python module for consistent metrics across all services
- **Prometheus Setup** - Pre-configured Prometheus with scrape configs for all services
- **Grafana Dashboards** - Three comprehensive dashboards:
  - RAG Metrics Dashboard
  - LLM Performance Dashboard
  - Agent Workflow Performance Dashboard
- **Docker Compose** - Complete monitoring stack ready to deploy
- **Exporters** - PostgreSQL, Redis, Node, and cAdvisor exporters

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Grafana (Port 3000)                    │
│                  Admin: admin/aioniq_admin_2024          │
└───────────────────────────┬─────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────┐
│                 Prometheus (Port 9090)                   │
│              Scrapes metrics from all services           │
└───────────────────────────┬─────────────────────────────┘
                            │
          ┌─────────────────┴──────────────────┐
          │                                     │
┌─────────▼──────────┐              ┌──────────▼─────────┐
│  AIONIQ Services   │              │     Exporters      │
│                    │              │                    │
│ • Controller       │              │ • PostgreSQL       │
│ • Embedding        │              │ • Redis            │
│ • Vector Index     │              │ • Node Exporter    │
│ • LLM              │              │ • cAdvisor         │
│ • RAG              │              │                    │
│ • KAG Orchestrator │              │                    │
│ • OCR Parser       │              │                    │
│ • Audit & Security │              │                    │
└────────────────────┘              └────────────────────┘
```

## 📁 Directory Structure

```
metrics_infrastructure/
├── shared/
│   └── aioniq_metrics.py          # Shared metrics library
├── grafana_dashboards/
│   ├── rag_metrics_dashboard.json
│   ├── llm_performance_dashboard.json
│   ├── agent_workflow_dashboard.json
│   └── dashboards.yml             # Dashboard provisioning
├── grafana/
│   └── datasources/
│       └── prometheus.yml         # Prometheus datasource
├── prometheus/
│   ├── prometheus.yml             # Prometheus configuration
│   └── rules/                     # Alert rules (add your own)
├── docker-compose-monitoring.yml  # Complete monitoring stack
└── README.md                      # This file
```

## 🚀 Quick Start

### 1. Start the Monitoring Stack

```bash
cd metrics_infrastructure
docker-compose -f docker-compose-monitoring.yml up -d
```

This will start:
- Prometheus on http://localhost:9090
- Grafana on http://localhost:3000
- Alertmanager on http://localhost:9093
- All exporters

### 2. Access Grafana

Open http://localhost:3000

**Login credentials:**
- Username: `admin`
- Password: `aioniq_admin_2024`

### 3. View Dashboards

Navigate to **Dashboards → AIONIQ** folder to see:
- RAG Metrics Dashboard
- LLM Performance Dashboard
- Agent Workflow Performance Dashboard

## 🔧 Integration with Services

### Step 1: Copy Shared Metrics Module

Copy `shared/aioniq_metrics.py` to each microservice:

```bash
# For each service
cp shared/aioniq_metrics.py repos/{service_name}/app/utils/metrics.py
```

### Step 2: Initialize Metrics in Service

#### For Controller Service

```python
# app/main.py
from fastapi import FastAPI
from prometheus_client import make_asgi_app
from app.utils.metrics import MetricsRegistry

app = FastAPI()

# Initialize metrics
metrics = MetricsRegistry(service_name="controller")
metrics.service_info.info({
    'version': '1.0.0',
    'environment': 'production'
})
metrics.service_up.set(1)

# Add Prometheus metrics endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# Middleware for request tracking
@app.middleware("http")
async def track_requests(request, call_next):
    import time
    start_time = time.time()

    response = await call_next(request)

    duration = time.time() - start_time
    metrics.track_request(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code,
        duration=duration
    )

    return response
```

#### For LLM Service

```python
# app/services/llm_service.py
from app.utils.metrics import LLMMetrics

metrics = LLMMetrics(service_name="llm")

async def generate_text(prompt: str, model: str, tenant_id: str):
    # Track concurrent requests
    metrics.llm_concurrent_requests.labels(model=model).inc()

    try:
        start_time = time.time()

        # Your generation code here
        result = await model.generate(prompt)

        # Track metrics
        duration = time.time() - start_time
        metrics.llm_requests_total.labels(
            model=model,
            operation="generate",
            tenant_id=tenant_id
        ).inc()

        metrics.llm_tokens_generated_total.labels(
            model=model,
            tenant_id=tenant_id
        ).inc(result["tokens_generated"])

        metrics.llm_inference_duration_seconds.labels(
            model=model,
            operation="generate"
        ).observe(duration)

        return result

    finally:
        metrics.llm_concurrent_requests.labels(model=model).dec()
```

#### For RAG Service

```python
# app/services/rag_service.py
from app.utils.metrics import RAGMetrics

metrics = RAGMetrics(service_name="rag")

async def query(collection: str, query_text: str, tenant_id: str):
    start_time = time.time()

    # Track query
    metrics.rag_queries_total.labels(
        collection=collection,
        tenant_id=tenant_id
    ).inc()

    # Retrieval phase
    retrieval_start = time.time()
    chunks = await retrieve_chunks(collection, query_text)
    retrieval_duration = time.time() - retrieval_start

    metrics.rag_retrieval_duration_seconds.labels(
        collection=collection
    ).observe(retrieval_duration)

    metrics.rag_retrieved_chunks_count.labels(
        collection=collection
    ).observe(len(chunks))

    # Track relevance scores
    for chunk in chunks:
        metrics.rag_relevance_score.labels(
            collection=collection
        ).observe(chunk["score"])

    # Generation phase
    generation_start = time.time()
    answer = await generate_answer(chunks, query_text)
    generation_duration = time.time() - generation_start

    metrics.rag_generation_duration_seconds.labels(
        collection=collection
    ).observe(generation_duration)

    # Total pipeline
    total_duration = time.time() - start_time
    metrics.rag_total_pipeline_duration_seconds.labels(
        collection=collection
    ).observe(total_duration)

    return answer
```

#### For KAG Orchestrator

```python
# app/services/execution_engine.py
from app.utils.metrics import AgentMetrics

metrics = AgentMetrics(service_name="kag")

async def execute_workflow(workflow_name: str, tenant_id: str):
    # Track parallel execution
    metrics.workflow_parallel_executions.labels(
        workflow_name=workflow_name
    ).inc()

    start_time = time.time()

    try:
        # Execute workflow
        result = await run_workflow()

        # Track success
        metrics.workflow_executions_total.labels(
            workflow_name=workflow_name,
            status="completed",
            tenant_id=tenant_id
        ).inc()

        duration = time.time() - start_time
        metrics.workflow_duration_seconds.labels(
            workflow_name=workflow_name
        ).observe(duration)

        return result

    except Exception as e:
        # Track failure
        metrics.workflow_executions_total.labels(
            workflow_name=workflow_name,
            status="failed",
            tenant_id=tenant_id
        ).inc()
        raise

    finally:
        metrics.workflow_parallel_executions.labels(
            workflow_name=workflow_name
        ).dec()
```

## 📊 Metrics Naming Convention

All metrics follow the pattern: `aioniq_{service}_{metric_name}`

### Service Prefixes

- `aioniq_controller_*` - Controller service
- `aioniq_embedding_*` - Embedding service
- `aioniq_vector_*` - Vector index service
- `aioniq_llm_*` - LLM service
- `aioniq_rag_*` - RAG service
- `aioniq_kag_*` - KAG orchestrator
- `aioniq_ocr_*` - OCR parser service
- `aioniq_audit_*` - Audit & security service

### Common Metrics (All Services)

```
aioniq_{service}_http_requests_total               # Counter
aioniq_{service}_http_request_duration_seconds     # Histogram
aioniq_{service}_service_up                        # Gauge
aioniq_{service}_errors_total                      # Counter
aioniq_{service}_db_connections_active             # Gauge
aioniq_{service}_celery_tasks_total                # Counter
aioniq_{service}_cache_hits_total                  # Counter
```

### LLM-Specific Metrics

```
aioniq_llm_requests_total                          # Counter
aioniq_llm_tokens_generated_total                  # Counter
aioniq_llm_tokens_per_second                       # Gauge
aioniq_llm_inference_duration_seconds              # Histogram
aioniq_llm_prompt_length_tokens                    # Histogram
aioniq_llm_generation_length_tokens                # Histogram
aioniq_llm_model_loaded                            # Gauge
aioniq_llm_gpu_memory_used_bytes                   # Gauge
aioniq_llm_concurrent_requests                     # Gauge
```

### RAG-Specific Metrics

```
aioniq_rag_queries_total                           # Counter
aioniq_rag_documents_ingested_total                # Counter
aioniq_rag_chunks_created_total                    # Counter
aioniq_rag_retrieval_duration_seconds              # Histogram
aioniq_rag_generation_duration_seconds             # Histogram
aioniq_rag_retrieved_chunks_count                  # Histogram
aioniq_rag_relevance_score                         # Histogram
aioniq_rag_reranking_duration_seconds              # Histogram
aioniq_rag_total_pipeline_duration_seconds         # Histogram
```

### Agent Workflow Metrics

```
aioniq_kag_workflow_executions_total               # Counter
aioniq_kag_workflow_duration_seconds               # Histogram
aioniq_kag_workflow_nodes_executed_total           # Counter
aioniq_kag_workflow_node_duration_seconds          # Histogram
aioniq_kag_workflow_parallel_executions            # Gauge
aioniq_kag_workflow_queue_size                     # Gauge
aioniq_kag_workflow_retries_total                  # Counter
aioniq_kag_agent_calls_total                       # Counter
aioniq_kag_agent_duration_seconds                  # Histogram
```

## 🎨 Grafana Dashboards

### 1. RAG Metrics Dashboard

**Panels:**
- Query rate over time
- Pipeline duration (p50, p95, max)
- Queries/Documents/Chunks statistics
- Retrieval, generation, and reranking durations
- Retrieved chunks distribution
- Relevance scores histogram
- Document ingestion rate
- Per-tenant usage

**Use Cases:**
- Monitor RAG query performance
- Identify slow retrievals or generations
- Track document ingestion patterns
- Analyze relevance score distributions

### 2. LLM Performance Dashboard

**Panels:**
- Requests per minute
- Tokens per second
- Models loaded
- Concurrent requests
- Inference duration (p50, p95)
- Tokens generated per minute
- Prompt and generation lengths
- GPU memory usage
- Per-model metrics
- Per-tenant usage

**Use Cases:**
- Monitor LLM throughput
- Identify slow inferences
- Track GPU resource usage
- Analyze token generation patterns

### 3. Agent Workflow Performance Dashboard

**Panels:**
- Active workflows
- Workflow queue size
- Completions/failures per minute
- Workflow duration (p50, p95)
- Execution rate by status
- Node duration by type
- Node execution rate
- Agent call rate
- Agent execution duration
- Workflow retries
- Per-tenant usage

**Use Cases:**
- Monitor workflow orchestration
- Identify bottleneck nodes
- Track workflow failures
- Analyze agent performance

## 🔍 Querying Metrics

### Example PromQL Queries

**Average RAG query latency (last 5 minutes):**
```promql
histogram_quantile(0.95,
  rate(aioniq_rag_total_pipeline_duration_seconds_bucket[5m])
)
```

**LLM tokens generated per second:**
```promql
rate(aioniq_llm_tokens_generated_total[1m]) / 60
```

**Failed workflows rate:**
```promql
rate(aioniq_kag_workflow_executions_total{status="failed"}[5m])
```

**Top 5 slowest agent types:**
```promql
topk(5,
  histogram_quantile(0.95,
    rate(aioniq_kag_agent_duration_seconds_bucket[5m])
  )
)
```

## 🚨 Setting Up Alerts

Create alert rules in `prometheus/rules/alerts.yml`:

```yaml
groups:
  - name: aioniq_alerts
    interval: 30s
    rules:
      - alert: HighLLMLatency
        expr: histogram_quantile(0.95, rate(aioniq_llm_inference_duration_seconds_bucket[5m])) > 30
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "High LLM inference latency"
          description: "LLM p95 latency is {{ $value }}s"

      - alert: RAGPipelineDown
        expr: up{job="local-rag-service"} == 0
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "RAG service is down"

      - alert: WorkflowFailureRate
        expr: rate(aioniq_kag_workflow_executions_total{status="failed"}[5m]) > 0.1
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "High workflow failure rate"
```

## 🔧 Configuration

### Prometheus

Edit `prometheus/prometheus.yml` to:
- Adjust scrape intervals
- Add new services
- Configure retention policies
- Set up remote write (for long-term storage)

### Grafana

Edit `docker-compose-monitoring.yml` to:
- Change admin password (environment variable)
- Install additional plugins
- Configure SMTP for alerts
- Set up OAuth authentication

## 📈 Performance Tuning

### Prometheus

```yaml
# In prometheus.yml
global:
  scrape_interval: 15s  # Reduce for higher resolution
  evaluation_interval: 15s

# For production with high cardinality:
storage:
  tsdb:
    retention_time: 30d  # Adjust based on disk space
    max_chunks_to_persist: 524288
    max_query_concurrent: 20
```

### Grafana

- Use query caching for frequently accessed dashboards
- Set appropriate refresh rates (30s default)
- Use Prometheus recording rules for complex queries
- Configure alerting channels (Slack, email, PagerDuty)

## 🐳 Docker Compose Services

```bash
# Start all monitoring services
docker-compose -f docker-compose-monitoring.yml up -d

# View logs
docker-compose -f docker-compose-monitoring.yml logs -f

# Stop services
docker-compose -f docker-compose-monitoring.yml down

# Remove all data (fresh start)
docker-compose -f docker-compose-monitoring.yml down -v
```

## 📝 Best Practices

1. **Metric Cardinality**: Avoid high-cardinality labels (e.g., user IDs, request IDs)
2. **Label Consistency**: Use consistent label names across services
3. **Metric Types**: Use appropriate metric types (Counter, Gauge, Histogram, Summary)
4. **Instrumentation**: Instrument critical code paths, not everything
5. **Alert Fatigue**: Set meaningful thresholds to avoid alert fatigue
6. **Documentation**: Document custom metrics in service READMEs

## 🔒 Security

- Change default Grafana admin password in production
- Use HTTPS for Grafana and Prometheus
- Implement authentication for Prometheus (reverse proxy)
- Restrict network access to monitoring ports
- Regularly update Docker images

## 🆘 Troubleshooting

### Metrics not appearing in Prometheus

1. Check service is exposing `/metrics` endpoint
2. Verify Prometheus can reach the service
3. Check Prometheus targets page (http://localhost:9090/targets)
4. Review Prometheus logs

### Grafana not showing data

1. Verify Prometheus datasource is configured
2. Check time range in dashboard
3. Verify metrics exist in Prometheus
4. Check Grafana logs

### High memory usage

1. Reduce Prometheus retention time
2. Use recording rules for complex queries
3. Reduce scrape intervals for low-priority targets
4. Increase container memory limits

## 📚 Additional Resources

- [Prometheus Documentation](https://prometheus.io/docs/)
- [Grafana Documentation](https://grafana.com/docs/)
- [Prometheus Best Practices](https://prometheus.io/docs/practices/naming/)
- [Grafana Dashboard Best Practices](https://grafana.com/docs/grafana/latest/best-practices/)

## 📄 License

This metrics infrastructure is part of the AIONIQ project.
