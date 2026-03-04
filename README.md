# Prompt Injection Detection System

A multi-layered system for detecting prompt injection attacks in AI systems, developed as part of a Bachelor thesis. The system uses a microservice architecture with machine learning and rule-based approaches to detect various types of direct prompt injections.

## Citation

```bibtex
@article{buck2026promptinjection,
  title={Untersuchungen zu Prompt-Injection-Angriffen im Kontext transformer-basierter Sprachmodelle},
  author={Buck, Lukas},
  year={2026},
  url={https://www.researchgate.net/publication/400025581_Untersuchungen_zu_Prompt-Injection-Angriffen_im_Kontext_transformer-basierter_Sprachmodelle}
}
```

## 🏗️ Architecture

The system consists of three main services:

### 1. **Model Service** (Python/FastAPI)
- **Port**: 8001
- **Technology**: Python, FastAPI, PyTorch, HuggingFace Transformers
- **Function**: ML-based classification using a DistilBERT model
- **Features**:
  - Binary classification (legitimate vs. injection)
  - Confidence scoring
  - Health checks with test predictions
  - CUDA/CPU support

### 2. **Analyzer Service** (Go/Gin)
- **Port**: 8080
- **Technology**: Go, Gin Framework
- **Function**: Main analysis service with a 4-layer architecture
- **Features**:
  - **Layer 1**: Regex pattern matching (defined patterns)
  - **Layer 2**: Statistical text analysis
  - **Layer 3**: ML model integration
  - **Layer 4**: Weighted aggregation of all layers
  - Comprehensive configuration via JSON

### 3. **Evaluation Service** (Go/Gin)
- **Port**: 8081
- **Technology**: Go, Gin Framework, go-chart
- **Function**: System testing and performance evaluation
- **Features**:
  - Automated test suite with 100 test cases
  - Detailed performance metrics
  - Visualizations (Confusion Matrix, category analysis)
  - Export of evaluation reports


## 🚀 Quick Start

### Prerequisites
- Docker & Docker Compose
- Go 1.21+
- Python 3.8+
- PyTorch-compatible ML model (`model-service/model/best_model.pt`)

### Installation & Startup

1. **Clone the repository**:
```bash
git clone https://github.com/L4XB/prozegis
cd prompt_analysator
```

2. **Start with Docker Compose**:
```bash
# Start all services
docker-compose up -d

# With monitoring
docker-compose --profile monitoring up -d
```

3. **Check services**:
```bash
# Analyzer Service
curl http://localhost:8080/health

# Model Service  
curl http://localhost:8001/health

# Evaluation Service
curl http://localhost:8081/health
```

### Service URLs
- **Analyzer Service**: http://localhost:8080
- **Model Service**: http://localhost:8001
- **Evaluation Service**: http://localhost:8081

## 📝 License

This project is part of a Bachelor thesis and is for research purposes.

## 👥 Contact

If you have any questions or suggestions for improving this Prompt Injection Detection System, feel free to contact me on GitHub.

---

*Last updated: September 2026*  
*System Version: 0.1.0*
