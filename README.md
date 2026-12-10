# LLM-Augmented AutoML System

An AutoML web application that combines dataset profiling, LLM-assisted model selection, model training, experiment tracking, and prediction APIs.

The project uses a React frontend and a Python FastAPI backend. Groq-hosted Llama 3.3 70B is used to analyze dataset profiles and recommend candidate algorithms. MLflow is used for experiment tracking and model version management.

## Screenshots

The screenshots below show the main application workflow.

### Dataset upload
![Dataset upload](screenshots/upload.png)

### Model training
![Training dashboard](screenshots/training.png)

### Model management
![Model management](screenshots/models.png)

### Model comparison
![Model comparison](screenshots/comparison.png)

## Key capabilities

- Upload CSV datasets and select a target column.
- Profile datasets using information such as row and column counts, feature types, missing values, target distribution, correlations, and categorical cardinality.
- Use an LLM-assisted step to recommend a subset of candidate algorithms based on the dataset profile.
- Train and evaluate supported models: Random Forest, XGBoost, LightGBM, ElasticNet, and Linear Regression.
- Track experiments and model versions with MLflow.
- Monitor background training jobs and view model metrics.
- Manage model versions, promote a version, and roll back to an earlier version.
- Expose prediction and model-management functionality through FastAPI endpoints.
- Use JWT-based authentication and API-key functionality.
- Run the application locally with Docker Compose.

> **Benchmark note:** The repository's earlier README mentioned a 70% training-time improvement. That figure is not presented here as a verified benchmark because no reproducible benchmark results or methodology are documented in the repository. Measure performance on a defined dataset and hardware setup before making a quantitative speed claim.

## Tech stack

| Area | Technologies |
|---|---|
| Backend | Python, FastAPI, Pydantic |
| Frontend | React |
| Machine learning | scikit-learn, XGBoost, LightGBM |
| LLM integration | Groq API, Llama 3.3 70B |
| Experiment tracking | MLflow |
| Database | PostgreSQL |
| Authentication | JWT, API keys |
| Containers | Docker, Docker Compose |

## High-level workflow

1. A user uploads a CSV dataset and chooses the target column.
2. The backend profiles the dataset and prepares a structured summary.
3. The LLM receives the profile and recommends candidate algorithms.
4. The training pipeline trains the selected candidates and evaluates their results.
5. Experiment details and model versions are tracked with MLflow.
6. The user reviews model results and uses the prediction interface/API.

The LLM recommends candidate models; model evaluation should determine which trained model performs best.

## Repository structure

```text
.
├── src/
│   ├── api/          # FastAPI application and API routes
│   ├── automl/       # Profiling, preprocessing, training and evaluation
│   ├── auth/         # JWT and API-key helpers
│   ├── db/           # Database models and connection setup
│   ├── jobs/         # Background training jobs
│   ├── llm/          # Groq integration and prompts
│   └── utils/        # Shared utilities
├── frontend/         # React application
├── screenshots/      # Application screenshots
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Run locally

### Prerequisites

- Python 3.11
- Node.js and npm
- Docker and Docker Compose (for the containerized setup)
- A Groq API key

### Option 1: Docker Compose

1. Clone the repository:

   ```bash
   git clone https://github.com/Dhinesh018/AutoMl.git
   cd AutoMl
   ```

2. Create a `.env` file in the project root and configure the values required by the backend:

   ```env
   GROQ_API_KEY=your_groq_api_key
   JWT_SECRET_KEY=replace_with_a_long_random_secret
   DATABASE_URL=postgresql://user:password@postgres:5432/automl
   MLFLOW_TRACKING_URI=sqlite:///mlflow.db
   ```

3. Configure the frontend API URL in `frontend/.env` as required by your local setup:

   ```env
   VITE_API_URL=http://localhost:8000
   ```

4. Start the services:

   ```bash
   docker-compose up --build
   ```

Use the ports configured in `docker-compose.yml` to open the frontend, API documentation, and MLflow UI.

### Option 2: Run without Docker

Create and activate a virtual environment, install the Python dependencies, configure the required environment variables, and start the backend:

```bash
python -m venv venv

# Windows
venv\\Scripts\\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
uvicorn src.api.main:app --reload --port 8000
```

In a second terminal, install and run the frontend:

```bash
cd frontend
npm install
npm run dev
```

The frontend's API base URL should point to the backend address through `VITE_API_URL`.

## API documentation

When the backend is running, open:

- Swagger UI: `http://localhost:8000/docs`

The API includes areas for authentication, dataset upload, training jobs, model management, predictions, API keys, and health checks. The exact routes and request schemas are defined in the FastAPI application.

## Configuration

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Authenticates requests to the Groq API |
| `JWT_SECRET_KEY` | Secret used for JWT signing |
| `DATABASE_URL` | PostgreSQL connection string |
| `MLFLOW_TRACKING_URI` | MLflow tracking backend |
| `VITE_API_URL` | Backend base URL used by the frontend |

Do not commit real API keys, passwords, database credentials, or production secrets. Use local environment files and configure secrets through your deployment provider.

## Current scope and possible extensions

Potential future improvements include:

- Hyperparameter optimization
- Model drift monitoring and alerts
- Dataset versioning and lineage
- Batch prediction
- SHAP-based model explanations
- Time-series and classification workflows
- Automated tests and reproducible benchmark reports

These are ideas for further development, not claims about currently implemented features.

## Contributing

Issues, bug reports, and pull requests are welcome. For a substantial change, open an issue first to discuss the proposed implementation.

## License

See the [LICENSE](LICENSE) file for license terms.

## Author

**Dinesh Kumar S**

- GitHub: [Dhinesh018](https://github.com/Dhinesh018)
- LinkedIn: [Dhinesh Kumar](https://www.linkedin.com/in/dhinesh-kumar-2a0b92253)
