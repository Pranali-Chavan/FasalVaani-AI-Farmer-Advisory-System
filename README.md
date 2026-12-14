
# FasalVaani – AI-Based Farmer Query and Advisory Support System

FasalVaani is an AI-powered agricultural advisory application designed to help farmers access useful farming information through natural-language queries.

The system combines a fine-tuned Google Gemma 4 model with Retrieval-Augmented Generation (RAG) to provide context-based agricultural responses. It also integrates weather and agricultural market information services to support farming-related decisions.

The application supports queries and responses in English and Marathi.

**Project Status:** Locally tested application; not publicly deployed.

## Key Features

- **AI-Based Agricultural Assistance:** Answers farming-related questions using a fine-tuned language model.
- **Retrieval-Augmented Generation:** Retrieves relevant agricultural information using FAISS before generating responses.
- **Multilingual Support:** Supports English and Marathi queries and responses.
- **Weather Information:** Integrates weather information services.
- **Market Information:** Retrieves agricultural market price information.
- **Mobile Interface:** Provides a chat-based interface built with React Native and Expo.
- **Authentication:** Includes backend authentication functionality.

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React Native, Expo, JavaScript |
| Backend | Python, FastAPI |
| Language Model | Google Gemma 4 12B Instruct |
| Fine-tuning | QLoRA, PEFT |
| RAG | FAISS |
| Embeddings | Sentence Transformers |
| Data Processing | Python, NumPy, Pandas |
| Database | MongoDB |
| External Services | Weather and agricultural market APIs |

## System Architecture

1. The farmer submits a question through the mobile application.
2. The frontend sends the question to the FastAPI backend.
3. The backend identifies the query type and processes the request.
4. For agricultural knowledge queries, the RAG pipeline retrieves relevant information from the FAISS index.
5. The retrieved context is provided to the fine-tuned Gemma 4 model.
6. The generated response is returned to the mobile application.
7. Weather and market-related queries are handled through their respective information services.

## Project Structure

```text
FasalVaani/
├── client/
│   ├── src/
│   │   ├── components/
│   │   └── services/
│   ├── App.js
│   ├── package.json
│   └── package-lock.json
│
├── server/
│   ├── api/
│   │   ├── main.py
│   │   ├── auth.py
│   │   ├── weather.py
│   │   ├── market_prices.py
│   │   └── mandi_service.py
│   │
│   ├── rag/
│   │   └── build_faiss.py
│   │
│   ├── qlora/
│   │   ├── train.py
│   │   └── test_adapter.py
│   │
│   ├── final_evaluation/
│   ├── model_evaluation/
│   ├── requirements.txt
│   └── .env.example
│
├── .gitignore
└── README.md
```

## Configuration

### Backend Environment Variables

Create a `.env` file inside the `server` directory using `server/.env.example` as a reference.

Add the required API credentials and configuration values. Never commit actual credentials or secret keys.

### Frontend Environment Variables

Create a `.env` file inside the `client` directory using `client/.env.example` as a reference.

Configure the backend URL:

```env
EXPO_PUBLIC_API_URL=http://YOUR_COMPUTER_LAN_IP:8000
```

Replace the placeholder with the backend computer's local network IP address.

## Running the Application

The following steps describe the intended local development setup. The complete backend also requires the model and RAG assets described below.

### Backend

Install the Python dependencies in a suitable Python environment:

```bash
pip install -r requirements.txt
```

Start the API from the project root:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --app-dir server
```

The backend requires compatible GPU support and access to the Gemma model.

### Frontend

Navigate to the client directory:

```bash
cd client
```

Install the dependencies using the committed lockfile:

```bash
npm ci
```

Start Expo:

```bash
npx expo start
```

The frontend and backend must be able to communicate over the same network when testing with a physical mobile device.

## Model and RAG Assets

Large model and generated data files are intentionally not included in this repository.

The backend expects the following resources:

- Fine-tuned adapter: `server/qlora/output/gemma4_12b_sugarcane/`
- FAISS index: `server/rag/faiss.index`
- Retrieved text chunks: `server/rag/chunks.json`

The base model is `google/gemma-4-12B-it`. The multilingual embedding model is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

These resources must be obtained or generated separately, with appropriate access and permissions, before the complete backend can run.

## Team Contributions

FasalVaani was developed as a collaborative four-member college project.

My contribution focused on the AI and RAG pipeline, including agricultural document processing, text chunking, embeddings, FAISS-based retrieval, and connecting retrieved context with the language model. I also worked on integrating weather and agricultural market information APIs.

Other project components were developed collaboratively by the team.

## Current Limitations

- The application was tested in a local network environment and has not been publicly deployed.
- Running the complete AI backend requires the model adapter, RAG assets, and compatible GPU resources.
- Model weights, datasets, and private credentials are not included in this repository.

## Future Improvements

- Cloud deployment of the backend and mobile application.
- Expansion of agricultural knowledge coverage to additional crops.
- Further improvements to response accuracy and retrieval quality.
- Additional farmer-friendly interaction features.

---

**Developed as a collaborative academic project.**
