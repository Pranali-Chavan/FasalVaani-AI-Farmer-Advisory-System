
# FasalVaani – AI-Based Farmer Query and Advisory Support System

FasalVaani is an AI-powered agricultural advisory application designed to help farmers access relevant farming information through natural-language queries.

The system combines a fine-tuned Google Gemma 4 model with Retrieval-Augmented Generation (RAG) to provide context-based agricultural responses. It also integrates weather and agricultural market information services to support farming-related decisions.

The current implementation focuses primarily on sugarcane cultivation and supports queries and responses in English and Marathi.

**Project Status:** Locally tested application; not publicly deployed.

## Key Features

- **AI-Based Agricultural Assistance:** Provides farming-related answers using a fine-tuned language model.
- **Retrieval-Augmented Generation (RAG):** Uses FAISS to retrieve relevant agricultural information before generating responses.
- **Multilingual Support:** Supports English and Marathi queries and responses.
- **Weather Information:** Integrates weather information services.
- **Market Information:** Provides agricultural market price information through external services.
- **Mobile Interface:** Offers a chat-based interface built with React Native and Expo.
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
| External Services | Weather and Agricultural Market APIs |

## System Architecture

1. The farmer submits a question through the mobile application.
2. The frontend sends the question to the FastAPI backend.
3. The backend processes the request and determines the appropriate handling path.
4. For agricultural knowledge queries, the RAG pipeline retrieves relevant information from the FAISS index.
5. The retrieved context is provided to the fine-tuned Gemma 4 model to generate a response.
6. The generated response is returned to the mobile application.
7. Weather and market-related queries are handled through their respective information services.

## Project Structure

```text
FasalVaani/
├── client/
│   ├── assets/
│   ├── src/
│   │   ├── components/
│   │   └── services/
│   ├── App.js
│   ├── app.json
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
│   ├── qlora/
│   ├── final_evaluation/
│   ├── model_evaluation/
│   ├── requirements.txt
│   └── .env.example
│
├── .gitignore
└── README.md
```

## Configuration

The application uses environment variables to manage API credentials and configuration settings.

### Backend Environment Variables

1. Navigate to the `server` directory.
2. Create a `.env` file using `server/.env.example` as a reference.
3. Add the required API credentials and configuration values.

Never commit actual credentials, API keys, or secret values to the repository.

### Frontend Environment Variables

1. Navigate to the `client` directory.
2. Create a `.env` file using `client/.env.example` as a reference.
3. Configure the backend URL:

```env
EXPO_PUBLIC_API_URL=http://YOUR_COMPUTER_LAN_IP:8000
```

Replace the placeholder with the local network IP address of the computer running the backend.

## Running the Application

The following instructions describe the intended local development setup. Running the complete AI backend requires the model and RAG assets described in the next section.

### Backend Setup

Create and activate a suitable Python environment.

From the project root, install the backend dependencies:

```bash
pip install -r server/requirements.txt
```

Start the FastAPI server from the project root:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --app-dir server
```

The complete backend requires compatible GPU resources, access to the base Gemma model, and the fine-tuned adapter and RAG assets.

Depending on the installed Python, PyTorch, and CUDA versions, additional compatible GPU dependencies may be required.

### Frontend Setup

Navigate to the client directory:

```bash
cd client
```

Install dependencies using the committed lockfile:

```bash
npm ci
```

Start the Expo development server:

```bash
npx expo start
```

The frontend and backend must be able to communicate over the same network when testing with a physical mobile device.

## Model and RAG Assets

Large model files and generated data assets are intentionally excluded from this repository.

The backend expects the following resources:

- **Fine-tuned model adapter:** `server/qlora/output/gemma4_12b_sugarcane/`
- **FAISS index:** `server/rag/faiss.index`
- **Retrieved text chunks:** `server/rag/chunks.json`

The base language model is:

`google/gemma-4-12B-it`

The multilingual embedding model is:

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

These resources must be obtained or generated separately, with appropriate access and permissions, before the complete AI backend can run.

## Team Contributions

FasalVaani was developed collaboratively by a five-member team as an academic project.

My contribution focused on the AI and RAG pipeline, including agricultural document processing, text chunking, embeddings, FAISS-based retrieval, and connecting retrieved context with the language model. I also contributed to integrating weather and agricultural market information APIs.

Other project components were developed collaboratively by the team.

## Current Limitations

- The application has been tested in a local network environment and has not been publicly deployed.
- Running the complete AI backend requires the fine-tuned model adapter, RAG assets, and compatible GPU resources.
- Model weights, datasets, and private credentials are not included in this repository.
- The current implementation primarily focuses on sugarcane cultivation.

## Future Improvements

- Cloud deployment of the backend and mobile application.
- Expansion of agricultural knowledge coverage to additional crops.
- Further improvements to response accuracy and retrieval quality.
- Additional farmer-friendly interaction features.

---

**Developed as a collaborative five-member academic project.**
