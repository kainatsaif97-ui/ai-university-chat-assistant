# AI University Chat Assistant

An intelligent, context-aware university assistant built with **Python**, **Flask**, **TensorFlow/Keras**, **NLTK**, and **MySQL** to answer student and visitor inquiries about admissions, academic programs, departments, and campus information.

## Key Features
- **Intent Classification with Deep Learning:** Uses a trained Keras neural network (`chatbot_model.h5`) with Bag-of-Words (`words.pkl`) and intent classes (`classes.pkl`).
- **NLP Preprocessing:** Tokenizes and lemmatizes user queries using NLTK (`WordNetLemmatizer`).
- **Confidence Threshold & Out-of-Scope Handling:** Filters low-confidence predictions (`< 0.50`) and politely guides out-of-scope queries back to university topics.
- **Session Context Management:** Supports multi-turn conversational context using Flask sessions (`context_set` and `context_filter`).
- **Chat Logging (Optional MySQL):** Logs predicted `tag`, `user_msg`, and `bot_res` into the `chat_logs` table inside the `university_bot` MySQL database when configured.

## Project Structure
```text
├── app.py              # Flask web application and intent prediction/response routes
├── train.py            # Model training script using intents and NLTK preprocessing
├── intent.json         # Intents, patterns, responses, and context definitions
├── chatbot_model.h5    # Trained TensorFlow/Keras neural network model
├── words.pkl           # Serialized vocabulary list
├── classes.pkl         # Serialized intent labels
└── templates/
    └── index.html      # Chat user interface