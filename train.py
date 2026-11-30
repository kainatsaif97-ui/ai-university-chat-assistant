import nltk
from nltk.stem import WordNetLemmatizer
import json
import pickle
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import SGD
import random
import os

# Initialize Lemmatizer
lemmatizer = WordNetLemmatizer()

# Download necessary NLTK data
nltk.download('punkt')
nltk.download('wordnet')

# 1. Load the intents file
# Ensure intents.json is in the same folder as this script
try:
    with open('intent.json', 'r') as f:
        intents = json.load(f)
except FileNotFoundError:
    print("Error: 'intents.json' not found. Please ensure it is in the 'train' folder.")
    exit()

words = []
classes = []
documents = []
ignore_words = ['?', '!', '.', ',']

# 2. Preprocess data: Tokenize and Lemmatize
for intent in intents['intents']:
    for pattern in intent['patterns']:
        # Tokenize each word
        w = nltk.word_tokenize(pattern)
        words.extend(w)
        # Add to documents
        documents.append((w, intent['tag']))
        # Add to classes
        if intent['tag'] not in classes:
            classes.append(intent['tag'])

# Lemmatize and remove duplicates
words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_words]
words = sorted(list(set(words)))
classes = sorted(list(set(classes)))

# Save words and classes for use in your Flask/Django app
pickle.dump(words, open('words.pkl', 'wb'))
pickle.dump(classes, open('classes.pkl', 'wb'))

# 3. Create Training Data (Bag of Words)
training = []
output_empty = [0] * len(classes)

for doc in documents:
    bag = []
    pattern_words = doc[0]
    pattern_words = [lemmatizer.lemmatize(word.lower()) for word in pattern_words]
    
    # Create the bag of words array
    for w in words:
        bag.append(1) if w in pattern_words else bag.append(0)
    
    # Create the output row
    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1
    
    training.append([bag, output_row])

# Shuffle and convert to numpy array
random.shuffle(training)
training = np.array(training, dtype=object)

# Create train_x and train_y
train_x = list(training[:, 0])
train_y = list(training[:, 1])

# 4. Build the Model (3-layer Neural Network)
model = Sequential()
model.add(Dense(128, input_shape=(len(train_x[0]),), activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(len(train_y[0]), activation='softmax'))

# 5. Compile and Train
# 'decay' is removed as it is deprecated in newer TensorFlow/Keras
sgd = SGD(learning_rate=0.005, momentum=0.9, nesterov=True)
model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])

print("Starting model training...")
hist = model.fit(np.array(train_x), np.array(train_y), epochs=200, batch_size=5, verbose=1)

# Save the trained model
model.save('chatbot_model.h5')
print("Success: 'chatbot_model.h5' has been created and saved!")
