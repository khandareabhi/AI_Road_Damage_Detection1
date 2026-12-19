
from pymongo import MongoClient
from dotenv import load_dotenv
import os

# Get the exact location of this Python file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load .env from backend folder
ENV_PATH = os.path.join(BASE_DIR, ".env")
load_dotenv(ENV_PATH)

# Read environment variables
MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB = os.getenv("MONGO_DB")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION")

print("Environment file exists:", os.path.exists(ENV_PATH))
print("Database name:", MONGO_DB)
print("Collection name:", MONGO_COLLECTION)

if not all([MONGO_URI, MONGO_DB, MONGO_COLLECTION]):
    raise ValueError("Missing MongoDB settings. Check backend/.env")

client = MongoClient(MONGO_URI)

try:
    client.admin.command("ping")
    print("\nMongoDB connected successfully!")

    db = client[MONGO_DB]
    collection = db[MONGO_COLLECTION]

    print("Total documents:", collection.count_documents({}))

    for document in collection.find():
        print("\nPrediction Record:")
        print(document)

except Exception as e:
    print("MongoDB error:", e)

finally:
    client.close()
