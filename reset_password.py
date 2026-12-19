
from pymongo import MongoClient
from dotenv import load_dotenv
from werkzeug.security import generate_password_hash
from pathlib import Path
import os
import getpass

load_dotenv(Path(__file__).resolve().parent / ".env")

client = MongoClient(os.getenv("MONGO_URI", "mongodb://localhost:27017/"))
db = client[os.getenv("MONGO_DB", "road_damage_db")]

username = input("Enter username: ").strip()

user = db.users.find_one({
    "username": username,
    "role": "user"
})

if user:
    password = input("Enter new password: ")
    confirm = input("Confirm new password: ")

    if len(password) < 8:
        print("Password must be at least 8 characters.")
    elif password != confirm:
        print("Passwords do not match.")
    else:
        db.users.update_one(
            {"_id": user["_id"]},
            {"$set": {
                "password_hash": generate_password_hash(password),
                "active": True
            }}
        )
        print("SUCCESS: Password reset completed.")
else:
    print("User account not found.")

client.close()
