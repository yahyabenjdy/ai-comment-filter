from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="AI Comment Filter")

# ==============================
# 🔞 BANNED WORD LISTS (for transparency & fast filtering)
# ==============================

TOXIC_WORDS = {
    "insults": [
        "idiot", "stupid", "dumb", "moron", "loser", "useless", "pathetic",
        "terrible", "awful", "horrible", "garbage", "trash", "disgusting",
        "suck", "sucks", "worst", "fail", "junk"
    ],
    "hate": [
        "hate", "racist", "sexist", "bigot", "xenophobe", "homophobe",
        "nazi", "fascist", "discriminate"
    ],
    "threats": [
        "kill", "die", "suffer", "burn", "destroy", "explode", "hurt"
    ]
}

SPAM_WORDS = [
    "free", "offer", "discount", "click here", "buy now", "limited time",
    "http", "www.", ".com", ".net", ".org", "deal", "promo", "coupon",
    "win", "prize", "cash", "earn money", "secret", "exclusive", "act now",
    "get rich", "no cost", "special deal", "amazing offer"
]

# ==============================
# 🧠 Helper Functions
# ==============================

def contains_any_word(text: str, word_list: list) -> bool:
    text_lower = text.lower()
    return any(word in text_lower for word in word_list)

def is_toxic_by_keywords(text: str):
    flagged_categories = []
    for category, words in TOXIC_WORDS.items():
        if contains_any_word(text, words):
            flagged_categories.append(category)
    return len(flagged_categories) > 0, flagged_categories

def is_spam_by_keywords(text: str) -> bool:
    return contains_any_word(text, SPAM_WORDS)

# ==============================
# 🤖 Load AI Model (once at startup)
# ==============================

classifier = pipeline(
    "text-classification",
    model="unitary/toxic-bert",
    return_all_scores=True,
    truncation=True
)

# ==============================
# 📦 Data Models
# ==============================

class CommentRequest(BaseModel):
    text: str

class FilterResponse(BaseModel):
    is_toxic: bool
    toxicity_score: float
    is_spam: bool
    flagged_categories: list[str]

# ==============================
# 🚦 Main Endpoint
# ==============================

@app.post("/filter", response_model=FilterResponse)
async def filter_comment(req: CommentRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Comment text is empty")
    
    # 🔍 STEP 1: Fast keyword-based checks
    is_spam_flag = is_spam_by_keywords(req.text)
    is_toxic_flag, flagged_cats = is_toxic_by_keywords(req.text)
    
    # 🔍 STEP 2: Only run AI model if not already flagged
    toxicity_score = 0.0
    if not is_toxic_flag:
        results = classifier(req.text)
        # Extract 'toxic' label score
        for label in results[0]:
            if label["label"] == "toxic":
                toxicity_score = float(label["score"])
                break
        is_toxic_flag = toxicity_score > 0.85
        # Add fallback category if AI flags but keywords didn't
        if is_toxic_flag and not flagged_cats:
            flagged_cats = ["toxic"]

    return FilterResponse(
        is_toxic=is_toxic_flag,
        toxicity_score=toxicity_score,
        is_spam=is_spam_flag,
        flagged_categories=flagged_cats
    )

# ==============================
# 🏠 Optional: Root endpoint (nice for testing)
# ==============================

@app.get("/")
async def root():
    return {
        "message": "AI Comment Filter is running!",
        "docs": "/docs",
        "toxic_words": list(TOXIC_WORDS.keys()),
        "spam_words_sample": SPAM_WORDS[:5]  # show first 5
    }