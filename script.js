// ============================================================
// 1. FAQ DATASET — questions & answers about a (fictional) coding club
// ============================================================
const faqs = [
  { q: "How do I join the coding club?", a: "You can join by filling out the registration form on our website, or just show up to any Friday meetup! 🎉" },
  { q: "Is there a membership fee?", a: "Nope, membership is completely free for all students. 💸" },
  { q: "Do I need prior coding experience?", a: "Not at all! We have beginner-friendly tracks alongside advanced ones. 👶💻" },
  { q: "What programming languages do you teach?", a: "We mainly focus on Python, JavaScript, and C++, with occasional workshops on other languages." },
  { q: "When and where do meetups happen?", a: "We meet every Friday at 5 PM in the Computer Science lab, Room 204." },
  { q: "How can I become a mentor?", a: "Reach out to any club coordinator after attending at least 3 sessions, and you can apply to mentor juniors." },
  { q: "Do you offer certificates?", a: "Yes! Members who complete at least one project receive a participation certificate. 📜" },
  { q: "Can I bring my own laptop?", a: "Yes, please bring your own laptop if possible. A few shared laptops are available for those who don't have one." },
  { q: "How do I contact the club organizers?", a: "You can email us at codingclub@university.edu or message us on Instagram @uni.codingclub" },
  { q: "Are there any hackathons organized by the club?", a: "Yes, we host an internal hackathon every semester and help students prepare for external hackathons too. 🏆" },
  { q: "What projects can I work on as a beginner?", a: "Beginners usually start with small projects like a to-do list app, calculator, or a simple website." },
  { q: "Is attendance compulsory for every meetup?", a: "Attendance isn't compulsory, but regular attendees get priority for mentorship and hackathon teams." },
  { q: "Do you help with internship or job preparation?", a: "Yes, we run resume review sessions and mock interviews closer to placement season." },
  { q: "How do I request a topic for a workshop?", a: "You can suggest topics through our feedback form, and we try to cover popular requests each month." },
  { q: "What is the club's social media handle?", a: "We're on Instagram and LinkedIn as @uni.codingclub — follow us for updates!" },
  {
        q: "What is the coding club?",
        a: "The coding club is a community of students passionate about technology, programming, and building innovative software projects together."
    },
  
    {
        q: "What projects do you work on?",
        a: "We work on diverse projects ranging from web development and mobile apps to machine learning algorithms and competitive programming challenges."
    },
    {
        q: "Who can join the club?",
        a: "The club is open to all students, regardless of their major or programming background. Anyone with a passion for technology is welcome!"
    },
    {
        q: "When are the meetings?",
        a: "We hold our general meetings every Tuesday and Thursday at 5:00 PM in the computer science lab."
    },
    {
        q: "How often do you meet?",
        a: "We meet twice a week for workshops, coding sessions, and guest lectures. We also host hackathons throughout the semester."
    },
    {
        q: "Do I need prior coding experience?",
        a: "Not at all! We welcome complete beginners and host foundational coding bootcamps to get you started from scratch."
    },
    {
        q: "What programming languages do you use?",
        a: "We primarily work with JavaScript, Python, C++, and Java, depending on the track (web development, data science, or competitive programming)."
    },
    {
        q: "Are there any hackathons hosted by the club?",
        a: "Yes! We host two major campus-wide hackathons every semester where members can team up, build prototypes, and win prizes."
    },
    {
        q: "Can I join the club management team?",
        a: "Applications for core committee roles and technical leads open at the end of every academic year for active members."
    },
    {
        q: "Where is the computer science lab located?",
        a: "The main computer science lab is located on the third floor of the academic block, right next to the department office."
    }
];

// ============================================================
// 2. NLP PREPROCESSING (tokenize + clean, like NLTK/spaCy would do)
// ============================================================

// Common stopwords to filter out (a simplified list, same idea as NLTK's stopword corpus)
const STOPWORDS = new Set([
  "a", "an", "the", "is", "are", "am", "do", "does", "did", "i", "you", "your",
  "my", "me", "to", "of", "in", "on", "for", "and", "or", "it", "this", "that",
  "can", "how", "what", "there", "any", "with", "be", "have", "has", "at",
  "as", "if", "so", "we", "our"
]);

/**
 * Cleans and tokenizes a sentence:
 * - lowercases
 * - removes punctuation
 * - splits into words
 * - removes stopwords
 */
function preprocess(text) {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, "")   // strip punctuation
    .split(/\s+/)                   // tokenize by whitespace
    .filter((word) => word && !STOPWORDS.has(word)); // remove stopwords/empties
}

// ============================================================
// 3. TF-IDF VECTORIZATION + COSINE SIMILARITY
// ============================================================

// Precompute tokenized FAQ questions once
const faqTokens = faqs.map((item) => preprocess(item.q));

// Build vocabulary across all FAQ questions
function buildVocabulary(tokenizedDocs) {
  const vocab = new Set();
  tokenizedDocs.forEach((tokens) => tokens.forEach((t) => vocab.add(t)));
  return Array.from(vocab);
}

const vocabulary = buildVocabulary(faqTokens);

// Compute IDF (inverse document frequency) for each vocab word across FAQ corpus
function computeIDF(tokenizedDocs, vocab) {
  const idf = {};
  const totalDocs = tokenizedDocs.length;

  vocab.forEach((word) => {
    const docsContainingWord = tokenizedDocs.filter((tokens) => tokens.includes(word)).length;
    idf[word] = Math.log((totalDocs + 1) / (docsContainingWord + 1)) + 1; // smoothed IDF
  });

  return idf;
}

const idfScores = computeIDF(faqTokens, vocabulary);

// Convert a tokenized sentence into a TF-IDF vector, given the shared vocabulary
function toTFIDFVector(tokens, vocab, idf) {
  const termFreq = {};
  tokens.forEach((t) => (termFreq[t] = (termFreq[t] || 0) + 1));

  return vocab.map((word) => {
    const tf = (termFreq[word] || 0) / (tokens.length || 1);
    return tf * (idf[word] || 0);
  });
}

// Precompute TF-IDF vectors for all FAQ questions
const faqVectors = faqTokens.map((tokens) => toTFIDFVector(tokens, vocabulary, idfScores));

// Cosine similarity between two vectors
function cosineSimilarity(vecA, vecB) {
  let dot = 0, magA = 0, magB = 0;
  for (let i = 0; i < vecA.length; i++) {
    dot += vecA[i] * vecB[i];
    magA += vecA[i] * vecA[i];
    magB += vecB[i] * vecB[i];
  }
  if (magA === 0 || magB === 0) return 0;
  return dot / (Math.sqrt(magA) * Math.sqrt(magB));
}

/**
 * Finds the best matching FAQ for a user's question.
 * Returns { answer, score } — score is the cosine similarity (0 to 1).
 */
function findBestMatch(userQuestion) {
  const userTokens = preprocess(userQuestion);
  const userVector = toTFIDFVector(userTokens, vocabulary, idfScores);

  let bestScore = 0;
  let bestIndex = -1;

  faqVectors.forEach((vec, i) => {
    const score = cosineSimilarity(userVector, vec);
    if (score > bestScore) {
      bestScore = score;
      bestIndex = i;
    }
  });

  return { index: bestIndex, score: bestScore };
}

// ============================================================
// 4. CHAT UI LOGIC
// ============================================================
const chatWindow = document.getElementById("chatWindow");
const chatForm = document.getElementById("chatForm");
const userInput = document.getElementById("userInput");
const quickChips = document.getElementById("quickChips");

const SIMILARITY_THRESHOLD = 0.15; // below this, we treat it as "no good match"

function addMessage(text, sender, confidence) {
  const messageDiv = document.createElement("div");
  messageDiv.className = `message ${sender}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.innerHTML = text;

  if (confidence !== undefined) {
    const conf = document.createElement("span");
    conf.className = "confidence";
    conf.textContent = `Match confidence: ${(confidence * 100).toFixed(0)}%`;
    bubble.appendChild(conf);
  }

  messageDiv.appendChild(bubble);
  chatWindow.appendChild(messageDiv);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

function respondTo(question) {
  addMessage(question, "user");

  const { index, score } = findBestMatch(question);

  setTimeout(() => {
    if (index !== -1 && score >= SIMILARITY_THRESHOLD) {
      addMessage(faqs[index].a, "bot", score);
    } else {
      addMessage(
        "🤔 I'm not sure I understood that. Try asking about joining, fees, meetups, or projects!",
        "bot"
      );
    }
  }, 400); // tiny delay so it feels like the bot is "thinking"
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const question = userInput.value.trim();
  if (!question) return;
  respondTo(question);
  userInput.value = "";
});

quickChips.addEventListener("click", (e) => {
  if (e.target.classList.contains("chip")) {
    respondTo(e.target.textContent);
  }
});