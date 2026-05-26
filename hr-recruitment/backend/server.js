// ══════════════════════════════════════════════════════════════════════════════
//  ENTERPRISE AI RECRUITMENT BACKEND — HYBRID v3.9 + Feature Patches + Vision OCR
//  Feature 1 — View Resume:
//    • multer switched to diskStorage — files saved to ./uploads/
//    • resumeFile: String added to Candidate schema
//    • processOneResume accepts + stores resumeFilePath
//    • /uploads served statically
//  Feature 2 — Circular progress handled entirely in dashboard.html
//  Feature 3 — Vision OCR for scanned/image-based PDFs:
//    • pdfjs-dist + canvas for high-res page rendering (3× scale, lossless PNG)
//    • Sequential per-page OpenAI Vision extraction (detail=high, max_tokens=16384)
//    • All pages processed — no early stop, no character-count bail-out
//    • Candidate name corruption detection + email-based recovery for OCR resumes
//    • extractTextFromBuffer returns { text, usedVision }
//    • extractInfo accepts usedVision flag
//  Feature 4 — Edit Custom Role:
//    • PUT /api/roles/:name — update existing custom role in-place
//    • Updates both MongoDB (CustomRole) and in-memory ROLE_DESCRIPTIONS cache
//    • Built-in roles are protected from editing (403)
//    • Duplicate name check excludes the role being edited
//  Feature 5 — View Score:
//    • GET /api/candidates/:id/score — returns all stored scoring fields
//    • Read-only: no re-scoring, no AI calls, no side effects
//    • Used by the View Score button in the Dashboard candidate table
// ══════════════════════════════════════════════════════════════════════════════

const express    = require('express');
const path       = require('path');
const cors       = require('cors');
const multer     = require('multer');
const mongoose   = require('mongoose');
const nodemailer = require('nodemailer');
const AdmZip     = require('adm-zip');
const pdfParse   = require('pdf-parse');
const crypto     = require('crypto');
const fs         = require('fs');
const mammoth    = require('mammoth');
const OpenAI     = require('openai');
require('dotenv').config();

const app = express();
app.use(cors());
app.use(express.json({ limit: '10mb' }));
app.use(
  '/uploads',
  express.static(path.join(__dirname, 'uploads'))
);

// ══════════════════════════════════════════════════════════════════════════════
//  v3.9 — AUTHENTICATION: HARDCODED USERS + SESSION STORE
// ══════════════════════════════════════════════════════════════════════════════
const HARDCODED_USERS = {
  admin   : { password: 'admin123',   displayName: 'Administrator' },
  hr1     : { password: 'hr123',      displayName: 'HR Officer 1'  },
  hr2     : { password: 'hr123',      displayName: 'HR Officer 2'  },
  manager : { password: 'manager123', displayName: 'Manager'       },
};

const activeSessions = new Map();
const SESSION_TTL_MS = 8 * 60 * 60 * 1000;

function generateToken() {
  return crypto.randomBytes(32).toString('hex');
}

function createSession(username) {
  const token = generateToken();
  activeSessions.set(token, {
    username,
    displayName : HARDCODED_USERS[username].displayName,
    expiresAt   : Date.now() + SESSION_TTL_MS,
  });
  return token;
}

function validateToken(token) {
  if (!token) return null;
  const session = activeSessions.get(token);
  if (!session) return null;
  if (Date.now() > session.expiresAt) {
    activeSessions.delete(token);
    return null;
  }
  return session;
}

setInterval(() => {
  const now = Date.now();
  for (const [token, session] of activeSessions.entries()) {
    if (now > session.expiresAt) activeSessions.delete(token);
  }
}, 30 * 60 * 1000);

function verifyAuth(req, res, next) {
  const authHeader = req.headers['authorization'] || req.headers['Authorization'] || '';
  const token = authHeader.startsWith('Bearer ') ? authHeader.slice(7) : null;
  const session = validateToken(token);
  if (!session) {
    return res.status(401).json({ error: 'Unauthorized. Please log in.' });
  }
  req.session = session;
  next();
}

// ══════════════════════════════════════════════════════════════════════════════
//  PUBLIC ROUTES
// ══════════════════════════════════════════════════════════════════════════════
app.get('/api/health', (req, res) => res.json({ ok: true }));

app.post('/api/login', (req, res) => {
  const { username, password } = req.body || {};
  if (!username || !password) {
    return res.status(400).json({ error: 'Username and password are required.' });
  }
  const user = HARDCODED_USERS[username.trim().toLowerCase()];
  if (!user || user.password !== password) {
    return res.status(401).json({ error: 'Invalid username or password.' });
  }
  const token = createSession(username.trim().toLowerCase());
  console.log(`🔐 Login: "${username}" authenticated`);
  return res.json({
    ok          : true,
    token,
    username    : username.trim().toLowerCase(),
    displayName : user.displayName,
  });
});

app.post('/api/logout', (req, res) => {
  const authHeader = req.headers['authorization'] || '';
  const token = authHeader.startsWith('Bearer ') ? authHeader.slice(7) : null;
  if (token) {
    activeSessions.delete(token);
    console.log(`🔓 Logout: token invalidated`);
  }
  return res.json({ ok: true });
});

// ══════════════════════════════════════════════════════════════════════════════
//  OPENAI SETUP
// ══════════════════════════════════════════════════════════════════════════════
const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

// ══════════════════════════════════════════════════════════════════════════════
//  RATE LIMITER
// ══════════════════════════════════════════════════════════════════════════════
const GEMINI_DELAY_MS   = parseInt(process.env.GEMINI_DELAY_MS   || '6000');
const GEMINI_TIMEOUT_MS = parseInt(process.env.GEMINI_TIMEOUT_MS || '30000');
let   lastGeminiCall    = 0;

async function waitForRateLimit() {
  const now     = Date.now();
  const elapsed = now - lastGeminiCall;
  if (elapsed < GEMINI_DELAY_MS) {
    const wait = GEMINI_DELAY_MS - elapsed;
    console.log(`   ⏳ Rate limit wait: ${wait}ms`);
    await new Promise(r => setTimeout(r, wait));
  }
  lastGeminiCall = Date.now();
}

// ══════════════════════════════════════════════════════════════════════════════
//  VISION CONFIG (for scanned/image-based PDFs)
// ══════════════════════════════════════════════════════════════════════════════
const VISION_MAX_PAGES        = parseInt(process.env.VISION_MAX_PAGES        || '50');
const VISION_MIN_TEXT_CHARS   = parseInt(process.env.VISION_MIN_TEXT_CHARS   || '10');
const VISION_JPEG_QUALITY     = parseFloat(process.env.VISION_JPEG_QUALITY   || '1.0');
const VISION_PAGE_SCALE       = parseFloat(process.env.VISION_PAGE_SCALE     || '5.0');
const VISION_EARLY_STOP_CHARS = parseInt(process.env.VISION_EARLY_STOP_CHARS || '999999');
const VISION_PAGE_TIMEOUT_MS  = parseInt(process.env.VISION_PAGE_TIMEOUT_MS  || '60000');

// ══════════════════════════════════════════════════════════════════════════════
//  VISION OCR — pdfjs + canvas lazy loaders
// ══════════════════════════════════════════════════════════════════════════════
let _pdfjsLib     = null;
let _canvasModule = null;

async function getPdfjsAndCanvas() {
  if (_pdfjsLib && _canvasModule) return { pdfjsLib: _pdfjsLib, canvasModule: _canvasModule };
  try {
    _pdfjsLib = require('pdfjs-dist/legacy/build/pdf.js');
    _pdfjsLib.GlobalWorkerOptions.workerSrc = '';
  } catch (err) {
    throw new Error(`pdfjs-dist is not installed. Run: npm install pdfjs-dist canvas\n  (${err.message})`);
  }
  try { _canvasModule = require('canvas'); }
  catch (err) { throw new Error(`canvas is not installed. Run: npm install canvas\n  (${err.message})`); }
  return { pdfjsLib: _pdfjsLib, canvasModule: _canvasModule };
}

class NodeCanvasFactory {
  constructor(canvasModule) { this._Canvas = canvasModule.Canvas; }
  create(width, height) {
    const canvas = new this._Canvas(width, height);
    return { canvas, context: canvas.getContext('2d') };
  }
  reset(c, w, h) { c.canvas.width = w; c.canvas.height = h; }
  destroy(c) { c.canvas.width = 0; c.canvas.height = 0; c.canvas = null; c.context = null; }
}

async function renderPageToBase64(page, canvasModule, scale, jpegQuality) {
  const viewport      = page.getViewport({ scale });
  const canvasFactory = new NodeCanvasFactory(canvasModule);
  const canvasAndCtx  = canvasFactory.create(viewport.width, viewport.height);

  await page.render({
    canvasContext : canvasAndCtx.context,
    viewport,
    canvasFactory,
    intent        : 'print',
  }).promise;

  // Prefer lossless PNG; fall back to max-quality JPEG if PNG exceeds ~18MB
  const pngBuffer = canvasAndCtx.canvas.toBuffer('image/png');
  if (pngBuffer.length <= 18 * 1024 * 1024) {
    canvasFactory.destroy(canvasAndCtx);
    return { base64: pngBuffer.toString('base64'), mimeType: 'image/png' };
  }
  const jpgBuffer = canvasAndCtx.canvas.toBuffer('image/jpeg', { quality: jpegQuality });
  canvasFactory.destroy(canvasAndCtx);
  return { base64: jpgBuffer.toString('base64'), mimeType: 'image/jpeg' };
}

async function extractTextFromSinglePageVision(base64, mimeType, pageNum, filename) {
  const visionContent = [
    {
      type: 'text',
      text:
        'You are a professional document OCR assistant with expert-level accuracy.\n\n' +
        'Your ONLY task: extract EVERY single character of visible text from this resume page image.\n\n' +
        'CRITICAL RULES — follow without exception:\n' +
        '- Extract ALL text. Do not skip, truncate, summarize, or omit anything.\n' +
        '- Preserve exact original structure: section headings, bullet points, dates, numbers, symbols, punctuation.\n' +
        '- Preserve line breaks exactly as they appear visually on the page.\n' +
        '- Extract all tables, columns, sidebars, headers, footers, and watermarks if present.\n' +
        '- Do NOT paraphrase. Do NOT rewrite. Do NOT interpret. Output raw text only.\n' +
        '- Do NOT add any introduction, explanation, commentary, or preamble.\n' +
        '- Do NOT add markdown formatting (no **, no ##, no ---).\n' +
        '- If text appears in multiple columns, extract left column fully, then right column.\n' +
        '- If a word is partially cut off at the edge, extract whatever characters are visible.\n' +
        '- If the page is blank or completely unreadable, output only the word: [BLANK]\n\n' +
        'Extract every character of text from this page now:',
    },
    {
      type      : 'image_url',
      image_url : {
        url    : `data:${mimeType};base64,${base64}`,
        detail : 'high',
      },
    },
  ];

  const pageTimeoutPromise = new Promise((_, reject) =>
    setTimeout(
      () => reject(new Error(`Vision page timeout after ${VISION_PAGE_TIMEOUT_MS}ms`)),
      VISION_PAGE_TIMEOUT_MS
    )
  );

  const visionCall = openai.chat.completions.create({
    model      : 'gpt-4.1-mini',
    messages   : [{ role: 'user', content: visionContent }],
    temperature: 0,
    max_tokens : 16384,
  });

  const result    = await Promise.race([visionCall, pageTimeoutPromise]);
  const extracted = (result?.choices?.[0]?.message?.content || '').trim();
  return extracted === '[BLANK]' ? '' : extracted;
}

async function extractScannedPDFWithVision(buffer, filename) {
  console.log(`   🔍 [Vision] Scanned PDF detected: "${filename}" — starting full sequential Vision extraction`);

  let pdfjsLib, canvasModule;
  try { ({ pdfjsLib, canvasModule } = await getPdfjsAndCanvas()); }
  catch (loadErr) { throw new Error(`Vision dependencies unavailable: ${loadErr.message}`); }

  let pdfDocument;
  try {
    const loadingTask = pdfjsLib.getDocument({
      data            : new Uint8Array(buffer),
      useSystemFonts  : true,
      disableFontFace : false,
    });
    pdfDocument = await loadingTask.promise;
  } catch (pdfErr) { throw new Error(`pdfjs failed to load document: ${pdfErr.message}`); }

  const totalPages  = pdfDocument.numPages;
  const pagesToScan = Math.min(totalPages, VISION_MAX_PAGES);

  console.log(`   🔍 [Vision] PDF has ${totalPages} page(s) — processing ALL ${pagesToScan} page(s) at ${VISION_PAGE_SCALE}× scale, lossless quality`);

  const pageTexts    = [];
  let   successCount = 0;
  let   skippedCount = 0;

  for (let pageNum = 1; pageNum <= pagesToScan; pageNum++) {
    let base64, mimeType;

    try {
      console.log(`   🖼️  [Vision] Rendering page ${pageNum}/${pagesToScan} of "${filename}" at scale ${VISION_PAGE_SCALE}×...`);
      const page     = await pdfDocument.getPage(pageNum);
      const rendered = await renderPageToBase64(page, canvasModule, VISION_PAGE_SCALE, VISION_JPEG_QUALITY);
      base64   = rendered.base64;
      mimeType = rendered.mimeType;
      page.cleanup();
      console.log(`   🖼️  [Vision] Page ${pageNum} rendered as ${mimeType} (${Math.round(base64.length * 0.75 / 1024)} KB)`);
    } catch (renderErr) {
      console.log(`   ⚠️  [Vision] Page ${pageNum} render failed — skipping: ${renderErr.message}`);
      skippedCount++;
      continue;
    }

    await waitForRateLimit();

    let pageText = '';
    try {
      console.log(`   📤 [Vision] Sending page ${pageNum}/${pagesToScan} to OpenAI Vision (detail=high, max_tokens=16384)...`);
      pageText = await extractTextFromSinglePageVision(base64, mimeType, pageNum, filename);
      console.log(`   📥 [Vision] Page ${pageNum} extracted: ${pageText.length} chars`);
    } catch (visionErr) {
      console.log(`   ⚠️  [Vision] Page ${pageNum} Vision request failed — skipping: ${visionErr.message}`);
      skippedCount++;
      continue;
    }

    if (pageText.length > 0) {
      pageTexts.push(pageText);
      successCount++;
    }
  }

  if (pageTexts.length === 0)
    throw new Error('Vision extraction produced no usable text from any page');

  const combinedText = pageTexts.join('\n\n');
  console.log(
    `   ✅ [Vision] Complete: ${combinedText.length} chars extracted from ` +
    `${successCount} page(s) (${skippedCount} skipped) of "${filename}"`
  );
  return combinedText;
}

// ══════════════════════════════════════════════════════════════════════════════
//  SCORE CACHE
// ══════════════════════════════════════════════════════════════════════════════
const scoreCache = new Map();

function resumeHash(text, role) {
  return crypto.createHash('sha256').update(text + role).digest('hex');
}

// ══════════════════════════════════════════════════════════════════════════════
//  ROLE TEMPLATE CACHE
// ══════════════════════════════════════════════════════════════════════════════
const roleTemplateCache = new Map();

function normalizeRoleName(name) {
  return name.trim().toLowerCase().replace(/\s+/g, ' ');
}

// ══════════════════════════════════════════════════════════════════════════════
//  UPLOAD SESSION PROGRESS STORE
// ══════════════════════════════════════════════════════════════════════════════
const uploadSessions = new Map();

function createSession_upload(sessionId, total) {
  uploadSessions.set(sessionId, {
    current  : 0,
    total,
    fileName : '',
    status   : 'starting',
    errors   : [],
    done     : false,
  });
}

function updateSession(sessionId, patch) {
  const s = uploadSessions.get(sessionId);
  if (s) uploadSessions.set(sessionId, { ...s, ...patch });
}

function updateSubProgress(sessionId, fileIndex, totalFiles, subStep, subStepTotal, stageName, fileName) {
  const basePercent    = (fileIndex / totalFiles) * 100;
  const stepPercent    = (subStep / subStepTotal) * (100 / totalFiles);
  const currentPercent = Math.min(99, Math.round(basePercent + stepPercent));
  updateSession(sessionId, {
    currentPercent,
    currentStage : stageName,
    currentFile  : fileName,
  });
}

function pushSessionError(sessionId, fileName, error) {
  const s = uploadSessions.get(sessionId);
  if (s) {
    s.errors.push({ fileName, error });
    uploadSessions.set(sessionId, s);
  }
}

function scheduleSessionCleanup(sessionId) {
  setTimeout(() => uploadSessions.delete(sessionId), 10 * 60 * 1000);
}

// ══════════════════════════════════════════════════════════════════════════════
//  EMAIL / SMTP SETUP
// ══════════════════════════════════════════════════════════════════════════════
const mailer = nodemailer.createTransport({
  host   : process.env.SMTP_HOST || 'smtp.gmail.com',
  port   : parseInt(process.env.SMTP_PORT || '587'),
  secure : process.env.SMTP_SECURE === 'true',
  auth   : {
    user : process.env.SMTP_USER || process.env.EMAIL_USER,
    pass : process.env.SMTP_PASS || process.env.EMAIL_PASS,
  },
});

const FROM_NAME    = process.env.EMAIL_FROM_NAME || 'HR Team';
const FROM_ADDRESS = process.env.EMAIL_FROM_ADDRESS || process.env.EMAIL_USER || process.env.SMTP_USER || 'hr@company.com';const COMPANY_NAME = process.env.COMPANY_NAME  || 'Nexusnow.ai';
const HR_EMAIL     = process.env.HR_REPLY_EMAIL || FROM_ADDRESS;

// ══════════════════════════════════════════════════════════════════════════════
//  MONGODB CONNECTION
// ══════════════════════════════════════════════════════════════════════════════
mongoose.connect(process.env.MONGO_URI)
  .then(async () => {
    console.log('✅ MongoDB connected');
    try {
      const saved = await CustomRole.find({});
      saved.forEach(r => {
        if (!ROLE_DESCRIPTIONS[r.name]) {
          ROLE_DESCRIPTIONS[r.name] = {
            skills    : r.skills,
            experience: r.experience,
            projects  : r.projects,
            keywords  : r.keywords,
          };
          console.log(`   ↳ Loaded custom role: "${r.name}" (${r.keywords.length} keywords)`);
        }
      });
      if (saved.length) console.log(`📋 ${saved.length} custom role(s) merged into scoring engine`);
    } catch (err) {
      console.log('⚠️  Custom role load failed (non-fatal):', err.message);
    }
  })
  .catch(err => console.log('❌ MongoDB error:', err));

// ══════════════════════════════════════════════════════════════════════════════
//  SCORE CACHE SCHEMA
// ══════════════════════════════════════════════════════════════════════════════
const ScoreCache = mongoose.model('ScoreCache', new mongoose.Schema({
  hash      : { type: String, unique: true, index: true },
  result    : Object,
  role      : String,
  createdAt : { type: Date, default: Date.now },
}));

const CustomRole = mongoose.model('CustomRole', new mongoose.Schema({
  name        : { type: String, unique: true, index: true },
  skills      : String,
  experience  : String,
  projects    : String,
  keywords    : [String],
  createdAt   : { type: Date, default: Date.now },
  createdBy   : { type: String, default: 'HR' },
}));

// ══════════════════════════════════════════════════════════════════════════════
//  CANDIDATE SCHEMA
// ══════════════════════════════════════════════════════════════════════════════
const candidateSchema = new mongoose.Schema({
  name              : String,
  email             : String,
  phone             : String,
  role              : String,
  skills            : [String],
  source            : { type: String, default: 'upload' },

  score             : Number,
  status            : String,

  semanticScore     : Number,
  keywordScore      : Number,
  dimensionScore    : Number,

  dimensions : {
    roleRelevance      : Number,
    technicalSkills    : Number,
    domainKnowledge    : Number,
    experienceDepth    : Number,
    experienceBreadth  : Number,
    educationalQual    : Number,
    certifications     : Number,
    leadershipCap      : Number,
    problemSolving     : Number,
    businessImpact     : Number,
    communicationInd   : Number,
    stabilityContinu   : Number,
    growthTrajectory   : Number,
    culturalFit        : Number,
    innovationLearning : Number,
    toolPlatform       : Number,
    globalExposure     : Number,
    complianceGov      : Number,
    deliveryMethod     : Number,
    resumeQuality      : Number,
  },

  matchedKeywords   : [String],
  missingKeywords   : [String],
  strengths         : [String],
  weaknesses        : [String],
  riskFactors       : [String],
  hiringConfidence  : String,
  interviewRound    : String,
  recommendation    : String,
  scoreSummary      : String,
  yearsOfExperience : Number,
  scoredByAI        : { type: Boolean, default: true },

  skillsScore       : Number,
  experienceScore   : Number,
  projectsScore     : Number,
  fitmentScore      : Number,
  strongPoints      : [String],
  missingSkills     : [String],
  dimensionReasons  : { type: Object, default: {} },

  resumeFile           : { type: String },
  resumeHash           : { type: String, index: true },

  shortlistEmailSent   : { type: Boolean, default: false },
  shortlistEmailSentAt : Date,
  rejectionEmailSent   : { type: Boolean, default: false },
  rejectionEmailSentAt : Date,

  examToken         : String,
  examCompleted     : { type: Boolean, default: false },
  examScore         : Number,
  examPassed        : Boolean,
  warnings          : { type: Number, default: 0 },
  proctorLog        : [Object],

  appliedAt         : { type: Date, default: Date.now },
});

const Candidate = mongoose.model('Candidate', candidateSchema);

// ══════════════════════════════════════════════════════════════════════════════
//  KEYWORD MATCHING ENGINE
// ══════════════════════════════════════════════════════════════════════════════
function matchSingleTerm(text, term) {
  const words = term.trim().split(/\s+/);
  if (words.length > 1) {
    return text.toLowerCase().includes(term.toLowerCase());
  }
  const escaped = term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const re = new RegExp('(?<![a-zA-Z0-9])' + escaped, 'i');
  return re.test(text);
}

const KEYWORD_ALIASES = {
  'langchain'     : ['langchain', 'lang chain', 'crewai', 'crew ai', 'llamaindex',
                     'llama index', 'haystack', 'autogen', 'auto gen', 'dspy',
                     'semantic kernel', 'agentops'],
  'openai'        : ['openai', 'open ai', 'gemini', 'google gemini', 'claude',
                     'anthropic', 'gpt-4', 'gpt4', 'gpt-3', 'mistral', 'cohere',
                     'llama', 'ollama'],
  'huggingface'   : ['huggingface', 'hugging face', 'hugging-face',
                     'hf transformers', 'transformers library'],
  'vector'        : ['vector', 'vector db', 'vector database', 'vectordb',
                     'faiss', 'chromadb', 'chroma', 'pinecone', 'weaviate',
                     'qdrant', 'milvus', 'pgvector'],
  'embeddings'    : ['embeddings', 'embedding', 'text embedding',
                     'sentence transformer', 'semantic search'],
  'transformers'  : ['transformers', 'transformer', 'bert', 'gpt', 't5',
                     'attention mechanism', 'self-attention'],
  'genai'         : ['genai', 'gen ai', 'generative ai', 'generative artificial',
                     'large language model', 'foundation model'],
  'mlops'         : ['mlops', 'ml ops', 'mlflow', 'kubeflow', 'model deployment',
                     'model serving', 'model monitoring', 'model registry',
                     'model pipeline', 'bentoml', 'seldon', 'ray serve'],
  'azure ai'      : ['azure ai', 'azure cognitive', 'azure openai', 'azure ml',
                     'azure machine learning', 'azure', 'aws sagemaker',
                     'sagemaker', 'vertex ai', 'google cloud ai'],
  'rag'           : ['rag', 'retrieval augmented', 'retrieval-augmented'],
  'llm'           : ['llm', 'large language model', 'language model'],
  'machine learning' : ['machine learning', 'ml model', 'supervised learning',
                        'deep learning', 'neural network'],
};

function matchKeyword(text, keyword) {
  const aliases = KEYWORD_ALIASES[keyword.toLowerCase()] || [keyword];
  return aliases.some(alias => matchSingleTerm(text, alias));
}

function scoreKeywords(text, keywords) {
  const matched = keywords.filter(kw => matchKeyword(text, kw));
  const missing = keywords.filter(kw => !matchKeyword(text, kw));
  const score   = Math.round((matched.length / Math.max(keywords.length, 1)) * 100);
  return { matched, missing, score };
}

// ══════════════════════════════════════════════════════════════════════════════
//  ACTIVATION CURVE FUNCTIONS
// ══════════════════════════════════════════════════════════════════════════════
function sigmoid(x, k = 0.08, midpoint = 50) {
  const clamped = Math.max(0, Math.min(100, x));
  return (1 / (1 + Math.exp(-k * (clamped - midpoint)))) * 100;
}

function sCurve(x, k = 0.12, midpoint = 50) {
  const clamped = Math.max(0, Math.min(100, x));
  const s = 1 / (1 + Math.exp(-k * (clamped - midpoint)));
  return Math.pow(s, 0.8) * 100;
}

function tanhCurve(x, k = 0.06, midpoint = 50) {
  const clamped = Math.max(0, Math.min(100, x));
  const t = Math.tanh(k * (clamped - midpoint));
  return ((t + 1) / 2) * 100;
}

function relu(x, threshold = 30) {
  const clamped = Math.max(0, Math.min(100, x));
  return Math.max(0, ((clamped - threshold) / (100 - threshold)) * 100);
}

function reluSigmoid(x, threshold = 20) {
  const clamped  = Math.max(0, Math.min(100, x));
  const gated    = Math.max(0, clamped - threshold);
  const remapped = (gated / (100 - threshold)) * 100;
  return sigmoid(remapped, 0.08, 50);
}

function reluTanh(x, threshold = 20) {
  const clamped  = Math.max(0, Math.min(100, x));
  const gated    = Math.max(0, clamped - threshold);
  const remapped = (gated / (100 - threshold)) * 100;
  return tanhCurve(remapped, 0.06, 50);
}

function applyCurve(dimension, rawScore) {
  const raw = Math.max(0, Math.min(100, rawScore || 0));
  switch (dimension) {
    case 'roleRelevance'      : return sigmoid(raw);
    case 'technicalSkills'    : return reluSigmoid(raw);
    case 'domainKnowledge'    : return sigmoid(raw);
    case 'experienceDepth'    : return sCurve(raw);
    case 'experienceBreadth'  : return reluSigmoid(raw);
    case 'educationalQual'    : return relu(raw, 25);
    case 'certifications'     : return relu(raw, 20);
    case 'leadershipCap'      : return sCurve(raw);
    case 'problemSolving'     : return sigmoid(raw);
    case 'businessImpact'     : return sCurve(raw);
    case 'communicationInd'   : return sigmoid(raw);
    case 'stabilityContinu'   : return tanhCurve(raw);
    case 'growthTrajectory'   : return sCurve(raw);
    case 'culturalFit'        : return tanhCurve(raw);
    case 'innovationLearning' : return sigmoid(raw);
    case 'toolPlatform'       : return relu(raw, 30);
    case 'globalExposure'     : return sigmoid(raw);
    case 'complianceGov'      : return reluTanh(raw);
    case 'deliveryMethod'     : return relu(raw, 20);
    case 'resumeQuality'      : return tanhCurve(raw);
    default                   : return raw;
  }
}

const DIM_WEIGHTS = {
  roleRelevance      : 12,
  technicalSkills    : 10,
  domainKnowledge    :  8,
  experienceDepth    :  8,
  experienceBreadth  :  5,
  educationalQual    :  4,
  certifications     :  4,
  leadershipCap      :  6,
  problemSolving     :  6,
  businessImpact     :  8,
  communicationInd   :  4,
  stabilityContinu   :  4,
  growthTrajectory   :  5,
  culturalFit        :  3,
  innovationLearning :  3,
  toolPlatform       :  2,
  globalExposure     :  2,
  complianceGov      :  1,
  deliveryMethod     :  1,
  resumeQuality      :  4,
};

const WEIGHT_TOTAL = Object.values(DIM_WEIGHTS).reduce((s, w) => s + w, 0);
console.log(`📊 Dimension weights total: ${WEIGHT_TOTAL} ${WEIGHT_TOTAL === 100 ? '✅' : '❌ should be 100'}`);

function computeDimensionScore(rawDims) {
  let weightedSum = 0;
  for (const [dim, weight] of Object.entries(DIM_WEIGHTS)) {
    const raw    = rawDims[dim] || 0;
    const curved = applyCurve(dim, raw);
    weightedSum += (curved / 100) * weight;
  }
  return Math.min(100, Math.round((weightedSum / WEIGHT_TOTAL) * 100));
}

function computeFinalScore(semantic, keyword, dimension) {
  return Math.min(100, Math.round(
    (0.45 * semantic) +
    (0.35 * keyword)  +
    (0.20 * dimension)
  ));
}

// ══════════════════════════════════════════════════════════════════════════════
//  ROLE DESCRIPTIONS
// ══════════════════════════════════════════════════════════════════════════════
const ROLE_DESCRIPTIONS = {
  'Full Stack Engineer': {
    skills    : 'React, Node.js, .NET Core, TypeScript, JavaScript, SQL, REST APIs, HTML, CSS, Azure, Docker, MongoDB',
    experience: 'Full stack web development, building scalable web applications, API development, CI/CD pipelines',
    projects  : 'Web apps, SaaS products, dashboards, e-commerce platforms, REST APIs, microservices',
    keywords  : ['react','node','javascript','typescript','.net','sql','api','html','css','azure','docker','mongodb','git','agile','devops','rest','microservices'],
  },
  'Platform Engineer': {
    skills    : 'Kubernetes, Docker, DevOps, CI/CD, Terraform, Ansible, Linux, Azure, AWS, Helm, Jenkins, Prometheus',
    experience: 'Infrastructure automation, cloud platforms, deployment pipelines, site reliability engineering',
    projects  : 'Cloud migration, CI/CD pipelines, container orchestration, infrastructure as code, monitoring stacks',
    keywords  : ['kubernetes','docker','devops','ci/cd','linux','terraform','ansible','azure','aws','helm','jenkins','prometheus','grafana','sre','iac','gitops'],
  },
  'AI Engineer': {
    skills    : 'Python, LLM, RAG, LangChain, PyTorch, OpenAI API, Azure AI, HuggingFace, FastAPI, Vector DB, MLOps',
    experience: 'Building AI/ML applications, LLM integrations, RAG pipelines, model fine-tuning, NLP systems',
    projects  : 'Chatbots, RAG systems, ML models, AI APIs, recommendation systems, NLP tools, GenAI products',
    keywords  : ['python','llm','rag','langchain','openai','pytorch','machine learning','azure ai','huggingface','fastapi','vector','embeddings','mlops','genai','transformers','nlp'],
  },
  'AI Architect': {
    skills    : 'ML Architecture, System Design, MLOps, Deep Learning, LLM, Transformers, Azure, Model Deployment, Data Engineering',
    experience: 'Designing large-scale AI systems, leading AI teams, end-to-end MLOps, enterprise AI strategy',
    projects  : 'End-to-end AI platforms, model deployment at scale, AI product strategy, enterprise transformation',
    keywords  : ['architecture','machine learning','deep learning','mlops','system design','llm','transformers','azure','model serving','ai strategy','data pipeline','leadership','enterprise ai'],
  },
};

// ══════════════════════════════════════════════════════════════════════════════
//  BUILT-IN ROLE NAMES (protected from edit/delete)
// ══════════════════════════════════════════════════════════════════════════════
const BUILTIN_ROLE_NAMES = ['Full Stack Engineer', 'Platform Engineer', 'AI Engineer', 'AI Architect'];

// ══════════════════════════════════════════════════════════════════════════════
//  FALLBACK ROLE TEMPLATES
// ══════════════════════════════════════════════════════════════════════════════
const FALLBACK_ROLE_TEMPLATES = [
  {
    match     : ['python'],
    skills    : 'Python, Django, Flask, FastAPI, REST API, PostgreSQL, Redis, Docker, Git, Celery',
    experience: 'Backend development with Python frameworks, API design, database integration, async processing',
    projects  : 'REST APIs, web applications, automation tools, data pipelines, microservices',
    keywords  : ['python','django','flask','fastapi','rest','api','sql','postgresql','docker','git','celery','redis'],
  },
  {
    match     : ['java'],
    skills    : 'Java, Spring Boot, Spring MVC, Hibernate, JPA, Maven, REST APIs, Microservices, Docker, Kafka',
    experience: 'Enterprise Java development, Spring ecosystem, microservices architecture, API development',
    projects  : 'Enterprise applications, REST APIs, microservices, messaging systems, e-commerce backends',
    keywords  : ['java','spring','springboot','hibernate','jpa','maven','rest','microservices','kafka','docker','sql','git'],
  },
  {
    match     : ['react'],
    skills    : 'React, JavaScript, TypeScript, Redux, Next.js, HTML5, CSS3, REST APIs, Webpack, Jest',
    experience: 'Frontend development with React, state management, component architecture, responsive design',
    projects  : 'Single page applications, dashboards, e-commerce frontends, component libraries, PWAs',
    keywords  : ['react','javascript','typescript','redux','nextjs','html','css','rest','api','jest','webpack','git'],
  },
  {
    match     : ['angular'],
    skills    : 'Angular, TypeScript, RxJS, NgRx, HTML5, CSS3, REST APIs, Jasmine, Karma, Material UI',
    experience: 'Frontend development with Angular framework, reactive programming, enterprise UI development',
    projects  : 'Enterprise dashboards, SPAs, admin portals, component libraries, progressive web apps',
    keywords  : ['angular','typescript','rxjs','ngrx','html','css','rest','api','material','jasmine','git'],
  },
  {
    match     : ['node'],
    skills    : 'Node.js, Express, TypeScript, REST APIs, GraphQL, MongoDB, PostgreSQL, Redis, Docker, Jest',
    experience: 'Backend API development with Node.js, event-driven architecture, database design, microservices',
    projects  : 'REST APIs, real-time systems, GraphQL APIs, CLI tools, serverless functions, microservices',
    keywords  : ['node','express','javascript','typescript','graphql','mongodb','postgresql','redis','docker','jest','api'],
  },
  {
    match     : ['devops'],
    skills    : 'Kubernetes, Docker, Terraform, Ansible, Jenkins, GitHub Actions, Linux, AWS, Azure, Prometheus, Grafana',
    experience: 'CI/CD pipeline design, infrastructure automation, container orchestration, cloud operations',
    projects  : 'CI/CD pipelines, cloud migrations, IaC setups, monitoring stacks, container platforms',
    keywords  : ['kubernetes','docker','terraform','ansible','jenkins','linux','aws','azure','prometheus','grafana','ci/cd','iac','gitops'],
  },
  {
    match     : ['data scientist', 'data science'],
    skills    : 'Python, R, Machine Learning, Scikit-learn, TensorFlow, PyTorch, Pandas, NumPy, SQL, Tableau',
    experience: 'Statistical analysis, ML model development, data visualization, A/B testing, feature engineering',
    projects  : 'Predictive models, recommendation systems, dashboards, data analysis reports, NLP models',
    keywords  : ['python','machine learning','scikit-learn','tensorflow','pytorch','pandas','numpy','sql','statistics','tableau','jupyter','r'],
  },
  {
    match     : ['data engineer'],
    skills    : 'Python, Spark, Kafka, Airflow, dbt, SQL, Snowflake, Databricks, AWS, GCP, Delta Lake',
    experience: 'Data pipeline development, ETL/ELT processes, data warehouse design, streaming architectures',
    projects  : 'Data lakes, ETL pipelines, streaming systems, data warehouses, BI data models',
    keywords  : ['python','spark','kafka','airflow','dbt','sql','snowflake','databricks','aws','gcp','etl','delta lake'],
  },
  {
    match     : ['mobile', 'ios', 'android', 'flutter', 'react native'],
    skills    : 'React Native, Flutter, Swift, Kotlin, iOS SDK, Android SDK, REST APIs, Firebase, Redux',
    experience: 'Mobile app development, cross-platform frameworks, native iOS/Android development, app store publishing',
    projects  : 'Consumer apps, e-commerce apps, social apps, fintech apps, cross-platform applications',
    keywords  : ['react native','flutter','swift','kotlin','ios','android','firebase','rest','api','redux','git','mobile'],
  },
  {
    match     : ['qa', 'quality', 'test'],
    skills    : 'Selenium, Cypress, Playwright, Jest, PyTest, Postman, JMeter, REST API testing, CI/CD, Docker',
    experience: 'Manual and automated testing, test framework design, API testing, performance testing, QA processes',
    projects  : 'Automation frameworks, regression suites, API test suites, performance benchmarks, BDD frameworks',
    keywords  : ['selenium','cypress','playwright','jest','pytest','postman','jmeter','automation','api testing','ci/cd','docker','bdd'],
  },
  {
    match     : ['security', 'devsecops', 'cybersecurity'],
    skills    : 'OWASP, Penetration Testing, SIEM, IAM, SAST/DAST, Kubernetes Security, DevSecOps, AWS Security, Compliance',
    experience: 'Application security, vulnerability assessment, security automation, compliance frameworks, incident response',
    projects  : 'Security audits, DevSecOps pipelines, threat models, compliance frameworks, SIEM deployments',
    keywords  : ['owasp','penetration testing','siem','iam','sast','dast','devsecops','kubernetes','aws','compliance','gdpr','soc2'],
  },
  {
    match     : ['cloud', 'aws', 'azure', 'gcp'],
    skills    : 'AWS, Azure, GCP, Terraform, Kubernetes, Docker, Serverless, IAM, VPC, CloudFormation, CDK',
    experience: 'Cloud architecture design, infrastructure automation, cloud cost optimization, multi-cloud strategies',
    projects  : 'Cloud migrations, serverless applications, multi-region deployments, cloud-native architectures',
    keywords  : ['aws','azure','gcp','terraform','kubernetes','docker','serverless','iam','vpc','cloudformation','cdk','cloud'],
  },
  {
    match     : ['golang', 'go developer'],
    skills    : 'Go, gRPC, REST APIs, Docker, Kubernetes, PostgreSQL, Redis, Kafka, Microservices, Git',
    experience: 'High-performance backend development in Go, microservices, distributed systems, API design',
    projects  : 'Microservices, CLI tools, gRPC services, REST APIs, distributed systems, performance-critical backends',
    keywords  : ['golang','go','grpc','rest','api','docker','kubernetes','postgresql','redis','kafka','microservices','git'],
  },
  {
    match     : ['blockchain', 'web3', 'solidity'],
    skills    : 'Solidity, Ethereum, Web3.js, Ethers.js, Hardhat, IPFS, Smart Contracts, DeFi, NFT, TypeScript',
    experience: 'Smart contract development, DeFi protocols, NFT platforms, blockchain integration, Web3 frontends',
    projects  : 'DeFi protocols, NFT marketplaces, DAOs, token contracts, blockchain explorers, Web3 dApps',
    keywords  : ['solidity','ethereum','web3','ethers','hardhat','ipfs','smart contracts','defi','nft','typescript','blockchain'],
  },
  {
    match     : ['machine learning', 'ml engineer'],
    skills    : 'Python, PyTorch, TensorFlow, MLflow, Kubeflow, Docker, REST APIs, Feature Engineering, MLOps',
    experience: 'ML model development, training pipelines, model deployment, A/B testing, model monitoring',
    projects  : 'Classification models, recommendation systems, NLP models, computer vision systems, MLOps platforms',
    keywords  : ['python','pytorch','tensorflow','mlflow','kubeflow','docker','mlops','feature engineering','api','scikit-learn','kubeflow'],
  },
  {
    match     : ['product manager', 'product management'],
    skills    : 'Product Roadmapping, Jira, Agile/Scrum, A/B Testing, User Research, Data Analysis, Stakeholder Management',
    experience: 'Product lifecycle management, cross-functional team leadership, go-to-market strategy, backlog prioritization',
    projects  : 'Product launches, feature roadmaps, market research, OKR frameworks, user journey improvements',
    keywords  : ['product','roadmap','jira','agile','scrum','ab testing','user research','analytics','stakeholder','backlog','okr'],
  },
];

function fallbackRoleTemplate(roleName) {
  const lower = roleName.toLowerCase();
  let bestScore = 0;
  let bestTpl   = null;
  for (const tpl of FALLBACK_ROLE_TEMPLATES) {
    const score = tpl.match.reduce((acc, kw) => acc + (lower.includes(kw) ? 1 : 0), 0);
    if (score > bestScore) { bestScore = score; bestTpl = tpl; }
  }
  if (bestTpl) {
    return { skills: bestTpl.skills, experience: bestTpl.experience, projects: bestTpl.projects, keywords: bestTpl.keywords, fromCache: false, fromFallback: true };
  }
  return {
    skills    : `${roleName} core competencies, problem solving, communication, technical documentation, agile methodologies`,
    experience: `Professional experience in ${roleName.toLowerCase()} responsibilities, project delivery, cross-functional collaboration`,
    projects  : `Delivered ${roleName.toLowerCase()} projects, process improvements, technical implementations, stakeholder initiatives`,
    keywords  : roleName.toLowerCase().split(/\s+/).filter(w => w.length > 2).concat(['agile','git','documentation','collaboration']),
    fromCache  : false,
    fromFallback: true,
  };
}

// ══════════════════════════════════════════════════════════════════════════════
//  AI ROLE TEMPLATE GENERATION  [PROTECTED]
// ══════════════════════════════════════════════════════════════════════════════
app.post('/api/generate-role-template', verifyAuth, async (req, res) => {
  const { role } = req.body;
  if (!role || typeof role !== 'string' || role.trim().length < 2) {
    return res.status(400).json({ error: 'role must be a non-empty string of at least 2 characters.' });
  }
  const roleName = role.trim();
  const cacheKey = normalizeRoleName(roleName);
  if (roleTemplateCache.has(cacheKey)) {
    console.log(`⚡ [Role Template Cache HIT] "${roleName}"`);
    return res.json({ ...roleTemplateCache.get(cacheKey), fromCache: true });
  }
  console.log(`\n🧠 Generating AI role template for: "${roleName}"`);
  const prompt = `You are an expert HR consultant and technical recruiter with deep knowledge of the tech industry.

Generate a comprehensive job role profile for the position: "${roleName}"

Return ONLY a raw JSON object — no markdown, no explanation, no extra text.

The JSON must have EXACTLY these fields:
{
  "skills": "comma-separated list of 8-12 specific technical skills, tools, and technologies required for this role",
  "experience": "1-2 sentences describing the type of work experience, domain knowledge, and background expected",
  "projects": "comma-separated list of 6-10 typical project types this role would work on",
  "keywords": ["array", "of", "10-18", "lowercase", "specific", "scoring", "keywords", "for", "resume", "matching"]
}

RULES:
- skills: be specific and technical, include actual tool/framework names not generic words
- experience: focus on what the candidate would have built or done professionally
- projects: realistic project names this role commonly delivers
- keywords: lowercase, 1-3 word phrases only, discriminating terms (not generic like "teamwork"), cover the full skill breadth
- keywords array must have minimum 10 items, maximum 18 items
- All fields are required — do not omit any

Return ONLY the JSON. No markdown fences. No preamble.`;
  try {
    await waitForRateLimit();
    const timeoutPromise = new Promise((_, reject) =>
      setTimeout(() => reject(new Error('OpenAI timeout')), Math.min(GEMINI_TIMEOUT_MS, 15000))
    );
    const openaiCall = openai.chat.completions.create({
      model      : 'gpt-4.1-mini',
      messages   : [{ role: 'user', content: prompt }],
      temperature: 0,
      max_tokens : 1024,
    });
    const result = await Promise.race([openaiCall, timeoutPromise]);
    const raw    = result.choices?.[0]?.message?.content || '';
    if (!raw || raw.trim().length === 0) {
      const fb = fallbackRoleTemplate(roleName);
      roleTemplateCache.set(cacheKey, fb);
      return res.json(fb);
    }
    let cleaned = raw.replace(/```json/gi, '').replace(/```/g, '').trim();
    const firstBrace = cleaned.indexOf('{');
    const lastBrace  = cleaned.lastIndexOf('}');
    if (firstBrace === -1 || lastBrace === -1) throw new Error('No JSON found in OpenAI response');
    cleaned = cleaned.slice(firstBrace, lastBrace + 1);
    let parsed;
    try { parsed = JSON.parse(cleaned); }
    catch (parseErr) {
      const fb = fallbackRoleTemplate(roleName);
      roleTemplateCache.set(cacheKey, fb);
      return res.json(fb);
    }
    if (!parsed.skills || !parsed.experience || !parsed.projects || !Array.isArray(parsed.keywords)) {
      throw new Error('Missing required fields in AI response');
    }
    const cleanKeywords = [...new Set(
      parsed.keywords.map(k => String(k).trim().toLowerCase()).filter(k => k.length >= 2 && k.split(/\s+/).length <= 3)
    )].slice(0, 18);
    if (cleanKeywords.length < 3) {
      const skillKws = parsed.skills.split(',').map(s => s.trim().toLowerCase()).filter(s => s.length >= 2);
      cleanKeywords.push(...skillKws.slice(0, 10 - cleanKeywords.length));
    }
    const template = { skills: String(parsed.skills).trim(), experience: String(parsed.experience).trim(), projects: String(parsed.projects).trim(), keywords: cleanKeywords, fromCache: false, fromFallback: false };
    roleTemplateCache.set(cacheKey, template);
    console.log(`✅ AI role template generated for "${roleName}": ${cleanKeywords.length} keywords`);
    return res.json(template);
  } catch (err) {
    console.log(`⚠️  AI role template generation failed: ${err.message} — using fallback`);
    const fb = fallbackRoleTemplate(roleName);
    roleTemplateCache.set(cacheKey, fb);
    return res.json(fb);
  }
});

// ══════════════════════════════════════════════════════════════════════════════
//  OPENAI SCORING
// ══════════════════════════════════════════════════════════════════════════════
async function scoreResume(resumeText, role, retryCount = 0) {
  let rd = ROLE_DESCRIPTIONS[role];
  if (!rd) {
    try {
      const customRole = await CustomRole.findOne({ name: role });
      if (customRole) {
        rd = {
          skills    : customRole.skills,
          experience: customRole.experience,
          projects  : customRole.projects,
          keywords  : customRole.keywords,
        };
        ROLE_DESCRIPTIONS[role] = rd;
        console.log(`   ↳ Loaded custom role on-demand: "${role}"`);
      }
    } catch (e) { /* non-fatal */ }
  }
  if (!rd) throw new Error(`Unknown role: ${role}`);

  const cacheKey = resumeHash(resumeText, role);
  if (scoreCache.has(cacheKey)) {
    console.log(`⚡ [In-Memory Cache HIT]`);
    return scoreCache.get(cacheKey);
  }
  try {
    const dbCached = await ScoreCache.findOne({ hash: cacheKey });
    if (dbCached) {
      console.log(`⚡ [DB Cache HIT]`);
      scoreCache.set(cacheKey, dbCached.result);
      return dbCached.result;
    }
  } catch (cacheErr) {
    console.log('Cache DB lookup failed (non-fatal):', cacheErr.message);
  }

  const trimmedResume = resumeText.slice(0, 6000);

  const prompt = `
You are an Enterprise HR AI evaluating a resume for the role: ${role}

JOB REQUIREMENTS:
Skills    : ${rd.skills}
Experience: ${rd.experience}
Projects  : ${rd.projects}
Keywords  : ${rd.keywords.join(', ')}

RESUME:
${trimmedResume}

TASK: Score this candidate on 3 layers. Return ONLY raw JSON — no markdown, no text.

LAYER 1 — semanticScore (0-100):
Overall contextual match of candidate background to this role.
0-40=poor 41-60=partial 61-75=good 76-90=strong 91-100=exceptional

LAYER 2 — keywordScore (0-100):
(meaningfully demonstrated JD keywords / total JD keywords) × 100

IMPORTANT for keyword matching: Consider equivalent technologies as matches.
Examples:
- CrewAI, LlamaIndex, AutoGen, Haystack = equivalent to LangChain
- Google Gemini, Anthropic Claude, Mistral, LLaMA, Ollama,genai,hugging face = equivalent to OpenAI
- FAISS, ChromaDB, Pinecone, Qdrant, Weaviate = equivalent to "vector"
- "transformer based" or "transformer" = equivalent to "transformers"
- MLflow, Kubeflow, model deployment/serving = equivalent to MLOps
- HuggingFace / hugging face (either spelling) = HuggingFace

LAYER 3 — 20 dimensions (0-100 each):
0-20=absent 21-40=weak 41-60=average 61-75=good 76-90=strong 91-100=exceptional

roleRelevance: How directly does past work match ${role}?
technicalSkills: Depth of required technical skills
domainKnowledge: Domain understanding beyond just tools
experienceDepth: Years + seniority progression
experienceBreadth: Range across related areas
educationalQual: Degree relevance and quality
certifications: Relevant certs (AWS/Azure/Google etc)
leadershipCap: Team leadership, ownership, mentoring
problemSolving: Complex problem solving evidence
businessImpact: Measurable outcomes (%, $, users, SLA)
communicationInd: Resume clarity, collaboration evidence
stabilityContinu: Job tenure (penalise <1yr repeated stays)
growthTrajectory: Career progression and promotions
culturalFit: Teamwork, collaboration, community signals
innovationLearning: New tech adoption, automation, research
toolPlatform: Specific JD tools demonstrated in work
globalExposure: International or offshore experience
complianceGov: SOX, GDPR, ISO, SOC2, ITIL awareness
deliveryMethod: Agile, Scrum, DevOps, Kanban evidence
resumeQuality: Structure, quantified achievements, grammar

STRICT RULES:
- Junior (1yr) must NOT score semanticScore above 55
- No certifications = certifications below 20
- Repeated <1yr tenures = stabilityContinu below 40
- Business metrics (%, $, users) = businessImpact above 70
- dimensionReasons: for EVERY one of the 20 dimension keys write exactly one sentence (max 12 words) explaining the score
- matchedKeywords: list ALL keywords from the JD keywords list that appear in the resume (no cap — return every match found)
- missingKeywords: list ONLY keywords from the JD keywords list NOT found in the resume (max 10)
- strengths: exactly 3-5 specific, evidence-based bullet points
- weaknesses: exactly 2-4 specific bullet points
- riskFactors: 1-3 items, or empty array [] if none
- Return ONLY JSON below. Nothing else.

IMPORTANT — return fields in EXACTLY this order so nothing is truncated:
{"semanticScore":75,"keywordScore":60,"matchedKeywords":["react","node","typescript"],"missingKeywords":["docker"],"strengths":["Strong React experience","Good API knowledge","3 years relevant experience"],"weaknesses":["No Docker experience","No certifications"],"riskFactors":["Short tenure at last job"],"hiringConfidence":"Medium","interviewRound":"Technical Round 1","yearsOfExperience":3,"summary":"Candidate has solid frontend skills but lacks cloud and DevOps experience needed for this role.","dimensions":{"roleRelevance":70,"technicalSkills":65,"domainKnowledge":60,"experienceDepth":55,"experienceBreadth":50,"educationalQual":60,"certifications":20,"leadershipCap":40,"problemSolving":65,"businessImpact":45,"communicationInd":70,"stabilityContinu":75,"growthTrajectory":60,"culturalFit":65,"innovationLearning":50,"toolPlatform":60,"globalExposure":30,"complianceGov":25,"deliveryMethod":55,"resumeQuality":70},"dimensionReasons":{"roleRelevance":"3 years React matches role directly","technicalSkills":"Knows React and Node but missing Docker","domainKnowledge":"Good web domain knowledge, lacks cloud","experienceDepth":"Mid-level, no senior progression seen","experienceBreadth":"Only frontend, no backend or DevOps","educationalQual":"B.Tech CS — relevant degree","certifications":"No certifications found","leadershipCap":"No team lead experience mentioned","problemSolving":"Mentions debugging and optimization work","businessImpact":"No metrics or business outcomes listed","communicationInd":"Well-structured resume, clear descriptions","stabilityContinu":"2 jobs in 3 years — stable tenure","growthTrajectory":"Promoted once, steady growth","culturalFit":"Open source contributions mentioned","innovationLearning":"Adopted TypeScript recently","toolPlatform":"Uses Webpack and Jest from JD","globalExposure":"No international experience mentioned","complianceGov":"No compliance or governance signals","deliveryMethod":"Agile and Scrum mentioned","resumeQuality":"Clean structure with quantified points"}}
`;

  try {
    await waitForRateLimit();
    const openaiCall = openai.chat.completions.create({
      model      : 'gpt-4.1-mini',
      messages   : [{ role: 'user', content: prompt }],
      temperature: 0,
      max_tokens : 8192,
    });
    const timeout = new Promise((_, reject) =>
      setTimeout(() => reject(new Error(`OpenAI timeout after ${GEMINI_TIMEOUT_MS}ms`)), GEMINI_TIMEOUT_MS)
    );
    const result = await Promise.race([openaiCall, timeout]);
    let raw = '';
    try { raw = result.choices?.[0]?.message?.content || ''; }
    catch (e) { return fallbackScore(resumeText, role); }

    if (!raw || raw.trim().length === 0) {
      if (retryCount < 1) return scoreResume(resumeText, role, retryCount + 1);
      return fallbackScore(resumeText, role);
    }
    console.log(`   OpenAI raw response: ${raw.length} chars`);
    let cleaned = raw.replace(/```json/gi, '').replace(/```/g, '').trim();
    const firstBrace = cleaned.indexOf('{');
    const lastBrace  = cleaned.lastIndexOf('}');
    if (firstBrace === -1 || lastBrace === -1) {
      if (retryCount < 1) return scoreResume(resumeText, role, retryCount + 1);
      return fallbackScore(resumeText, role);
    }
    cleaned = cleaned.slice(firstBrace, lastBrace + 1)
      .replace(/,\s*\}/g, '}').replace(/,\s*\]/g, ']')
      .replace(/[\r\n\t]/g, ' ').replace(/[\x00-\x1F\x7F]/g, '').trim();
    let parsed;
    try { parsed = JSON.parse(cleaned); }
    catch (parseErr) {
      let repaired = null;
      try {
        const lastGoodComma = (() => {
          const re = /,\s*"[^"]+"\s*:/g;
          let lastIndex = -1; let m;
          while ((m = re.exec(cleaned)) !== null) lastIndex = m.index;
          return lastIndex;
        })();
        if (lastGoodComma > 100) {
          repaired = JSON.parse(cleaned.slice(0, lastGoodComma) + '}');
          console.log('⚠️  Recovered partial JSON');
        }
      } catch { /* fall through */ }
      if (repaired) { parsed = repaired; }
      else {
        if (retryCount < 1) return scoreResume(resumeText, role, retryCount + 1);
        return fallbackScore(resumeText, role);
      }
    }
    if (typeof parsed.semanticScore !== 'number' || !parsed.dimensions) {
      if (retryCount < 1) return scoreResume(resumeText, role, retryCount + 1);
      return fallbackScore(resumeText, role);
    }
    const arraysMissing = (
      !Array.isArray(parsed.matchedKeywords) || parsed.matchedKeywords.length === 0 ||
      !Array.isArray(parsed.strengths)       || parsed.strengths.length === 0       ||
      !Array.isArray(parsed.weaknesses)      || parsed.weaknesses.length === 0
    );
    if (arraysMissing && retryCount < 1) return scoreResume(resumeText, role, retryCount + 1);

    parsed.semanticScore = Math.min(100, Math.max(0, Math.round(parsed.semanticScore || 0)));
    parsed.keywordScore  = Math.min(100, Math.max(0, Math.round(parsed.keywordScore  || 0)));
    Object.keys(DIM_WEIGHTS).forEach(dim => {
      parsed.dimensions[dim] = Math.min(100, Math.max(0, Math.round(Number(parsed.dimensions[dim]) || 0)));
    });

    const expYearsFromAI = parseInt(parsed.yearsOfExperience) || 0;
    if (expYearsFromAI <= 1 && parsed.semanticScore > 55) {
      console.log(`⚠️  Anti-hallucination: capping semanticScore ${parsed.semanticScore} → 55 (junior)`);
      parsed.semanticScore = 55;
    }

    const { matched: localMatched, missing: localMissing } = scoreKeywords(resumeText, rd.keywords);
    const aiMatched   = Array.isArray(parsed.matchedKeywords) ? parsed.matchedKeywords : [];
    const mergedMatch = [...new Set([...aiMatched, ...localMatched])];
    const mergedMiss  = localMissing.filter(k => !mergedMatch.includes(k)).slice(0, 10);

    const mergedKwScore = Math.min(100, Math.round((mergedMatch.length / Math.max(rd.keywords.length, 1)) * 100));
    parsed.keywordScore = Math.round((parsed.keywordScore * 0.6) + (mergedKwScore * 0.4));

    const dimensionScore = computeDimensionScore(parsed.dimensions);
    const finalScore     = computeFinalScore(parsed.semanticScore, parsed.keywordScore, dimensionScore);

    console.log(`✅ AI Score: ${finalScore}/100 for ${role}`);
    console.log(`   Semantic=${parsed.semanticScore} | Keyword=${parsed.keywordScore} (merged: ${mergedKwScore}) | Dimension=${dimensionScore}`);
    console.log(`   Matched keywords (${mergedMatch.length}/${rd.keywords.length}): ${mergedMatch.join(', ')}`);

    const scored = {
      totalScore        : finalScore,
      semanticScore     : parsed.semanticScore,
      keywordScore      : parsed.keywordScore,
      dimensionScore,
      dimensions        : parsed.dimensions,
      matchedKeywords   : mergedMatch,
      missingKeywords   : mergedMiss,
      yearsOfExperience : expYearsFromAI,
      strengths         : Array.isArray(parsed.strengths)   ? parsed.strengths   : [],
      weaknesses        : Array.isArray(parsed.weaknesses)  ? parsed.weaknesses  : [],
      riskFactors       : Array.isArray(parsed.riskFactors) ? parsed.riskFactors : [],
      hiringConfidence  : parsed.hiringConfidence  || 'Medium',
      interviewRound    : finalScore >= 70 ? 'Shortlisted' : finalScore >= 50 ? 'Under Review' : 'Rejected',
      summary           : parsed.summary           || '',
      scoredByAI        : true,
      strongPoints      : Array.isArray(parsed.strengths)   ? parsed.strengths   : [],
      missingSkills     : mergedMiss,
      skillsScore       : Math.round((parsed.dimensions.technicalSkills || 0) * 0.30),
      experienceScore   : Math.round((parsed.dimensions.experienceDepth || 0) * 0.30),
      projectsScore     : Math.round((parsed.dimensions.businessImpact  || 0) * 0.25),
      fitmentScore      : Math.round((parsed.dimensions.culturalFit     || 0) * 0.15),
      dimensionReasons  : parsed.dimensionReasons || {},
    };

    scoreCache.set(cacheKey, scored);
    try { await ScoreCache.create({ hash: cacheKey, result: scored, role }); }
    catch (dbErr) { if (dbErr.code !== 11000) console.log('DB cache write failed:', dbErr.message); }
    return scored;

  } catch (err) {
    console.log(`❌ OpenAI scoring failed: ${err.message}`);
    if (retryCount < 1) return scoreResume(resumeText, role, retryCount + 1);
    return fallbackScore(resumeText, role);
  }
}

// ══════════════════════════════════════════════════════════════════════════════
//  ADVANCED FALLBACK SCORER
// ══════════════════════════════════════════════════════════════════════════════
function fallbackScore(text, role) {
  const keywords = ROLE_DESCRIPTIONS[role]?.keywords || [];
  const { matched, missing: missingKeywords, score: kwScore } = scoreKeywords(text, keywords);
  const lower = text.toLowerCase();

  const expMatch = lower.match(/(\d+)\+?\s*years?/);
  const expYears = expMatch ? parseInt(expMatch[1]) : 0;
  const expScore = Math.min(expYears * 10, 80);
  const breadthScore = Math.min(matched.length * 6, 80);

  const hasBachelors = /\b(b\.?tech|b\.?e|b\.?sc|bachelor|undergraduate)\b/i.test(text);
  const hasMasters   = /\b(m\.?tech|m\.?e|m\.?sc|master|mba|post.?grad)\b/i.test(text);
  const hasPhD       = /\b(ph\.?d|doctorate|doctor of)\b/i.test(text);
  const eduScore     = hasPhD ? 90 : hasMasters ? 75 : hasBachelors ? 60 : 30;

  const hasCert      = /\b(certified|certification|aws certified|azure certified|gcp|cka|ckad|pmp|cism|cissp|comptia)\b/i.test(text);
  const certScore    = hasCert ? 70 : 15;

  const hasLeadTitle  = /\b(tech lead|team lead|lead engineer|senior lead|engineering manager|head of|director|architect|principal)\b/i.test(text);
  const hasLeadAction = /\b(led|managed|mentored|coached|supervised|oversaw|guided|coordinated team)\b/i.test(text);
  const leaderScore   = hasLeadTitle ? 75 : hasLeadAction ? 55 : 25;

  const hasProblem   = /\b(solved|debugged|optimized|refactored|designed|architected|built|developed|implemented|resolved|troubleshoot)\b/i.test(text);
  const problemScore = hasProblem ? Math.round(kwScore * 0.85) : Math.round(kwScore * 0.5);

  const hasImpact    = /\b(improved|reduced|increased|saved|delivered|launched|scaled|achieved|generated|cut|boosted|grew)\b/i.test(text);
  const hasMetrics   = /\b(\d+\s*%|\$\d+[km]?|\d+x\s*(faster|improvement)|reduced.*by|increased.*by)\b/i.test(text);
  const impactScore  = hasMetrics ? 70 : hasImpact ? 50 : 25;

  const hasComms     = /\b(stakeholder|presentation|communicated|documented|collaborated|cross.?functional|client.?facing|proposal|report)\b/i.test(text);
  const commsScore   = hasComms ? 65 : 40;

  const companyCount   = (text.match(/\b(pvt|ltd|inc|llc|corp|technologies|solutions|systems|software)\b/gi) || []).length;
  const stabilityScore = expYears > 0 ? Math.min(Math.round((expYears / Math.max(companyCount, 1)) * 15), 80) : 35;

  const hasGrowth    = /\b(promoted|promotion|progression|advanced|senior|principal|grew into|took on|expanded role)\b/i.test(text);
  const growthScore  = hasGrowth ? 70 : expYears >= 3 ? 50 : 35;

  const hasCultureSignals = /\b(teamwork|collaboration|open.?source|volunteer|community|hackathon|culture)\b/i.test(text);
  const culturalScore     = hasCultureSignals ? 65 : 50;

  const hasInnovation   = /\b(open.?source|contributed|hackathon|patent|research|published|blog|speaker|conference|side project|personal project|generative|llm|fine.?tun)\b/i.test(text);
  const innovationScore = hasInnovation ? 65 : Math.round(kwScore * 0.6);

  const toolScore = Math.round(kwScore * 0.8);

  const hasGlobal   = /\b(global|international|remote|offshore|cross.?region|multinational|us client|uk client|europe|apac|onsite)\b/i.test(text);
  const globalScore = hasGlobal ? 65 : 30;

  const hasCompliance   = /\b(gdpr|iso|soc\s*2?|hipaa|pci|sox|compliance|audit|governance|regulation|policy|itil)\b/i.test(text);
  const complianceScore = hasCompliance ? 65 : 20;

  const hasDelivery   = /\b(agile|scrum|kanban|sprint|jira|confluence|waterfall|ci\/cd|devops|shipped|deployed|release)\b/i.test(text);
  const deliveryScore = hasDelivery ? 70 : 25;

  const lineCount    = text.split('\n').filter(l => l.trim().length > 2).length;
  const wordCount    = text.split(/\s+/).length;
  const hasSections  = /\b(experience|education|skills|projects|summary|certifications|achievements)\b/i.test(text);
  const qualityScore = (lineCount > 30 && wordCount > 300 && hasSections) ? 70
                     : (lineCount > 15 && wordCount > 150) ? 55 : 35;

  const rawDims = {
    roleRelevance      : kwScore,
    technicalSkills    : kwScore,
    domainKnowledge    : Math.round((kwScore * 0.7) + (expScore * 0.3)),
    experienceDepth    : expScore,
    experienceBreadth  : breadthScore,
    educationalQual    : eduScore,
    certifications     : certScore,
    leadershipCap      : leaderScore,
    problemSolving     : problemScore,
    businessImpact     : impactScore,
    communicationInd   : commsScore,
    stabilityContinu   : stabilityScore,
    growthTrajectory   : growthScore,
    culturalFit        : culturalScore,
    innovationLearning : innovationScore,
    toolPlatform       : toolScore,
    globalExposure     : globalScore,
    complianceGov      : complianceScore,
    deliveryMethod     : deliveryScore,
    resumeQuality      : qualityScore,
  };

  const dimensionScore = computeDimensionScore(rawDims);
  const semanticScore  = Math.round((kwScore * 0.65) + (Math.min(expScore, 60) * 0.35));
  const totalScore     = computeFinalScore(semanticScore, kwScore, dimensionScore);

  const strengths = [`Matches ${matched.length}/${keywords.length} role keywords`];
  if (expYears > 0)                    strengths.push(`${expYears} year(s) of experience detected`);
  if (hasMasters || hasPhD)            strengths.push('Advanced educational qualification');
  if (hasCert)                         strengths.push('Holds relevant certifications');
  if (hasLeadTitle || hasLeadAction)   strengths.push('Leadership experience present');
  if (hasMetrics)                      strengths.push('Quantified business impact in resume');
  if (hasInnovation)                   strengths.push('Innovation / open-source signals detected');

  const weaknesses = ['Scored using fallback — OpenAI API unavailable'];
  if (missingKeywords.length > 0)      weaknesses.push(`Missing keywords: ${missingKeywords.slice(0, 4).join(', ')}`);
  if (expYears === 0)                  weaknesses.push('Years of experience could not be determined');
  if (!hasCert)                        weaknesses.push('No certifications detected');
  if (!hasLeadTitle && !hasLeadAction) weaknesses.push('No leadership signals found');
  if (!hasMetrics)                     weaknesses.push('No quantified impact metrics found');

  console.log(`⚠️  Fallback score: ${totalScore}/100 (OpenAI unavailable) — advanced heuristic mode`);
  console.log(`   Matched keywords (${matched.length}/${keywords.length}): ${matched.join(', ')}`);

  const fallbackReasons = {
    roleRelevance      : `Matched ${matched.length} of ${keywords.length} role keywords`,
    technicalSkills    : matched.length > 0 ? `Found: ${matched.slice(0,3).join(', ')}` : 'No matching technical keywords found',
    domainKnowledge    : expYears > 0 ? `${expYears} year(s) experience in domain` : 'Experience duration not detected',
    experienceDepth    : expYears > 0 ? `${expYears} year(s) detected from resume` : 'Could not detect years of experience',
    experienceBreadth  : matched.length > 3 ? 'Exposure to multiple relevant areas' : 'Limited breadth of skills detected',
    educationalQual    : hasPhD ? 'PhD qualification detected' : hasMasters ? 'Masters degree detected' : hasBachelors ? 'Bachelors degree detected' : 'No degree detected',
    certifications     : hasCert ? 'Relevant certification detected' : 'No certifications found',
    leadershipCap      : hasLeadTitle ? 'Leadership title found' : hasLeadAction ? 'Leadership action words found' : 'No leadership signals found',
    problemSolving     : hasProblem ? 'Problem solving keywords present' : 'No problem solving evidence found',
    businessImpact     : hasMetrics ? 'Quantified business metrics found' : hasImpact ? 'Impact words present but no metrics' : 'No business impact signals found',
    communicationInd   : hasComms ? 'Communication and collaboration signals found' : 'Limited communication signals',
    stabilityContinu   : expYears > 2 ? 'Reasonable tenure detected' : 'Short or unclear tenure',
    growthTrajectory   : hasGrowth ? 'Career growth signals detected' : 'No clear growth trajectory found',
    culturalFit        : hasCultureSignals ? 'Teamwork and culture signals present' : 'Limited cultural fit signals',
    innovationLearning : hasInnovation ? 'Innovation and learning signals found' : 'No innovation signals detected',
    toolPlatform       : matched.length > 0 ? `Uses: ${matched.slice(0,2).join(', ')}` : 'No specific tools matched',
    globalExposure     : hasGlobal ? 'Global or remote experience mentioned' : 'No global exposure signals',
    complianceGov      : hasCompliance ? 'Compliance awareness signals found' : 'No compliance signals found',
    deliveryMethod     : hasDelivery ? 'Agile or delivery methodology found' : 'No delivery methodology signals',
    resumeQuality      : qualityScore >= 70 ? 'Well structured resume with good content' : qualityScore >= 55 ? 'Adequate resume structure' : 'Resume lacks structure or detail',
  };

  return {
    totalScore,
    semanticScore,
    keywordScore      : kwScore,
    dimensionScore,
    dimensions        : rawDims,
    dimensionReasons  : fallbackReasons,
    matchedKeywords   : matched,
    missingKeywords,
    yearsOfExperience : expYears,
    skillsScore       : Math.round(rawDims.technicalSkills * 0.30),
    experienceScore   : Math.round(rawDims.experienceDepth * 0.30),
    projectsScore     : Math.round(rawDims.businessImpact  * 0.25),
    fitmentScore      : Math.round(rawDims.culturalFit     * 0.15),
    strongPoints      : matched.slice(0, 4).map(k => `Has ${k} experience`),
    missingSkills     : missingKeywords.slice(0, 5),
    strengths,
    weaknesses,
    riskFactors       : [
      'Manual review recommended — AI scoring unavailable',
      ...(expYears === 0 ? ['Experience level unclear'] : []),
      ...(companyCount > expYears && expYears > 0 ? ['Possible frequent job changes'] : []),
    ],
    hiringConfidence  : totalScore >= 70 ? 'Medium' : 'Low',
    interviewRound    : totalScore >= 70 ? 'Shortlisted' : totalScore >= 50 ? 'Under Review' : 'Rejected',
    summary           : `Keyword-based fallback (OpenAI unavailable). Matched ${matched.length}/${keywords.length} required keywords. ${expYears > 0 ? `${expYears} year(s) of experience detected.` : 'Experience duration not detected.'}`,
    scoredByAI        : false,
  };
}

// ══════════════════════════════════════════════════════════════════════════════
//  NAME CORRUPTION DETECTION & EMAIL-DERIVED NAME RECOVERY (Vision OCR only)
// ══════════════════════════════════════════════════════════════════════════════
const INVALID_NAME_HEADERS = [
  'top skills','skills','technical skills','professional summary','summary',
  'profile','resume','curriculum vitae','experience','education','projects',
  'certifications','contact','about me',
];

function isNameCorrupted(name) {
  if (!name || name === 'Candidate') return false;
  const normalized = name.trim().toLowerCase();
  if (INVALID_NAME_HEADERS.includes(normalized)) return true;
  if (/[|•:@#*_=<>\[\]\/\\{}~`^]/.test(name)) return true;
  if (/\d/.test(name)) return true;
  const words     = name.trim().split(/\s+/);
  const capsWords = words.filter(w => w.length > 1 && w === w.toUpperCase() && /[A-Z]/.test(w));
  if (capsWords.length > 2) return true;
  if (words.length === 1 && name.length > 25) return true;
  if (name.length > 60) return true;
  if (!/^[A-Za-z\s.''-]+$/.test(name)) return true;
  return false;
}

function deriveNameFromEmail(email) {
  if (!email || !email.includes('@')) return 'Candidate';
  let local = email.split('@')[0];
  local = local.replace(/\d+/g, '');
  local = local.replace(/[._-]+/g, ' ');
  local = local.replace(/([a-z])([A-Z])/g, '$1 $2');
  local = local.replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2');
  local = local.replace(/\s+/g, ' ').trim();
  const words = local.split(' ').filter(w => w.length >= 2)
    .map(w => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase());
  return words.length > 0 ? words.join(' ') : 'Candidate';
}

// ══════════════════════════════════════════════════════════════════════════════
//  EXTRACT INFO FROM RESUME TEXT
// ══════════════════════════════════════════════════════════════════════════════
function deriveNameFromEmailLocal(email) {
  if (!email) return '';
  const localPart = email.split('@')[0];
  let stripped = localPart.replace(/^\d+/, '').replace(/\d+$/, '');
  if (/[._-]/.test(stripped)) {
    stripped = stripped.replace(/[._-]/g, ' ').replace(/\s+/g, ' ').trim();
  } else {
    const camel = stripped.replace(/([a-z])([A-Z])/g, '$1 $2').trim();
    const words = camel.split(/\s+/);
    if (words.length === 1 && stripped.length > 14) return '';
    stripped = camel;
  }
  const words = stripped.split(/\s+/).filter(w => w.length >= 2);
  if (words.length > 3) return '';
  if (words.length === 0) return '';
  return words.map(w => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase()).join(' ');
}

function toTitleCase(str) {
  return str.toLowerCase().replace(/\b\w/g, c => c.toUpperCase());
}

function splitCamelCaseName(str) {
  if (!str || str.includes(' ')) return str;
  // Only split if it looks like PascalCase (has at least one lowercase after an uppercase)
  if (!/[A-Z][a-z]/.test(str)) return str;
  // Insert space before each uppercase letter that follows a lowercase letter
  // and before sequences like "Aa" preceded by another word's end
  const split = str
    .replace(/([a-z\u00C0-\u017F])([A-Z\u00C0-\u017F])/g, '$1 $2')
    .replace(/([A-Z\u00C0-\u017F]+)([A-Z\u00C0-\u017F][a-z\u00C0-\u017F])/g, '$1 $2');
  return split.trim();
}
function extractInfo(text, usedVision = false) {
  const VALID_DOMAINS = /\.(com|in|org|net|co\.in|io|edu|gov|ai|tech|dev|info|biz|me)$/i;

  const allEmailsRaw = text.match(/[\w.-]+@[\w.-]+\.[a-zA-Z]{2,6}/g) || [];
  const bestRawEmail = allEmailsRaw.find(e => {
    const domain = e.split('@')[1] || '';
    const local  = e.split('@')[0] || '';
    return (VALID_DOMAINS.test(domain) && domain.includes('.') && local.length >= 3 && /[a-zA-Z]/.test(local));
  });

  let cleaned = text
    .replace(/(\d{10,})([a-zA-Z])/g, '$1\n$2')
    .replace(/([\w.-]+@[\w.-]+\.[a-zA-Z]{2,6})([A-Z])/g, '$1\n$2')
    .replace(/(\.com|\.in|\.org|\.net|\.io|\.ai|\.tech|\.dev)(?=[A-Za-z])/g, '$1\n')
    .replace(/\.co(?!m)(?!\.in)(?=[A-Za-z])/g, '.co\n')
    .replace(/(\w)(LinkedIn|GitHub|Twitter|Facebook|Instagram|Portfolio|Behance|Dribbble)/g, '$1\n$2')
    .replace(/(LinkedIn|GitHub|Twitter|Facebook|Instagram|Portfolio|Behance|Dribbble)(\w)/g, '$1\n$2');

  const allEmailsCleaned = cleaned.match(/[\w.-]+@[\w.-]+\.[a-zA-Z]{2,6}/g) || [];
  const bestCleanedEmail = allEmailsCleaned.find(e => {
    const domain = e.split('@')[1] || '';
    const local  = e.split('@')[0] || '';
    return (VALID_DOMAINS.test(domain) && domain.includes('.') && local.length >= 3 && /[a-zA-Z]/.test(local));
  });

  let finalEmail = '';
  if (bestRawEmail && bestCleanedEmail) {
    finalEmail = bestRawEmail.length >= bestCleanedEmail.length ? bestRawEmail : bestCleanedEmail;
  } else {
    finalEmail = bestRawEmail || bestCleanedEmail || '';
  }
  finalEmail = finalEmail.toLowerCase();

  if (finalEmail && bestRawEmail) {
    const domain    = finalEmail.split('@')[1] || '';
    const rawDomain = bestRawEmail.split('@')[1] || '';
    if (/\.co$/.test(domain) && rawDomain.length > domain.length) {
      finalEmail = bestRawEmail.toLowerCase();
    }
  }

  const phoneMatch =
    cleaned.match(/(\+91[\s-]?|91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}/) ||
    cleaned.match(/(\+91[\s-]?|91[\s-]?|0)?[6-9]\d{9}/);

  const emailDerivedName = finalEmail ? deriveNameFromEmailLocal(finalEmail) : '';

  const SKIP_HEADERS = new Set([
    'resume','curriculum vitae','cv','profile','biodata','portfolio',
    'professional summary','summary','objective','career objective',
    'personal statement','about me','introduction','overview',
    'work experience','experience','employment history','employment',
    'education','educational background','academic background','academics',
    'skills','technical skills','key skills','core competencies','competencies',
    'projects','personal projects','academic projects','project details',
    'certifications','certificates','achievements','awards','honours',
    'languages','hobbies','interests','activities','volunteering',
    'references','declaration','contact','contact information',
    'personal details','personal information','details','internship',
    'internships','training','publications','research',
    'extra curricular','extracurricular','professional experience',
    'professional','experience summary','architecture','software architecture',
    'solution architecture','enterprise architecture','system design',
    'system architecture','technical architect','solutions architect',
    'work history','career history','career summary','executive summary',
    'profile summary','candidate profile','functional skills','soft skills',
    'management skills','leadership skills','analytical skills',
    'bachelor','master','doctorate','degree','engineering','commerce',
    'science','information technology','computer science','mechanical',
    'electrical','full stack','frontend','backend','fullstack',
    'developer','engineer','analyst','consultant','manager','director',
    'architect','designer','specialist','coordinator','associate',
    'executive','officer','lead','senior','junior','intern','fresher',
    'trainee','page','page of','confidential','updated','version',
    'declaration','i hereby','date','place','signature',
    'software engineer','data engineer','data scientist','product manager',
    'project manager','business analyst','devops engineer','cloud architect',
    'ml engineer','ai engineer','site reliability','scrum master',
    'technical lead','team lead','solution architect','it consultant',
    'highlights','accomplishments','expertise','qualifications','strengths',
    'areas of expertise','professional profile','digital marketing',
    'human resources','operations','finance','accounting','sales','marketing',
    'certification','independent','databank','director',
  ]);

  const NON_NAME_WORDS = new Set([
    'professional','experience','architecture','summary','overview','details',
    'background','history','profile','objective','statement','introduction',
    'technical','functional','analytical','management','leadership',
    'bachelor','master','engineer','developer','analyst','consultant',
    'manager','director','designer','specialist','coordinator','associate',
    'executive','architect','fresher','trainee','intern','senior','junior',
    'confidential','updated','resume','biodata','portfolio','document',
    'skills','projects','certifications','achievements','languages','contact',
    'personal','academic','career','work','employment','education','science',
    'technology','information','mechanical','electrical','commerce','degree',
    'system','software','solution','enterprise','cloud','data','digital',
    'global','national','regional','india','page','version',
    'bangalore','bengaluru','mumbai','delhi','chennai','hyderabad','pune',
    'ahmedabad','kolkata','noida','gurugram','gurgaon','kochi','jaipur',
    'surat','vadodara','nagpur','indore','bhopal','lucknow','chandigarh',
    'declaration','signature','date','place','hereby','sincerely','regards',
    'seeking','passionate','experienced','motivated','dedicated','results',
    'driven','dynamic','innovative','strategic','proactive','detail',
    'oriented','self','hardworking','diligent','ambitious','creative',
    'gds','hybrid','consulting','solutions','services','technologies',
    'systems','group','limited','ltd','pvt','inc','corp','llp','llc',
    'associates','partners','ventures','holdings','foundation','institute',
    'academy','university','college','school','hospital','clinic',
    'labs','studio','agency','division','department',
    'deloitte','accenture','infosys','wipro','cognizant','capgemini',
    'tcs','hcl','ibm','oracle','microsoft','google','amazon','meta',
    'ey','pwc','kpmg','bain','mckinsey','bcg','ness','mphasis',
    'nexusnow','nexus','now','servicenow','salesforce','sap','adobe',
    'flipkart','swiggy','zomato','razorpay','paytm','freshworks',
    'present','current','previous','former','ex','certified','licensed',
    'registered','accredited','awarded','hr','human','resources',
    'finance','accounting','sales','marketing','operations',
    'analytics','business','independent','databank','certification',
    'introduction','bio','about','address','location','nationality',
    'gender','dob','marital','status','hobbies','interests',
    'references','activities','volunteering','publications',
    'workshops','conferences','coursework','courses','modules','subjects','electives',// tech terms that appear as single title-case lines in PDFs
    'development','compose','docker','kubernetes','linux','python',
    'javascript','typescript','react','angular','vue','node','nodejs',
    'java','golang','swift','kotlin','rust','scala','ruby','php',
    'django','flask','fastapi','spring','express','laravel','rails',
    'postgresql','mysql','mongodb','redis','elasticsearch','kafka',
    'terraform','ansible','jenkins','github','gitlab','bitbucket',
    'aws','gcp','azure','heroku','netlify','vercel','cloudflare',
    'html','css','scss','sass','webpack','vite','babel','eslint',
    'agile','scrum','kanban','waterfall','jira','confluence','notion',
    'figma','sketch','invision','zeplin','photoshop','illustrator',
    'tableau','powerbi','looker','metabase','grafana','kibana',
    'hadoop','spark','airflow','dbt','databricks','snowflake',
    'microservices','serverless','containers','orchestration','pipeline',
    'fullstack','frontend','backend','devops','devsecops','sre',
    'mobile','embedded','firmware','blockchain','cryptocurrency',
    'artificial','intelligence','learning','neural','network',
    'natural','language','processing','computer','vision',
    'bachelor','master','phd','btech','mtech','engineering','commerce',
    'mumbai','delhi','bangalore','bengaluru','hyderabad','chennai',
    'pune','noida','gurugram','gurgaon','kolkata','ahmedabad',
    'india','usa','uk','canada','australia','singapore','remote',
    'present','currently','responsible','developed','implemented',
    'maintained','designed','built','managed','led','created',
    'overview','details','information','background','highlights',
    'accomplishments','expertise','qualifications','snapshot',
    'bio','contact','address','phone','mobile','email','linkedin',
    'github','twitter','portfolio','website','skype','slack',
    'fresher','graduate','undergraduate','postgraduate','alumni',
    'seeking','position','role','opportunity','career','growth',
    'team','member','player','individual','professional','expert',
    'critical','thinking','communication','collaboration','leadership',
    'creativity','innovation','integrity','adaptability','accountability',
    'punctuality','responsibility','reliability','flexibility','initiative',
    'confidence','determination','discipline','empathy','enthusiasm',
    'attitude','aptitude','mindset','ability','capability','competency',
    'potential','awareness','commitment','dedication','efficiency',
    'excellence','execution','impact','influence','insight','judgement',
    'knowledge','motivation','ownership','passion','performance',
    'planning','presence','productivity','quality','reasoning',
    'relationships','resilience','resourcefulness','respect','success',
    'talent','thinking','thoroughness','understanding','values','vision',
  ]);

  const HONORIFICS = /^(mr\.?|mrs\.?|ms\.?|dr\.?|prof\.?|er\.?|sh\.?|sri\.?|shri\.?)\s+/i;

  function isValidName(candidate) {
    if (!candidate || candidate.length < 2 || candidate.length > 40) return false;
    if (!/^[A-Za-z][A-Za-z\s.''-]+$/.test(candidate)) return false;
    const words = candidate.trim().split(/\s+/);
    if (words.length < 1 || words.length > 4) return false;
    if (words.some(w => NON_NAME_WORDS.has(w.toLowerCase()))) return false;
    if (SKIP_HEADERS.has(candidate.trim().toLowerCase())) return false;
   const particles = new Set(['de','van','von','der','le','la','el','al','bin','binti']);
    const looksLikeName = words.every(w =>
      /^[A-Z][a-z]{1,}$/.test(w) ||          // Title Case: "Pushkar"
      /^[A-Z]{1,3}$/.test(w) ||              // Short acronym / initial: "S" or "RK"
      /^[A-Z]{4,}$/.test(w) ||              // ALL CAPS name word: "RAJKUMAR"
      particles.has(w.toLowerCase())
    );
    // If ALL-CAPS multi-word, convert to Title Case before accepting
  
    if (!looksLikeName) return false;
    if (/'\s*s\b/i.test(candidate)) return false;
    if (words.some(w => w.length > 20)) return false;
    return true;
  }

 const lines = cleaned.split('\n').map(l => l.trim()).filter(l => l.length > 2);
  let name = '';

  // ── Scoring-based name extraction (text PDFs) ──────────────────────────────
  // Instead of stopping at the first valid-looking line, we score every
  // candidate in the first 25 lines and pick the highest-confidence one.
  // This prevents role titles, tech keywords, and section headers from
  // winning just because they appear before the real name.

  const NAME_SCORE_BONUS = {
    twoOrMoreWords   : 30,   // "Pushkar Shepla" beats single-word "Development"
    threeWords       : 10,   // middle name / particle adds confidence
    titleCase        : 20,   // Proper Title Case looks like a name
    allCaps          : 5,    // ALL CAPS names are valid but less certain
    matchesEmail     : 40,   // name tokens appear in the email local part
    appearsEarly     : 15,   // found in first 5 lines
    afterHonorific   : 25,   // "Mr. John Smith" pattern is almost certainly a name
    singleWordShort  : -15,  // single word ≤ 8 chars is risky (e.g. "Engineer")
    singleWordLong   : -25,  // single word > 8 chars is very risky (e.g. "Development")
  };

  let bestScore = -Infinity;

  for (let lineIdx = 0; lineIdx < Math.min(lines.length, 25); lineIdx++) {
    let line = lines[lineIdx];
    const words     = line.split(/\s+/).filter(w => w.length > 0);
    const wordCount = words.length;

    // Hard disqualifiers — identical to the original guards
    if (/[\w.-]+@[\w.-]+\.\w+/.test(line)) continue;
    if (/^(http|www\.)/i.test(line)) continue;
    if (/linkedin|github|twitter|facebook|instagram|portfolio|behance/i.test(line)) continue;
    if (/[|•:@#*_=<>\[\]\/\\]/.test(line)) continue;
    if (/\d{5,}/.test(line)) continue;
    if (/[©®™]/.test(line)) continue;
    if (line.length < 2 || line.length > 50) continue;
    if (wordCount < 1 || wordCount > 5) continue;

    // Attempt camelCase split on each word (handles PushkarShepla as a single token)
    const splitLine = words.map(w => splitCamelCaseName(w)).join(' ').replace(/\s+/g, ' ').trim();
    const splitWords = splitLine.split(/\s+/);

    // Try both the original line and the camelCase-split version
    for (const candidate of [...new Set([line, splitLine])]) {
      const stripped = candidate.replace(HONORIFICS, '').trim();
      if (!isValidName(stripped)) continue;

      let score = 0;
      const cWords = stripped.split(/\s+/);

      // Word count bonuses
      if (cWords.length >= 2) score += NAME_SCORE_BONUS.twoOrMoreWords;
      if (cWords.length >= 3) score += NAME_SCORE_BONUS.threeWords;

      // Case bonuses
      const isTitleCase = cWords.every(w => /^[A-Z][a-z]/.test(w));
      const isAllCaps   = cWords.every(w => w === w.toUpperCase() && /[A-Z]/.test(w));
      if (isTitleCase)  score += NAME_SCORE_BONUS.titleCase;
      else if (isAllCaps) score += NAME_SCORE_BONUS.allCaps;

      // Single-word penalties
      if (cWords.length === 1) {
        score += stripped.length <= 8
          ? NAME_SCORE_BONUS.singleWordShort
          : NAME_SCORE_BONUS.singleWordLong;
      }

      // Honorific bonus
      if (HONORIFICS.test(candidate)) score += NAME_SCORE_BONUS.afterHonorific;

      // Position bonus
      if (lineIdx < 5) score += NAME_SCORE_BONUS.appearsEarly;

      // Email correlation bonus — strongest signal
      if (finalEmail) {
        const emailLocal  = (finalEmail.split('@')[0] || '').toLowerCase()
          .replace(/\d+/g, '').replace(/[._-]/g, '');
        const nameTokens  = stripped.toLowerCase().split(/\s+/).filter(w => w.length > 2);
        const emailMatch  = nameTokens.some(tok =>
          emailLocal.includes(tok) ||
          emailLocal.startsWith(tok.slice(0, 4)) ||
          tok.startsWith(emailLocal.slice(0, 4))
        );
        if (emailMatch) score += NAME_SCORE_BONUS.matchesEmail;
      }

      const finalStripped = stripped === stripped.toUpperCase() && stripped.includes(' ')
  ? toTitleCase(stripped)
  : stripped;

if (score > bestScore) {
  bestScore = score;
  name = finalStripped;
}
    }
  }

  if (name && name !== 'Candidate' && name === name.toUpperCase()) {
    name = toTitleCase(name);
  }
  // Split any remaining camelCase token (e.g. if only one line existed in the PDF)
  if (name && !name.includes(' ') && /[A-Z][a-z]/.test(name)) {
    name = splitCamelCaseName(name);
  }

  if (!isValidName(name)) {
    if (emailDerivedName && emailDerivedName.length >= 3) {
      console.log(`   📧 [Name Fallback] "${name || '(none)'}" failed validation — using email-derived: "${emailDerivedName}"`);
      name = emailDerivedName;
    } else {
      name = 'Candidate';
    }
  } else {
    if (emailDerivedName) {
      const emailLocal = (finalEmail.split('@')[0] || '').toLowerCase().replace(/\d+/g, '').replace(/[._-]/g, '');
      const nameWords  = name.toLowerCase().split(/\s+/).filter(w => w.length > 2);
      const nameMatchesEmail = nameWords.some(w => emailLocal.includes(w) || emailLocal.startsWith(w.slice(0, 4)));
      const nameHasUnderscore = /[_-]/.test(name);
      if (nameHasUnderscore && !nameMatchesEmail) {
        console.log(`   ⚠️  [Name Override] "${name}" looks like filename — using email-derived: "${emailDerivedName}"`);
        name = emailDerivedName;
      }
    }
  }

  if (usedVision && isNameCorrupted(name) && finalEmail) {
    const derivedName = deriveNameFromEmail(finalEmail);
    if (derivedName && derivedName !== 'Candidate') {
      console.log(`   🔤 [Vision Name Recovery] OCR name "${name}" corrupted — derived "${derivedName}" from email`);
      name = derivedName;
    }
  }

  if (!name || !isValidName(name)) {
    name = emailDerivedName || 'Candidate';
  }

  name = name.replace(/\s+/g, ' ').trim();

  const allKw = [
    'javascript','python','react','node','java','c#','.net','docker',
    'kubernetes','azure','aws','sql','mongodb','typescript','pytorch',
    'tensorflow','langchain','llm','devops','terraform','linux','fastapi',
    'rag','openai','huggingface','helm','ansible','grafana','prometheus',
    'agile','scrum','rest','api','html','css','git','ci/cd','crewai','gemini',
  ];
  const skills = allKw.filter(s => matchSingleTerm(cleaned, s));

  return {
    name,
    email : finalEmail,
    phone : phoneMatch?.[0]?.replace(/[\s-]/g, '') || '',
    skills,
  };
}

// ══════════════════════════════════════════════════════════════════════════════
//  TEXT EXTRACTION FROM BUFFER
// ══════════════════════════════════════════════════════════════════════════════
async function extractTextFromBuffer(buffer, filename = '') {
  const ext = filename.toLowerCase();

  if (ext.endsWith('.docx') || ext.endsWith('.doc')) {
    let result;
    try { result = await mammoth.extractRawText({ buffer }); }
    catch (err) { throw new Error(`Word document is corrupted or unreadable: ${err.message}`); }
    if (!result.value || result.value.trim().length < 20)
      throw new Error(`Word document appears empty or has no extractable text`);
    console.log(`   📝 Word doc extracted: ${result.value.length} chars`);
    return { text: result.value, usedVision: false };
  }

  let pdfText = '', pdfParseError = null;
  try {
    const pdf = await pdfParse(buffer);
    pdfText = pdf.text || '';
  } catch (err) {
    pdfParseError = err;
    console.log(`   ⚠️  [PDF] pdf-parse threw an error: ${err.message}`);
  }

  if (pdfText.trim().length >= VISION_MIN_TEXT_CHARS) {
    console.log(`   📄 PDF text-layer extracted: ${pdfText.length} chars`);
    return { text: pdfText, usedVision: false };
  }

  if (pdfParseError) {
    console.log(`   🖼️  [Vision] PDF parse failed — attempting full Vision OCR for "${filename}"`);
  } else {
    console.log(
      `   🖼️  [Vision] PDF text-layer yielded only ${pdfText.trim().length} chars ` +
      `(< ${VISION_MIN_TEXT_CHARS}) — scanned PDF, attempting full Vision OCR for "${filename}"`
    );
  }

  try {
    const visionText = await extractScannedPDFWithVision(buffer, filename);
    if (!visionText || visionText.trim().length < 20)
      throw new Error('Vision extraction returned insufficient text');
    return { text: visionText, usedVision: true };
  } catch (visionErr) {
    console.log(`   ❌ [Vision] Vision extraction failed for "${filename}": ${visionErr.message}`);
    if (pdfText && pdfText.trim().length > 0) {
      console.log(`   ⚠️  [Vision] Using minimal pdf-parse text as last resort`);
      return { text: pdfText, usedVision: false };
    }
    if (pdfParseError)
      throw new Error(`PDF is corrupted or password-protected and Vision OCR also failed: ${visionErr.message}`);
    throw new Error(`PDF appears to contain only images. Vision OCR also failed: ${visionErr.message}.`);
  }
}

// ══════════════════════════════════════════════════════════════════════════════
//  EMAIL TEMPLATES
// ══════════════════════════════════════════════════════════════════════════════
function acceptedEmailHTML(candidate, examLink) {
  return `
<!DOCTYPE html><html><head><meta charset="UTF-8">
<style>
  body{font-family:Arial,sans-serif;background:#f4f6f9;margin:0;padding:0}
  .wrap{max-width:600px;margin:32px auto;background:#fff;border-radius:12px;overflow:hidden;box-shadow:0 4px 24px rgba(0,0,0,0.08)}
  .header{background:linear-gradient(135deg,#0d0d1a,#1a1a3e);padding:36px 40px;text-align:center}
  .header h1{color:#00e5ff;font-size:26px;margin:0 0 6px}
  .header p{color:#aaa;font-size:14px;margin:0}
  .body{padding:36px 40px}
  .body h2{color:#111;font-size:20px;margin:0 0 16px}
  .body p{color:#444;font-size:15px;line-height:1.8;margin:0 0 16px}
  .cta{display:block;margin:28px 0;padding:16px 32px;background:linear-gradient(135deg,#4f46e5,#7c3aed);color:#fff!important;text-decoration:none;border-radius:8px;font-size:16px;font-weight:bold;text-align:center}
  .note{background:#fffbea;border-left:4px solid #f59e0b;border-radius:0 8px 8px 0;padding:14px 18px;font-size:13px;color:#78350f;margin:20px 0}
  .footer{background:#f8f9ff;padding:24px 40px;text-align:center;font-size:12px;color:#999;border-top:1px solid #eee}
  .divider{border:none;border-top:1px solid #eee;margin:24px 0}
</style></head><body>
<div class="wrap">
  <div class="header">
    <h1>Assessment Invitation</h1>
    <p>Next Steps — ${COMPANY_NAME}</p>
  </div>
  <div class="body">
    <h2>Dear ${candidate.name},</h2>
    <p>Thank you for showing interest in the opportunity with ${COMPANY_NAME} and for taking the time to apply.</p>
    <p>We are currently reviewing your profile, and based on your experience, we would like to invite you to proceed with the <strong>assessment process</strong> for the role of <strong>${candidate.role}</strong>.</p>
    ${examLink ? `<a class="cta" href="${examLink}">🚀 Start Your Assessment</a>` : ''}
    <div class="note">⏳ <strong>Important:</strong> This assessment link is valid for one-time use only.</div>
    <p>We appreciate your interest in being part of ${COMPANY_NAME}.</p>
    <hr class="divider">
    <p style="margin-top:8px">Thanks &amp; Regards,<br><strong>${FROM_NAME}</strong><br>${COMPANY_NAME}</p>
  </div>
  <div class="footer">${COMPANY_NAME} · Automated notification from our recruitment system</div>
</div></body></html>`;
}

function rejectedEmailHTML(candidate) {
  return `
<!DOCTYPE html><html><head><meta charset="UTF-8">
<style>
  body{font-family:Arial,sans-serif;background:#f4f6f9;margin:0;padding:0}
  .wrap{max-width:600px;margin:32px auto;background:#fff;border-radius:12px;overflow:hidden;box-shadow:0 4px 24px rgba(0,0,0,0.08)}
  .header{background:linear-gradient(135deg,#1a1a2e,#2d2d4e);padding:36px 40px;text-align:center}
  .header h1{color:#e2e8f0;font-size:24px;margin:0 0 6px}
  .header p{color:#94a3b8;font-size:14px;margin:0}
  .body{padding:36px 40px}
  .body h2{color:#111;font-size:20px;margin:0 0 16px}
  .body p{color:#444;font-size:15px;line-height:1.8;margin:0 0 16px}
  .divider{border:none;border-top:1px solid #eee;margin:24px 0}
  .footer{background:#f8f9ff;padding:24px 40px;text-align:center;font-size:12px;color:#999;border-top:1px solid #eee}
</style></head><body>
<div class="wrap">
  <div class="header">
    <h1>Regarding Your Application</h1>
    <p>${COMPANY_NAME} Recruitment Team</p>
  </div>
  <div class="body">
    <h2>Dear ${candidate.name},</h2>
    <p>Thank you for taking the time to speak with us regarding the <strong>${candidate.role}</strong> opportunity at ${COMPANY_NAME}.</p>
    <p>While we are moving ahead with profiles more closely aligned with current requirements, we were impressed with your skills and would be happy to stay connected for future opportunities.</p>
    <p>We wish you continued success in your career.</p>
    <hr class="divider">
    <p style="margin-top:8px">Warm Regards,<br><strong>${FROM_NAME}</strong><br>${COMPANY_NAME}</p>
  </div>
  <div class="footer">${COMPANY_NAME} · Automated notification from our recruitment system</div>
</div></body></html>`;
}

async function sendShortlistEmail(candidate, examLink) {
  await mailer.sendMail({
    from    : `"${FROM_NAME}" <${FROM_ADDRESS}>`,
    to      : candidate.email,
    subject : `Assessment Invitation – Next Steps | ${candidate.role} at ${COMPANY_NAME}`,
    html    : acceptedEmailHTML(candidate, examLink),
  });
}

async function sendRejectionEmail(candidate) {
  await mailer.sendMail({
    from    : `"${FROM_NAME}" <${FROM_ADDRESS}>`,
    to      : candidate.email,
    subject : `Regarding Your Application at ${COMPANY_NAME}`,
    html    : rejectedEmailHTML(candidate),
  });
}

// ══════════════════════════════════════════════════════════════════════════════
//  MULTER — disk storage so resume files persist for viewing
// ══════════════════════════════════════════════════════════════════════════════
const uploadsDir = path.join(__dirname, 'uploads');
if (!fs.existsSync(uploadsDir)) fs.mkdirSync(uploadsDir, { recursive: true });

const diskStorage = multer.diskStorage({
  destination: (req, file, cb) => cb(null, uploadsDir),
  filename: (req, file, cb) => {
    const unique = Date.now() + '-' + crypto.randomBytes(4).toString('hex');
    const ext    = path.extname(file.originalname);
    cb(null, unique + ext);
  },
});

const upload = multer({
  storage: diskStorage,
  limits: { fileSize: 50 * 1024 * 1024 },
  fileFilter: (req, file, cb) => {
    const allowed    = ['application/pdf','application/vnd.openxmlformats-officedocument.wordprocessingml.document','application/msword'];
    const allowedExt = /\.(pdf|docx|doc)$/i.test(file.originalname);
    if (allowed.includes(file.mimetype) || allowedExt) cb(null, true);
    else cb(new Error(`Unsupported file type: ${file.originalname}`), false);
  },
});

const uploadZip = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 200 * 1024 * 1024 },
  fileFilter: (req, file, cb) => {
    const allowedMimes = ['application/zip','application/x-zip-compressed','application/octet-stream','multipart/x-zip'];
    const allowedExt   = /\.zip$/i.test(file.originalname);
    if (allowedMimes.includes(file.mimetype) || allowedExt) cb(null, true);
    else cb(new Error(`Expected a ZIP file, got: ${file.originalname}`), false);
  },
});

// ══════════════════════════════════════════════════════════════════════════════
//  CORE RESUME PROCESSING FUNCTION
// ══════════════════════════════════════════════════════════════════════════════
async function processOneResume(buffer, role, dynamicThreshold, source = 'upload', filename = '', forceRescore = false, sessionId = null, resumeFilePath = null) {
  const _subProg = (step, stage) => {
    if (!sessionId) return;
    const s = uploadSessions.get(sessionId);
    if (!s) return;
    const fileIndex   = Math.max(0, (s.current || 1) - 1);
    const totalFiles  = s.total || 1;
    const basePercent = (fileIndex / totalFiles) * 100;
    const stepPercent = (step / 5) * (100 / totalFiles);
    const computed    = Math.min(99, Math.round(basePercent + stepPercent));
    const current     = s.currentPercent || 0;
    if (computed <= current) return;
    updateSession(sessionId, {
      currentPercent : computed,
      currentStage   : stage,
      currentFile    : filename,
    });
  };

  _subProg(1, 'Extracting Resume');
  let text, usedVision;
  try {
    ({ text, usedVision } = await extractTextFromBuffer(buffer, filename));
  } catch (extractErr) {
    throw Object.assign(new Error(extractErr.message), { type: 'EXTRACT_ERROR', fileName: filename });
  }

  _subProg(2, 'Parsing Candidate Info');
  const info = extractInfo(text, usedVision);
  const hash = resumeHash(text, role);

  let existing = null;
  try {
    existing = await Candidate.findOne({ resumeHash: hash });
    if (!existing && info.email) existing = await Candidate.findOne({ email: info.email, role });
    if (!existing && info.name !== 'Candidate') existing = await Candidate.findOne({ name: info.name, role });
  } catch (dbErr) { throw Object.assign(new Error(`Database lookup failed: ${dbErr.message}`), { type: 'DB_ERROR', fileName: filename }); }

  if (existing) {
    if (!forceRescore) {
      console.log(`⏭️  Duplicate: ${info.name} (${filename}) — already scored: ${existing.score}/100`);
      return {
        skipped: true, duplicate: true, fileName: filename,
        message: `Resume already uploaded for this role (score: ${existing.score}/100)`,
        name: existing.name, email: existing.email, score: existing.score, status: existing.status,
        resumeFile: existing.resumeFile || null,
        recommendation: existing.recommendation || (existing.status === 'shortlisted' ? 'ACCEPT' : 'REJECT'),
        semanticScore: existing.semanticScore, keywordScore: existing.keywordScore,
        dimensionScore: existing.dimensionScore, dimensions: existing.dimensions,
        hiringConfidence: existing.hiringConfidence, interviewRound: existing.interviewRound,
        matchedKeywords: existing.matchedKeywords, missingKeywords: existing.missingKeywords,
        strengths: existing.strengths, weaknesses: existing.weaknesses,
        riskFactors: existing.riskFactors, scoreSummary: existing.scoreSummary, scoredByAI: existing.scoredByAI,
      };
    }
    const newStatus = existing.score >= dynamicThreshold ? 'shortlisted' : 'rejected';
    const oldStatus = existing.status;
    let examToken = existing.examToken;
    if (newStatus === 'shortlisted' && !examToken) examToken = crypto.randomBytes(32).toString('hex');
    if (newStatus === 'rejected') examToken = null;
    existing.status = newStatus;
    existing.recommendation = newStatus === 'shortlisted' ? 'ACCEPT' : 'REJECT';
    existing.examToken = examToken;
    if (resumeFilePath) existing.resumeFile = resumeFilePath;
    try { await existing.save(); }
    catch (saveErr) { throw Object.assign(new Error(`Failed to save candidate: ${saveErr.message}`), { type: 'DB_ERROR', fileName: filename }); }
    console.log(`🔄 Re-evaluated ${existing.name}: score=${existing.score} | ${oldStatus} → ${newStatus}`);
    return {
      skipped: false, rescored: true, name: existing.name, email: existing.email, score: existing.score,
      status: newStatus, recommendation: newStatus === 'shortlisted' ? 'ACCEPT' : 'REJECT',
      resumeFile: existing.resumeFile || null,
      hiringConfidence: existing.hiringConfidence, interviewRound: existing.interviewRound,
      semanticScore: existing.semanticScore, keywordScore: existing.keywordScore,
      dimensionScore: existing.dimensionScore, dimensions: existing.dimensions,
      matchedKeywords: existing.matchedKeywords, missingKeywords: existing.missingKeywords,
      strengths: existing.strengths, weaknesses: existing.weaknesses,
      riskFactors: existing.riskFactors, scoreSummary: existing.scoreSummary, scoredByAI: existing.scoredByAI,
    };
  }

  _subProg(3, 'AI Evaluating');
  let scored;
  try { scored = await scoreResume(text, role); }
  catch (scoreErr) { throw Object.assign(new Error(`AI scoring failed: ${scoreErr.message}`), { type: 'SCORE_ERROR', fileName: filename }); }

  _subProg(4, 'Matching Keywords');
  const finalScore = scored.totalScore;
  const status     = finalScore >= dynamicThreshold ? 'shortlisted' : 'rejected';
  const examToken  = status === 'shortlisted' ? crypto.randomBytes(32).toString('hex') : null;

  _subProg(5, 'Saving Candidate');

  try {
    await Candidate.create({
      ...info, role, score: finalScore, status, examToken, source, resumeHash: hash,
      resumeFile       : resumeFilePath,
      semanticScore    : scored.semanticScore,
      keywordScore     : scored.keywordScore,
      dimensionScore   : scored.dimensionScore,
      dimensions       : scored.dimensions,
      matchedKeywords  : scored.matchedKeywords,
      missingKeywords  : scored.missingKeywords,
      strengths        : scored.strengths,
      weaknesses       : scored.weaknesses,
      riskFactors      : scored.riskFactors,
      hiringConfidence : scored.hiringConfidence,
      interviewRound   : scored.interviewRound,
      recommendation   : status === 'shortlisted' ? 'ACCEPT' : 'REJECT',
      scoreSummary     : scored.summary,
      yearsOfExperience: scored.yearsOfExperience,
      scoredByAI       : scored.scoredByAI,
      skillsScore      : scored.skillsScore,
      experienceScore  : scored.experienceScore,
      projectsScore    : scored.projectsScore,
      fitmentScore     : scored.fitmentScore,
      strongPoints     : scored.strongPoints,
      missingSkills    : scored.missingSkills,
      dimensionReasons : scored.dimensionReasons,
    });
  } catch (createErr) {
    if (createErr.code !== 11000) throw Object.assign(new Error(`Failed to save candidate to database: ${createErr.message}`), { type: 'DB_ERROR', fileName: filename });
    console.log(`⚠️  Race condition duplicate key for ${info.name} — continuing`);
  }

  console.log(`${status === 'shortlisted' ? '✅' : '❌'} ${info.name} → ${status} (${finalScore}/100)`);
  return {
    skipped: false, rescored: false, name: info.name, email: info.email, score: finalScore, status,
    resumeFile       : resumeFilePath,
    semanticScore    : scored.semanticScore,
    keywordScore     : scored.keywordScore,
    dimensionScore   : scored.dimensionScore,
    dimensions       : scored.dimensions,
    hiringConfidence : scored.hiringConfidence,
    interviewRound   : scored.interviewRound,
    recommendation   : status === 'shortlisted' ? 'ACCEPT' : 'REJECT',
    matchedKeywords  : scored.matchedKeywords,
    missingKeywords  : scored.missingKeywords,
    strengths        : scored.strengths,
    weaknesses       : scored.weaknesses,
    riskFactors      : scored.riskFactors,
    scoreSummary     : scored.summary,
    scoredByAI       : scored.scoredByAI,
    dimensionReasons : scored.dimensionReasons || {},
  };
}

// ══════════════════════════════════════════════════════════════════════════════
//  PROTECTED ROUTES
// ══════════════════════════════════════════════════════════════════════════════

app.get('/api/progress/:sessionId', verifyAuth, (req, res) => {
  const session = uploadSessions.get(req.params.sessionId);
  if (!session) return res.status(404).json({ error: 'Session not found' });
  res.json(session);
});

app.post('/api/upload-resumes', verifyAuth, upload.array('resumes'), async (req, res) => {
  const { role, threshold, forceRescore, sessionId } = req.body;
  const dynamicThreshold = Number(threshold) || 60;
  const shouldForce      = forceRescore === 'true' || forceRescore === true;
  if (!ROLE_DESCRIPTIONS[role]) return res.status(400).json({ error: `Invalid role: ${role}` });
  if (!req.files || req.files.length === 0) return res.status(400).json({ error: 'No files received' });
  const sid = sessionId || crypto.randomBytes(8).toString('hex');
  createSession_upload(sid, req.files.length);
  const results = { sessionId: sid, total: 0, shortlisted: 0, rejected: 0, skipped: 0, duplicates: 0, rescored: 0, errors: 0, aiScored: 0, fallbackScored: 0, candidates: [], duplicateCards: [], errorCards: [] };
  for (let i = 0; i < req.files.length; i++) {
    const file = req.files[i];
    updateSession(sid, { current: i + 1, fileName: file.originalname, status: `Scoring resume ${i + 1} of ${req.files.length}: ${file.originalname}`, done: false });
    try {
      const fileBuffer = fs.readFileSync(file.path);
      const filePath   = `/uploads/${path.basename(file.path)}`;
      const result     = await processOneResume(fileBuffer, role, dynamicThreshold, 'upload', file.originalname, shouldForce, sid, filePath);
      if (result.duplicate) { results.duplicates++; results.skipped++; results.duplicateCards.push({ ...result, fileName: file.originalname }); continue; }
      if (result.skipped) { results.skipped++; continue; }
      if (result.rescored) results.rescored++;
      if (result.status === 'shortlisted') results.shortlisted++; else results.rejected++;
      if (result.scoredByAI) results.aiScored++; else results.fallbackScored++;
      results.candidates.push(result); results.total++;
    } catch (err) {
      results.errors++;
      results.errorCards.push({ fileName: file.originalname, error: err.message, type: err.type || 'UNKNOWN_ERROR' });
      pushSessionError(sid, file.originalname, err.message);
    }
  }
  updateSession(sid, { current: req.files.length, fileName: '', status: `✅ Done — ${results.total} scored, ${results.duplicates} duplicates, ${results.errors} errors`, done: true, currentPercent: 100, currentStage: 'Complete', currentFile: '' });
  scheduleSessionCleanup(sid);
  res.json(results);
});

app.post('/api/upload-zip', verifyAuth, uploadZip.single('zipfile'), async (req, res) => {
  const { role, threshold, forceRescore, sessionId } = req.body;
  const dynamicThreshold = Number(threshold) || 60;
  const shouldForce      = forceRescore === 'true' || forceRescore === true;
  if (!req.file || req.file.size === 0) return res.status(400).json({ error: 'ZIP file is empty or was not received.' });
  if (!ROLE_DESCRIPTIONS[role]) return res.status(400).json({ error: `Invalid role: ${role}` });
  let entries;
  try {
    const zip = new AdmZip(req.file.buffer);
    entries = zip.getEntries().filter(e => { const name = e.entryName.toLowerCase(); return !e.isDirectory && (name.endsWith('.pdf') || name.endsWith('.docx') || name.endsWith('.doc')); });
  } catch (zipErr) { return res.status(400).json({ error: `ZIP file could not be opened: ${zipErr.message}` }); }
  const sid = sessionId || crypto.randomBytes(8).toString('hex');
  createSession_upload(sid, entries.length);
  const results = { sessionId: sid, total: 0, shortlisted: 0, rejected: 0, skipped: 0, duplicates: 0, rescored: 0, errors: 0, aiScored: 0, fallbackScored: 0, candidates: [], duplicateCards: [], errorCards: [] };
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i];
    updateSession(sid, { current: i + 1, fileName: entry.entryName, status: `Scoring resume ${i + 1} of ${entries.length}: ${entry.entryName}`, done: false });
    try {
      const entryBuffer = entry.getData();
      const unique      = Date.now() + '-' + crypto.randomBytes(4).toString('hex');
      const ext         = path.extname(entry.entryName) || '.pdf';
      const savedName   = unique + ext;
      const savedPath   = path.join(uploadsDir, savedName);
      fs.writeFileSync(savedPath, entryBuffer);
      const filePath = `/uploads/${savedName}`;
      const result   = await processOneResume(entryBuffer, role, dynamicThreshold, 'linkedin-zip', entry.entryName, shouldForce, sid, filePath);
      if (result.duplicate) { results.duplicates++; results.skipped++; results.duplicateCards.push({ ...result, fileName: entry.entryName }); continue; }
      if (result.skipped) { results.skipped++; continue; }
      if (result.rescored) results.rescored++;
      if (result.status === 'shortlisted') results.shortlisted++; else results.rejected++;
      if (result.scoredByAI) results.aiScored++; else results.fallbackScored++;
      results.candidates.push(result); results.total++;
    } catch (err) {
      results.errors++;
      results.errorCards.push({ fileName: entry.entryName, error: err.message, type: err.type || 'UNKNOWN_ERROR' });
      pushSessionError(sid, entry.entryName, err.message);
    }
  }
  updateSession(sid, { current: entries.length, fileName: '', status: `✅ Done — ${results.total} scored, ${results.duplicates} duplicates, ${results.errors} errors`, done: true, currentPercent: 100, currentStage: 'Complete', currentFile: '' });
  scheduleSessionCleanup(sid);
  res.json(results);
});

app.get('/api/candidates', verifyAuth, async (req, res) => {
  try {
    const filter = {};
    if (req.query.role)       filter.role             = req.query.role;
    if (req.query.status)     filter.status           = req.query.status;
    if (req.query.confidence) filter.hiringConfidence = req.query.confidence;
    const candidates = await Candidate.find(filter).sort({ score: -1 });
    res.json(candidates);
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.post('/api/reapply-threshold', verifyAuth, async (req, res) => {
  const { role, threshold } = req.body;
  const t = Number(threshold);
  if (!role || isNaN(t)) return res.status(400).json({ error: 'role and threshold are required' });
  try {
    const candidates = await Candidate.find({ role }).sort({ score: -1 });
    const updated = candidates.map(c => {
      const status = c.score >= t ? 'shortlisted' : 'rejected';
      return {
        name: c.name, email: c.email, score: c.score, status,
        recommendation: status === 'shortlisted' ? 'ACCEPT' : 'REJECT',
        resumeFile: c.resumeFile || null,
        semanticScore: c.semanticScore, keywordScore: c.keywordScore,
        dimensionScore: c.dimensionScore, hiringConfidence: c.hiringConfidence,
        matchedKeywords: c.matchedKeywords, missingKeywords: c.missingSkills,
        strengths: c.strengths, weaknesses: c.weaknesses, riskFactors: c.riskFactors,
        interviewRound: c.interviewRound, scoreSummary: c.scoreSummary, dimensions: c.dimensions,
        shortlistEmailSent: c.shortlistEmailSent, rejectionEmailSent: c.rejectionEmailSent,
      };
    });
    const shortlisted = updated.filter(c => c.status === 'shortlisted').length;
    res.json({ total: updated.length, shortlisted, rejected: updated.length - shortlisted, candidates: updated });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.post('/api/send-emails', verifyAuth, async (req, res) => {
  const { candidates, role } = req.body;
  if (!candidates || !Array.isArray(candidates) || candidates.length === 0) return res.status(400).json({ error: 'candidates array is required' });
  if (!process.env.SMTP_USER && !process.env.EMAIL_USER) return res.status(503).json({ error: 'SMTP not configured.' });
  const results = [];
  for (const c of candidates) {
    if (!c.email || !c.email.includes('@')) { results.push({ email: c.email || '—', name: c.name, status: c.status, sent: false, error: 'Invalid email address' }); continue; }
    const isAccepted = c.recommendation === 'ACCEPT' || c.status === 'shortlisted';
    try {
      let examLink = null;
      if (isAccepted) {
        const dbCandidate = await Candidate.findOne({ email: c.email, role: c.role || role });
        if (dbCandidate?.examToken) examLink = `${process.env.FRONTEND_URL || 'http://localhost:3000'}/exam.html?token=${dbCandidate.examToken}`;
      }
      if (isAccepted) {
        await mailer.sendMail({ from: `"${FROM_NAME}" <${FROM_ADDRESS}>`, to: c.email, subject: `🎉 Congratulations! You've been shortlisted for ${c.role || role} at ${COMPANY_NAME}`, html: acceptedEmailHTML({ ...c, role: c.role || role }, examLink) });
        await Candidate.updateOne({ email: c.email, role: c.role || role }, { $set: { shortlistEmailSent: true, shortlistEmailSentAt: new Date() } });
      } else {
        await mailer.sendMail({ from: `"${FROM_NAME}" <${FROM_ADDRESS}>`, to: c.email, subject: `Your application update — ${c.role || role} at ${COMPANY_NAME}`, html: rejectedEmailHTML({ ...c, role: c.role || role }) });
        await Candidate.updateOne({ email: c.email, role: c.role || role }, { $set: { rejectionEmailSent: true, rejectionEmailSentAt: new Date() } });
      }
      results.push({ email: c.email, name: c.name, status: c.status, sent: true });
    } catch (err) { results.push({ email: c.email, name: c.name, status: c.status, sent: false, error: err.message }); }
  }
  res.json({ sent: results.filter(r => r.sent).length, failed: results.filter(r => !r.sent).length, total: results.length, results });
});

app.post('/api/send-rejection-emails', verifyAuth, async (req, res) => {
  const { role } = req.body;
  if (!role) return res.status(400).json({ error: 'role is required' });
  if (!process.env.SMTP_USER && !process.env.EMAIL_USER) return res.status(503).json({ error: 'SMTP not configured.' });
  try {
    const pending = await Candidate.find({ role, status: 'rejected', shortlistEmailSent: { $ne: true }, rejectionEmailSent: { $ne: true } });
    const results = [];
    for (const candidate of pending) {
      if (!candidate.email || !candidate.email.includes('@')) { results.push({ name: candidate.name, email: candidate.email || '—', sent: false, error: 'Invalid email' }); continue; }
      try {
        await sendRejectionEmail(candidate);
        await Candidate.updateOne({ _id: candidate._id }, { $set: { rejectionEmailSent: true, rejectionEmailSentAt: new Date() } });
        results.push({ name: candidate.name, email: candidate.email, sent: true });
      } catch (err) { results.push({ name: candidate.name, email: candidate.email, sent: false, error: err.message }); }
    }
    res.json({ sent: results.filter(r => r.sent).length, failed: results.length - results.filter(r => r.sent).length, total: results.length, results });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.get('/api/send-rejection-emails/preview', verifyAuth, async (req, res) => {
  const { role } = req.query;
  if (!role) return res.status(400).json({ error: 'role is required' });
  try {
    const pending = await Candidate.find({ role, status: 'rejected', shortlistEmailSent: { $ne: true }, rejectionEmailSent: { $ne: true } }).select('name email score');
    const skipped = await Candidate.countDocuments({ role, status: 'rejected', shortlistEmailSent: true });
    res.json({ pendingCount: pending.length, skippedCount: skipped, message: `${pending.length} rejection emails ready to send.`, pending });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.post('/api/resend-email', verifyAuth, async (req, res) => {
  const { email, role, type } = req.body;
  if (!email || !role || !type) return res.status(400).json({ error: 'email, role, and type are required' });
  try {
    const candidate = await Candidate.findOne({ email, role });
    if (!candidate) return res.status(404).json({ error: 'Candidate not found' });
    if (type === 'shortlist') {
      if (!candidate.examToken) return res.status(400).json({ error: 'No exam token' });
      await sendShortlistEmail(candidate, `${process.env.FRONTEND_URL || 'http://localhost:3000'}/exam.html?token=${candidate.examToken}`);
      await Candidate.updateOne({ _id: candidate._id }, { $set: { shortlistEmailSent: true, shortlistEmailSentAt: new Date() } });
      res.json({ ok: true, message: `Shortlist email resent to ${email}` });
    } else if (type === 'rejection') {
      await sendRejectionEmail(candidate);
      await Candidate.updateOne({ _id: candidate._id }, { $set: { rejectionEmailSent: true, rejectionEmailSentAt: new Date() } });
      res.json({ ok: true, message: `Rejection email resent to ${email}` });
    } else { res.status(400).json({ error: 'type must be shortlist or rejection' }); }
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.get('/api/exam/:token', verifyAuth, async (req, res) => {
  try {
    const { token } = req.params;
    if (token === 'demo') return res.json({ candidateId: 'demo', name: 'Demo Candidate', role: 'Full Stack Engineer' });
    const candidate = await Candidate.findOne({ examToken: token });
    if (!candidate)              return res.status(404).json({ error: 'Invalid or expired exam link' });
    if (candidate.examCompleted) return res.status(403).json({ error: 'Exam already completed' });
    res.json({ candidateId: candidate._id, name: candidate.name, role: candidate.role });
  } catch (err) { res.status(500).json({ error: 'Server error. Try again.' }); }
});

app.post('/api/exam/:token/submit', verifyAuth, async (req, res) => {
  try {
    const { token } = req.params;
    if (token === 'demo') return res.json({ totalScore: 75, passed: true });
    const candidate = await Candidate.findOne({ examToken: token });
    if (!candidate)              return res.status(404).json({ error: 'Invalid token' });
    if (candidate.examCompleted) return res.status(403).json({ error: 'Already submitted' });
    const { mcqScore, codingScore, proctorLog, warnings } = req.body;
    const totalScore = Math.min(100, Math.round((mcqScore * 0.4) + (codingScore * 0.6)));
    const passed     = totalScore >= 65;
    candidate.examCompleted = true; candidate.examScore = totalScore; candidate.examPassed = passed;
    candidate.warnings = warnings || 0; candidate.proctorLog = proctorLog || [];
    await candidate.save();
    try {
      if (passed) {
        await mailer.sendMail({ from: `"${FROM_NAME}" <${FROM_ADDRESS}>`, to: candidate.email, subject: `🎉 You Passed — ${candidate.role} Assessment | ${COMPANY_NAME}`, html: `<div style="font-family:Arial,sans-serif;padding:20px"><h2>🎉 Congratulations ${candidate.name}!</h2><p>You scored <strong>${totalScore}%</strong> on the <strong>${candidate.role}</strong> assessment.</p></div>` });
      } else {
        await mailer.sendMail({ from: `"${FROM_NAME}" <${FROM_ADDRESS}>`, to: candidate.email, subject: `Assessment Result — ${candidate.role} | ${COMPANY_NAME}`, html: `<div style="font-family:Arial,sans-serif;padding:20px"><h2>Assessment Complete</h2><p>Dear ${candidate.name},</p><p>You scored <strong>${totalScore}%</strong> — the passing threshold is 65%.</p></div>` });
      }
    } catch (mailErr) { console.log(`⚠️  Result email error (non-fatal): ${mailErr.message}`); }
    res.json({ totalScore, passed });
  } catch (err) { res.status(500).json({ error: `Submit failed: ${err.message}` }); }
});

app.post('/api/exam/:token/violation', verifyAuth, async (req, res) => {
  try {
    const candidate = await Candidate.findOne({ examToken: req.params.token });
    if (!candidate) return res.status(404).json({ error: 'Not found' });
    candidate.proctorLog = [...(candidate.proctorLog || []), { ...req.body, timestamp: new Date().toISOString() }];
    candidate.warnings   = (candidate.warnings || 0) + 1;
    await candidate.save();
    res.json({ ok: true, totalWarnings: candidate.warnings });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.post('/api/exam/:token/disqualify', verifyAuth, async (req, res) => {
  try {
    const candidate = await Candidate.findOne({ examToken: req.params.token });
    if (!candidate) return res.status(404).json({ error: 'Not found' });
    candidate.examCompleted = true; candidate.examPassed = false; candidate.examScore = 0;
    candidate.warnings = req.body.violations || 3; candidate.proctorLog = req.body.log || []; candidate.status = 'disqualified';
    await candidate.save();
    try { await mailer.sendMail({ from: `"${FROM_NAME}" <${FROM_ADDRESS}>`, to: candidate.email, subject: `Assessment Terminated — ${candidate.role} | ${COMPANY_NAME}`, html: `<div style="font-family:Arial,sans-serif;padding:20px"><h2 style="color:#ff4d6d">Assessment Terminated</h2><p>Dear ${candidate.name},</p><p>Your assessment has been terminated due to <strong>${req.body.violations || 3} proctoring violations</strong>.</p></div>` }); }
    catch (mailErr) { console.log(`⚠️  Disqualify email error (non-fatal): ${mailErr.message}`); }
    res.json({ ok: true });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.get('/api/dashboard', verifyAuth, async (req, res) => {
  try {
    const [total, shortlisted, rejected, examDone, examPassed, disqualified,
           highConf, medConf, lowConf, aiScored, fallbackScored, rejectionPending] = await Promise.all([
      Candidate.countDocuments(), Candidate.countDocuments({ status: 'shortlisted' }),
      Candidate.countDocuments({ status: 'rejected' }), Candidate.countDocuments({ examCompleted: true }),
      Candidate.countDocuments({ examPassed: true }), Candidate.countDocuments({ status: 'disqualified' }),
      Candidate.countDocuments({ hiringConfidence: 'High' }), Candidate.countDocuments({ hiringConfidence: 'Medium' }),
      Candidate.countDocuments({ hiringConfidence: 'Low' }), Candidate.countDocuments({ scoredByAI: true }),
      Candidate.countDocuments({ scoredByAI: false }),
      Candidate.countDocuments({ status: 'rejected', shortlistEmailSent: { $ne: true }, rejectionEmailSent: { $ne: true } }),
    ]);
    const byRole   = await Candidate.aggregate([{ $group: { _id: '$role', count: { $sum: 1 }, avgScore: { $avg: '$score' } } }, { $sort: { count: -1 } }]);
    const bySource = await Candidate.aggregate([{ $group: { _id: '$source', count: { $sum: 1 } } }]);
    res.json({ total, shortlisted, rejected, examDone, examPassed, disqualified, rejectionEmailsPending: rejectionPending, confidence: { high: highConf, medium: medConf, low: lowConf }, scoringMethod: { aiScored, fallbackScored }, byRole, bySource });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.get('/api/cache-stats', verifyAuth, async (req, res) => {
  try {
    const dbCount = await ScoreCache.countDocuments();
    res.json({ inMemoryEntries: scoreCache.size, dbEntries: dbCount, roleTemplateCacheEntries: roleTemplateCache.size, message: 'Resumes in cache always return identical scores on re-upload — no OpenAI call made.' });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.get('/api/roles', verifyAuth, async (req, res) => {
  try {
    const builtIn      = Object.entries(ROLE_DESCRIPTIONS).map(([name, rd]) => ({ name, skills: rd.skills, experience: rd.experience, projects: rd.projects, keywords: rd.keywords, isCustom: false }));
    const custom       = await CustomRole.find({}).sort({ createdAt: -1 });
    const customMapped = custom.map(r => ({ name: r.name, skills: r.skills, experience: r.experience, projects: r.projects, keywords: r.keywords, isCustom: true, createdAt: r.createdAt }));
    const customNames  = new Set(customMapped.map(r => r.name));
    res.json({ roles: [...builtIn.filter(r => !customNames.has(r.name)), ...customMapped] });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.post('/api/roles', verifyAuth, async (req, res) => {
  let { name, skills, experience, projects, keywords } = req.body;
  if (!name || typeof name !== 'string' || name.trim().length < 2) return res.status(400).json({ error: 'Role name must be at least 2 characters.' });
  name = name.trim();
  if (!skills     || typeof skills     !== 'string' || skills.trim().length     < 3) return res.status(400).json({ error: 'Skills description is required.' });
  if (!experience || typeof experience !== 'string' || experience.trim().length < 3) return res.status(400).json({ error: 'Experience description is required.' });
  if (!projects   || typeof projects   !== 'string' || projects.trim().length   < 3) return res.status(400).json({ error: 'Projects description is required.' });
  const rawKws        = Array.isArray(keywords) ? keywords : (typeof keywords === 'string' ? keywords.split(',') : []);
  const normalizedKws = [...new Set(rawKws.map(k => k.trim().toLowerCase()).filter(k => k.length >= 2 && k.split(/\s+/).length <= 3))];
  if (normalizedKws.length < 3) return res.status(400).json({ error: 'Please provide at least 3 valid keywords.' });
  if (Object.keys(ROLE_DESCRIPTIONS).some(r => r.toLowerCase() === name.toLowerCase())) return res.status(409).json({ error: `A built-in role named "${name}" already exists.` });
  let existsCustom;
  try { existsCustom = await CustomRole.findOne({ name: { $regex: new RegExp(`^${name}$`, 'i') } }); }
  catch (err) { return res.status(500).json({ error: err.message }); }
  if (existsCustom) return res.status(409).json({ error: `A custom role named "${name}" already exists.` });
  try { await CustomRole.create({ name, skills: skills.trim(), experience: experience.trim(), projects: projects.trim(), keywords: normalizedKws }); }
  catch (err) {
    if (err.code === 11000) return res.status(409).json({ error: `Role "${name}" already exists.` });
    return res.status(500).json({ error: err.message });
  }
  ROLE_DESCRIPTIONS[name] = { skills: skills.trim(), experience: experience.trim(), projects: projects.trim(), keywords: normalizedKws };
  console.log(`✅ Custom role created: "${name}" | ${normalizedKws.length} keywords`);
  res.status(201).json({ ok: true, message: `Role "${name}" created successfully with ${normalizedKws.length} keywords.`, role: { name, skills: skills.trim(), experience: experience.trim(), projects: projects.trim(), keywords: normalizedKws, isCustom: true } });
});

// ══════════════════════════════════════════════════════════════════════════════
//  EDIT CUSTOM ROLE  [Feature 4]
//
//  PUT /api/roles/:name
//  • Protected (verifyAuth)
//  • Built-in roles are blocked (403)
//  • Validates all fields with the same rules as POST /api/roles
//  • Duplicate name check excludes the role currently being edited
//  • Updates MongoDB document in-place (findOneAndUpdate)
//  • Refreshes in-memory ROLE_DESCRIPTIONS cache atomically
//  • Invalidates roleTemplateCache entry for the old name
//  • Returns the full updated role object
// ══════════════════════════════════════════════════════════════════════════════
app.put('/api/roles/:name', verifyAuth, async (req, res) => {
  const originalName = decodeURIComponent(req.params.name).trim();

  if (BUILTIN_ROLE_NAMES.some(r => r.toLowerCase() === originalName.toLowerCase())) {
    return res.status(403).json({ error: `Built-in role "${originalName}" cannot be edited.` });
  }

  let { name, skills, experience, projects, keywords } = req.body;

  if (!name || typeof name !== 'string' || name.trim().length < 2)
    return res.status(400).json({ error: 'Role name must be at least 2 characters.' });
  name = name.trim();

  if (!skills     || typeof skills     !== 'string' || skills.trim().length     < 3)
    return res.status(400).json({ error: 'Skills description is required.' });
  if (!experience || typeof experience !== 'string' || experience.trim().length < 3)
    return res.status(400).json({ error: 'Experience description is required.' });
  if (!projects   || typeof projects   !== 'string' || projects.trim().length   < 3)
    return res.status(400).json({ error: 'Projects description is required.' });

  const rawKws        = Array.isArray(keywords) ? keywords : (typeof keywords === 'string' ? keywords.split(',') : []);
  const normalizedKws = [...new Set(
    rawKws.map(k => k.trim().toLowerCase()).filter(k => k.length >= 2 && k.split(/\s+/).length <= 3)
  )];
  if (normalizedKws.length < 3)
    return res.status(400).json({ error: 'Please provide at least 3 valid keywords.' });

  const nameChanged = name.toLowerCase() !== originalName.toLowerCase();
  if (nameChanged) {
    if (BUILTIN_ROLE_NAMES.some(r => r.toLowerCase() === name.toLowerCase()))
      return res.status(409).json({ error: `A built-in role named "${name}" already exists.` });

    let clash;
    try {
      clash = await CustomRole.findOne({
        name        : { $regex: new RegExp(`^${name}$`, 'i') },
        _id         : { $ne: (await CustomRole.findOne({ name: { $regex: new RegExp(`^${originalName}$`, 'i') } }))?._id },
      });
    } catch (err) { return res.status(500).json({ error: err.message }); }
    if (clash) return res.status(409).json({ error: `A custom role named "${name}" already exists.` });
  }

  let updatedDoc;
  try {
    updatedDoc = await CustomRole.findOneAndUpdate(
      { name: { $regex: new RegExp(`^${originalName}$`, 'i') } },
      { $set: { name, skills: skills.trim(), experience: experience.trim(), projects: projects.trim(), keywords: normalizedKws } },
      { new: true }
    );
  } catch (err) { return res.status(500).json({ error: err.message }); }

  if (!updatedDoc)
    return res.status(404).json({ error: `Custom role "${originalName}" not found.` });

  if (nameChanged && ROLE_DESCRIPTIONS[originalName]) {
    delete ROLE_DESCRIPTIONS[originalName];
  }
  ROLE_DESCRIPTIONS[name] = {
    skills    : skills.trim(),
    experience: experience.trim(),
    projects  : projects.trim(),
    keywords  : normalizedKws,
  };

  roleTemplateCache.delete(normalizeRoleName(originalName));
  if (nameChanged) roleTemplateCache.delete(normalizeRoleName(name));

  console.log(`✏️  Custom role updated: "${originalName}"${nameChanged ? ` → "${name}"` : ''} | ${normalizedKws.length} keywords`);

  return res.json({
    ok      : true,
    message : `Role "${name}" updated successfully.`,
    role    : {
      name,
      skills      : skills.trim(),
      experience  : experience.trim(),
      projects    : projects.trim(),
      keywords    : normalizedKws,
      isCustom    : true,
      createdAt   : updatedDoc.createdAt,
    },
  });
});

app.delete('/api/roles/:name', verifyAuth, async (req, res) => {
  const name = decodeURIComponent(req.params.name);
  if (['Full Stack Engineer','Platform Engineer','AI Engineer','AI Architect'].includes(name))
    return res.status(403).json({ error: 'Built-in roles cannot be deleted.' });
  try {
    const deleted = await CustomRole.findOneAndDelete({ name: { $regex: new RegExp(`^${name}$`, 'i') } });
    if (!deleted) return res.status(404).json({ error: `Custom role "${name}" not found.` });
    delete ROLE_DESCRIPTIONS[name];
    console.log(`🗑️  Custom role deleted: "${name}"`);
    res.json({ ok: true, message: `Role "${name}" deleted.` });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

// ══════════════════════════════════════════════════════════════════════════════
//  VIEW SCORE — GET /api/candidates/:id/score                [Feature 5 — NEW]
//
//  Returns all stored scoring fields for a single candidate by MongoDB _id.
//  Read-only — no re-scoring, no AI calls, no side effects whatsoever.
//  Used by the "View Score" button added in dashboard.html.
//
//  Response fields mirror every score-related column stored on Candidate:
//    • score, semanticScore, keywordScore, dimensionScore
//    • dimensions (all 20 raw dimension values)
//    • dimensionReasons (one-sentence explanation per dimension)
//    • matchedKeywords, missingKeywords
//    • strengths, weaknesses, riskFactors
//    • hiringConfidence, interviewRound, recommendation
//    • scoreSummary (AI narrative summary)
//    • yearsOfExperience, scoredByAI
//    • skillsScore, experienceScore, projectsScore, fitmentScore
//    • strongPoints, missingSkills
//    • resumeFile, appliedAt (for context display)
// ══════════════════════════════════════════════════════════════════════════════
app.get('/api/candidates/:id/score', verifyAuth, async (req, res) => {
  try {
    const candidate = await Candidate.findById(req.params.id).lean();
    if (!candidate) return res.status(404).json({ error: 'Candidate not found.' });

    return res.json({
      _id               : candidate._id,
      name              : candidate.name,
      email             : candidate.email,
      role              : candidate.role,
      score             : candidate.score,
      status            : candidate.status,
      recommendation    : candidate.recommendation,
      semanticScore     : candidate.semanticScore,
      keywordScore      : candidate.keywordScore,
      dimensionScore    : candidate.dimensionScore,
      dimensions        : candidate.dimensions        || {},
      dimensionReasons  : candidate.dimensionReasons  || {},
      matchedKeywords   : candidate.matchedKeywords   || [],
      missingKeywords   : candidate.missingKeywords   || [],
      strengths         : candidate.strengths         || [],
      weaknesses        : candidate.weaknesses        || [],
      riskFactors       : candidate.riskFactors       || [],
      hiringConfidence  : candidate.hiringConfidence,
      interviewRound    : candidate.interviewRound,
      scoreSummary      : candidate.scoreSummary,
      yearsOfExperience : candidate.yearsOfExperience,
      scoredByAI        : candidate.scoredByAI,
      skillsScore       : candidate.skillsScore,
      experienceScore   : candidate.experienceScore,
      projectsScore     : candidate.projectsScore,
      fitmentScore      : candidate.fitmentScore,
      strongPoints      : candidate.strongPoints      || [],
      missingSkills     : candidate.missingSkills     || [],
      resumeFile        : candidate.resumeFile        || null,
      appliedAt         : candidate.appliedAt,
    });
  } catch (err) {
    if (err.name === 'CastError') return res.status(400).json({ error: 'Invalid candidate ID format.' });
    return res.status(500).json({ error: err.message });
  }
});

// ══════════════════════════════════════════════════════════════════════════════
//  START SERVER
// ══════════════════════════════════════════════════════════════════════════════
const PORT = process.env.PORT || 5000;
app.listen(PORT, () => {
  console.log(`\n✅ HR Recruitment Server v3.9 + Vision OCR — port ${PORT}`);
  console.log(`   Company : ${COMPANY_NAME}`);
  console.log(`   From    : ${FROM_ADDRESS}`);
  console.log(`   HR Email: ${HR_EMAIL}`);
  console.log(`\n🔐 Auth: ${Object.keys(HARDCODED_USERS).length} hardcoded user(s) — in-memory sessions (8h TTL)`);
  console.log(`\n📁 Feature 1 (View Resume):`);
  console.log(`   Uploads dir  : ${uploadsDir}`);
  console.log(`   Static served: GET /uploads/<filename>`);
  console.log(`   Schema field : resumeFile: String`);
  console.log(`\n📊 Feature 2 (Circular Progress): handled in dashboard.html — no backend changes`);
  console.log(`\n🔍 Feature 3 (Vision OCR):`);
  console.log(`   Max pages     : ${VISION_MAX_PAGES}`);
  console.log(`   Min text chars: ${VISION_MIN_TEXT_CHARS}`);
  console.log(`   Page scale    : ${VISION_PAGE_SCALE}× (3× = high resolution)`);
  console.log(`   JPEG quality  : ${VISION_JPEG_QUALITY} (1.0 = lossless)`);
  console.log(`   Page timeout  : ${VISION_PAGE_TIMEOUT_MS}ms`);
  console.log(`   OCR detail    : high`);
  console.log(`   Max tokens/pg : 16384`);
  console.log(`\n✏️  Feature 4 (Edit Custom Role):`);
  console.log(`   PUT /api/roles/:name — update custom role in-place`);
  console.log(`   Built-in roles protected (403)`);
  console.log(`   Updates MongoDB + in-memory ROLE_DESCRIPTIONS + roleTemplateCache`);
  console.log(`\n📊 Feature 5 (View Score):`);
  console.log(`   GET /api/candidates/:id/score — returns stored score data`);
  console.log(`   Read-only: no AI calls, no re-scoring, no side effects`);
  console.log(`   Used by View Score button in dashboard.html`);
  console.log(`\n📄 Supported resume formats:`);
  console.log(`   ✅ DOC / DOCX  — mammoth text extraction`);
  console.log(`   ✅ Text PDF    — pdf-parse text extraction`);
  console.log(`   ✅ Scanned PDF — OpenAI Vision OCR (all pages, max quality)`);
  console.log(`\n📡 Routes:`);
  console.log(`   POST   /api/login  (public)`);
  console.log(`   POST   /api/logout (public)`);
  console.log(`   GET    /api/health (public)`);
  console.log(`   POST   /api/generate-role-template`);
  console.log(`   GET    /api/progress/:sessionId`);
  console.log(`   POST   /api/upload-resumes`);
  console.log(`   POST   /api/upload-zip`);
  console.log(`   POST   /api/reapply-threshold`);
  console.log(`   POST   /api/send-emails`);
  console.log(`   POST   /api/send-rejection-emails`);
  console.log(`   GET    /api/send-rejection-emails/preview`);
  console.log(`   POST   /api/resend-email`);
  console.log(`   GET    /api/candidates`);
  console.log(`   GET    /api/candidates/:id/score  ← NEW (Feature 5)`);
  console.log(`   GET    /api/exam/:token`);
  console.log(`   POST   /api/exam/:token/submit`);
  console.log(`   POST   /api/exam/:token/violation`);
  console.log(`   POST   /api/exam/:token/disqualify`);
  console.log(`   GET    /api/dashboard`);
  console.log(`   GET    /api/cache-stats`);
  console.log(`   GET    /api/roles`);
  console.log(`   POST   /api/roles`);
  console.log(`   PUT    /api/roles/:name`);
  console.log(`   DELETE /api/roles/:name\n`);
});