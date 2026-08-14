import { Router, Request, Response } from 'express';
import axios from 'axios';
import multer from 'multer';
import FormData from 'form-data';
import { checkRateLimit } from '../middleware/ratelimiter';
import jwt from 'jsonwebtoken';
import { TJwtPayload } from '../types';
import { queryHfSpace } from '../services/hfSpaceService';

const router = Router();
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 50 * 1024 * 1024 } });

// ── Auth helper ──────────────────────────────────────────────────────────────
const optionalAuth = (req: Request, res: Response, next: any) => {
  if (req.headers.authorization?.startsWith('Bearer')) {
    try {
      const token   = req.headers.authorization.split(' ')[1];
      const decoded = jwt.verify(token, process.env.JWT_SECRET || 'fallback_secret') as TJwtPayload;
      req.user = { id: decoded.id };
    } catch {
      console.warn('⚠️ Optional Auth: Token provided but invalid.');
    }
  }
  next();
};

// ── Sightengine helpers (Fallback engine) ──────────────────────────────────
const SE_ENDPOINT = 'https://api.sightengine.com/1.0/check.json';

async function seCheckImage(fileBuffer: Buffer, filename: string): Promise<{ label: string; conf: number }> {
  const form = new FormData();
  form.append('media',      fileBuffer, { filename, contentType: 'image/jpeg' });
  form.append('models',     'genai,deepfake');
  form.append('api_user',   process.env.SIGHTENGINE_API_USER   || '');
  form.append('api_secret', process.env.SIGHTENGINE_API_SECRET || '');

  const { data } = await axios.post(SE_ENDPOINT, form, {
    headers: form.getHeaders(),
    timeout: 30000,
  });

  if (data.status !== 'success') return { label: 'Error', conf: 0 };

  const genaiScore    = data.type?.ai_generated   ?? 0;
  const deepfakeScore = (data.faces as any[])?.reduce((m: number, f: any) => Math.max(m, f.deepfake ?? 0), 0) ?? 0;
  const final         = Math.max(genaiScore, deepfakeScore);
  const label         = final > 0.5 ? 'Synthetic' : 'Authentic';
  const conf          = label === 'Synthetic' ? final * 100 : (1 - final) * 100;
  return { label, conf };
}

async function seCheckAudio(fileBuffer: Buffer, filename: string): Promise<{ label: string; conf: number }> {
  const form = new FormData();
  form.append('media',      fileBuffer, { filename, contentType: 'audio/mpeg' });
  form.append('models',     'ai-speech');
  form.append('api_user',   process.env.SIGHTENGINE_API_USER   || '');
  form.append('api_secret', process.env.SIGHTENGINE_API_SECRET || '');

  const { data } = await axios.post(SE_ENDPOINT, form, {
    headers: form.getHeaders(),
    timeout: 120000,
  });

  if (data.status !== 'success') return { label: 'Error', conf: 0 };

  const prob  = data['ai-speech']?.prob ?? 0;
  const label = prob > 0.5 ? 'Synthetic' : 'Authentic';
  const conf  = label === 'Synthetic' ? prob * 100 : (1 - prob) * 100;
  return { label, conf };
}

function textHeuristic(text: string): { label: string; conf: number } {
  const AI_PHRASES = [
    /\bin conclusion\b/, /\bfurthermore\b/, /\bmoreover\b/,
    /\bit is worth noting\b/, /\bit is important to note\b/,
    /\bas an ai\b/, /\bi am an ai\b/, /\bas a language model\b/,
    /\bdelve\b/, /\bnavigate\b/, /\bharnessing\b/, /\bpivotal\b/,
    /\blandscape\b/, /\btailored\b/, /\bin summary\b/, /\bevident\b/,
  ];
  const t    = text.toLowerCase();
  const hits = AI_PHRASES.filter(p => p.test(t)).length;
  const sents = text.split(/[.!?]/).map(s => s.trim()).filter(Boolean);
  const avgLen = sents.reduce((a, s) => a + s.split(' ').length, 0) / Math.max(sents.length, 1);

  let score = Math.min(hits * 0.07, 0.42);
  if (avgLen > 22)                          score += 0.15;
  if (sents.length > 3 && avgLen > 15)     score += 0.10;

  score = Math.min(score, 0.97);
  const label = score > 0.38 ? 'AI-Generated' : 'Human-Written';
  const conf  = label === 'AI-Generated' ? Math.round(score * 100) : Math.round((1 - score) * 100);
  return { label, conf };
}

// ── ROUTE 1: POST /api/detection/request-upload ──────────────────────────────
router.post('/request-upload', optionalAuth, checkRateLimit, async (
  _req: Request, res: Response
): Promise<any> => {
  return res.json({ success: true, message: 'Direct upload mode active.' });
});


// ── ROUTE 2: POST /predict-council (main AI detection, multipart) ─────────────
router.post('/predict-council', optionalAuth, checkRateLimit, upload.single('file'), async (
  req: Request, res: Response
): Promise<any> => {
  const start = Date.now();
  try {
    const mode    = (req.body?.detectionMode || '').toLowerCase() as string;
    const fileObj = req.file;

    if (!fileObj) {
      return res.status(400).json({ success: false, message: 'No file uploaded.' });
    }

    const mime   = fileObj.mimetype || '';
    const buffer = fileObj.buffer;
    const fname  = fileObj.originalname || 'upload';

    let status: 'Authentic' | 'Manipulated' = 'Authentic';
    let confidenceScore = 60;
    let rationale = 'TruthLens AI Core (HuggingFace ZeroGPU)';
    let isSynthetic = false;
    let breakdown: Record<string, any> = {};

    let detectedMode: 'image' | 'video' | 'audio' | 'text' = 'image';
    if (mode === 'text' || mime.startsWith('text/')) {
      detectedMode = 'text';
    } else if (mode === 'audio' || mime.startsWith('audio/')) {
      detectedMode = 'audio';
    } else if (mode === 'video' || mime.startsWith('video/')) {
      detectedMode = 'video';
    } else {
      detectedMode = 'image';
    }

    // 1. Primary Engine: Query Hugging Face Space ML Models
    try {
      console.log(`🤖 [PREDICT-COUNCIL] Routing ${detectedMode} scan to Hugging Face Space...`);
      const textContent = detectedMode === 'text' ? buffer.toString('utf-8') : undefined;
      const hfResult = await queryHfSpace(detectedMode, {
        buffer: detectedMode !== 'text' ? buffer : undefined,
        filename: fname,
        text: textContent,
      });

      status = hfResult.status;
      confidenceScore = hfResult.confidenceScore;
      isSynthetic = hfResult.isSynthetic;
      breakdown = hfResult.breakdown;
      rationale = `TruthLens ML Core (${hfResult.rawLabel})`;

    } catch (hfErr: any) {
      console.warn('⚠️ [PREDICT-COUNCIL] HF Space primary engine failed, falling back:', hfErr.message);
      
      // 2. Fallback Engine: Sightengine / Heuristics
      const seUser   = process.env.SIGHTENGINE_API_USER   || '';
      const seSecret = process.env.SIGHTENGINE_API_SECRET || '';
      const seAvail  = !!(seUser && seSecret);

      if (detectedMode === 'text') {
        const text = buffer.toString('utf-8');
        const { label, conf } = textHeuristic(text);
        isSynthetic     = label === 'AI-Generated';
        confidenceScore = conf;
        status          = isSynthetic ? 'Manipulated' : 'Authentic';
        rationale       = 'AI Text Heuristic Analysis (Fallback)';
      } else if (detectedMode === 'audio' && seAvail) {
        const { label, conf } = await seCheckAudio(buffer, fname);
        if (label !== 'Error') {
          isSynthetic     = label === 'Synthetic';
          confidenceScore = Math.round(conf);
          status          = isSynthetic ? 'Manipulated' : 'Authentic';
          rationale       = 'Sightengine AI-Speech Analysis (Fallback)';
        }
      } else if (seAvail) {
        const { label, conf } = await seCheckImage(buffer, fname);
        if (label !== 'Error') {
          isSynthetic     = label === 'Synthetic';
          confidenceScore = Math.round(conf);
          status          = isSynthetic ? 'Manipulated' : 'Authentic';
          rationale       = 'Sightengine AI Vision Analysis (Fallback)';
        }
      }
    }

    const duration = ((Date.now() - start) / 1000).toFixed(2);
    console.log(`✅ [PREDICT-COUNCIL] ${status} (${confidenceScore}%) in ${duration}s`);

    return res.json({
      is_synthetic:      isSynthetic,
      status,
      confidence_score:  confidenceScore,
      rationale,
      analysis_duration: parseFloat(duration),
      breakdown,
    });

  } catch (err: any) {
    console.error('🔴 [PREDICT-COUNCIL] Error:', err.message);
    return res.status(500).json({
      success: false,
      message: 'AI analysis failed. Please try again.',
    });
  }
});


// ── ROUTE 3: POST /api/detection/analyze (JSON-body gateway) ─────────────────
router.post('/analyze', optionalAuth, checkRateLimit, async (
  req: Request<{}, {}, AnalyzeRequestBody>,
  res: Response
): Promise<any> => {
  try {
    const { fileUrl, fileName, detectionMode, url } = req.body;

    if (!fileName || !detectionMode || (!fileUrl && !url)) {
      return res.status(400).json({
        success: false,
        message: 'Missing data payload (fileUrl/url, fileName, detectionMode)',
      });
    }

    const targetUrl = fileUrl || url!;
    const mode = detectionMode.toLowerCase() as 'audio' | 'image' | 'video' | 'text';

    let status: 'Authentic' | 'Manipulated' = 'Authentic';
    let confidenceScore = 60;
    let rationale = 'TruthLens AI Core (HuggingFace ZeroGPU)';
    let isSynthetic = false;
    let breakdown: Record<string, any> = {};

    try {
      if (mode === 'text') {
        const hfResult = await queryHfSpace('text', { text: targetUrl });
        status = hfResult.status;
        confidenceScore = hfResult.confidenceScore;
        isSynthetic = hfResult.isSynthetic;
        breakdown = hfResult.breakdown;
        rationale = `TruthLens ML Core (${hfResult.rawLabel})`;
      } else {
        const assetResp = await axios.get(targetUrl, {
          responseType: 'arraybuffer',
          timeout: 30000,
          headers: { 'User-Agent': 'Mozilla/5.0' },
        });

        const buffer = Buffer.from(assetResp.data);
        const hfResult = await queryHfSpace(mode, {
          buffer,
          filename: fileName,
        });

        status = hfResult.status;
        confidenceScore = hfResult.confidenceScore;
        isSynthetic = hfResult.isSynthetic;
        breakdown = hfResult.breakdown;
        rationale = `TruthLens ML Core (${hfResult.rawLabel})`;
      }

    } catch (hfErr: any) {
      console.warn('⚠️ [ANALYZE-GATEWAY] Primary HF Space engine error:', hfErr.message);
    }

    return res.json({
      success: true,
      data: {
        fileName,
        fileUrl: targetUrl,
        confidenceScore,
        status,
        detectionMode,
        breakdown,
      },
      is_synthetic: isSynthetic,
      status,
      confidence_score: confidenceScore,
      rationale,
      breakdown,
    });

  } catch (err: any) {
    console.error('🔴 General AI Gateway Failure:', err.message);
    return res.status(500).json({
      success: false,
      message: 'The AI engine failed to analyse this asset. Please try again.',
    });
  }
});

interface AnalyzeRequestBody {
  fileUrl?: string;
  url?: string;
  fileName: string;
  detectionMode: 'audio' | 'image' | 'video' | 'text';
}

export default router;