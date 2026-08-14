import axios from 'axios';
import FormData from 'form-data';

const HF_SPACE_URL = process.env.HF_SPACE_URL || 'https://iloriayomide-truth-lens.hf.space';
const HF_TOKEN = process.env.HF_TOKEN || '';

export interface PredictionResult {
  status: 'Authentic' | 'Manipulated';
  confidenceScore: number;
  breakdown: Record<string, any>;
  isSynthetic: boolean;
  rawLabel: string;
}

/**
 * Sends media/text/URL to the Hugging Face Space ZeroGPU inference endpoints via Gradio API.
 */
export async function queryHfSpace(
  mode: 'image' | 'video' | 'audio' | 'text' | 'url',
  payload: { buffer?: Buffer; filename?: string; text?: string; url?: string }
): Promise<PredictionResult> {
  const endpointMap: Record<string, string> = {
    image: '/gradio_api/call/predict_image',
    video: '/gradio_api/call/predict_video',
    audio: '/gradio_api/call/predict_audio',
    text: '/gradio_api/call/predict_text',
    url: '/gradio_api/call/predict_url',
  };

  const endpoint = endpointMap[mode];
  if (!endpoint) {
    throw new Error(`Unsupported detection mode: ${mode}`);
  }

  const headers: Record<string, string> = {};
  if (HF_TOKEN) {
    headers['Authorization'] = `Bearer ${HF_TOKEN}`;
  }

  let inputData: any[] = [];

  if (mode === 'text') {
    inputData = [payload.text || ''];
  } else if (mode === 'url') {
    inputData = [payload.url || ''];
  } else if (payload.buffer) {
    // Upload media file to Gradio Space temporary storage
    const form = new FormData();
    form.append('files', payload.buffer, {
      filename: payload.filename || 'upload.bin',
    });

    const uploadResp = await axios.post(`${HF_SPACE_URL}/gradio_api/upload`, form, {
      headers: { ...form.getHeaders(), ...headers },
      timeout: 30000,
    });

    const uploadedFilePath = uploadResp.data?.[0];
    if (!uploadedFilePath) {
      throw new Error('Failed to upload media file asset to Hugging Face Space.');
    }

    inputData = [{ path: uploadedFilePath, meta: { _type: 'gradio.FileData' } }];
  }

  // 1. Trigger prediction call event
  const callResp = await axios.post(
    `${HF_SPACE_URL}${endpoint}`,
    { data: inputData },
    { headers, timeout: 30000 }
  );

  const eventId = callResp.data?.event_id;
  if (!eventId) {
    throw new Error('No event_id returned from Hugging Face Space.');
  }

  // 2. Poll output stream for completed prediction
  const resultResp = await axios.get(
    `${HF_SPACE_URL}${endpoint}/${eventId}`,
    { headers, timeout: 120000 }
  );

  const rawText = String(resultResp.data || '');
  const dataMatch = rawText.match(/data:\s*(\[.*\])/);
  if (!dataMatch) {
    throw new Error('Invalid event stream returned from Hugging Face Space.');
  }

  const [rawLabel, rawScore, rawBreakdownStr] = JSON.parse(dataMatch[1]);
  let breakdown: Record<string, any> = {};
  try {
    breakdown = typeof rawBreakdownStr === 'string' ? JSON.parse(rawBreakdownStr) : (rawBreakdownStr || {});
  } catch {}

  const isSynthetic = ['Manipulated', 'Fake', 'AI-Generated', 'Phishing'].includes(String(rawLabel));
  const status: 'Authentic' | 'Manipulated' = isSynthetic ? 'Manipulated' : 'Authentic';
  const confidenceScore = Math.round(Number(rawScore) || 60);

  return {
    status,
    confidenceScore,
    breakdown,
    isSynthetic,
    rawLabel: String(rawLabel),
  };
}
