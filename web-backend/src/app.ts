import express, { Application, Request, Response } from 'express';
import cors from 'cors';
import dotenv from 'dotenv';
import authRoutes from './routes/auth';
import historyRoutes from './routes/history';
import detectionRoutes from './routes/detection';

// 1. Load system environment variables
dotenv.config();

// 2. Initialize the Express Application
const app: Application = express();

// 3. Mount Global Cross-Cutting Middlewares
app.use(cors());
app.use(express.json({ limit: '52mb' }));
app.use(express.urlencoded({ extended: true, limit: '52mb' }));

// 4. Mount API Modular Routes
app.use('/api/auth', authRoutes);
app.use('/api/history', historyRoutes);
app.use('/api/detection', detectionRoutes);

// 5. Mount /predict-council at root — matches what the frontend calls directly
app.use('/', detectionRoutes);

// 6. Base Health Check Endpoint
app.get('/health', (_req: Request, res: Response) => {
  res.json({
    status:  'ok',
    service: 'TruthLens Core Backend',
    engine:  'Node.js + HuggingFace ZeroGPU AI Core',
  });
});

app.get('/', (_req: Request, res: Response) => {
  res.json({
    success: true,
    message: 'Welcome to the TruthLens Core Web Backend API Engine.',
    status:  'Operational',
  });
});

// 7. Establish active runtime port listener
const PORT = process.env.PORT || 5000;

app.listen(PORT, () => {
  console.log(`🚀 TruthLens backend running on port ${PORT}`);
});

export default app;