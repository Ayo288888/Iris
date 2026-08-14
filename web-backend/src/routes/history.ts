import { Router, Request, Response } from 'express';
import { protect } from '../middleware/auth';

const router = Router();

// ==========================================
// ROUTE: GET /api/telemetry/history
// DESC:  Stateless / In-memory scan telemetry
// ==========================================
router.get('/', protect, async (_req: Request, res: Response): Promise<any> => {
  return res.json([]);
});

router.delete('/clear', protect, async (_req: Request, res: Response): Promise<any> => {
  return res.json({
    success: true,
    message: 'Telemetry cleared.'
  });
});

router.delete('/:id', protect, async (_req: Request, res: Response): Promise<any> => {
  return res.json({
    success: true,
    message: 'Entry removed.'
  });
});

export default router;