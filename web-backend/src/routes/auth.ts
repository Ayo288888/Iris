import { Router, Request, Response } from 'express';
import jwt from 'jsonwebtoken';

const router = Router();

const generateToken = (id: string): string => {
  return jwt.sign(
    { id }, 
    process.env.JWT_SECRET || 'fallback_secret', 
    { expiresIn: '30d' }
  );
};

// Stateless Auth Routes for portfolio demo
router.post('/register', async (req: Request, res: Response): Promise<any> => {
  const { fullName, email } = req.body;
  const userId = 'demo-user-' + Date.now();
  return res.status(201).json({
    success: true,
    token: generateToken(userId),
    user: {
      id: userId,
      fullName: fullName || 'Portfolio User',
      email: email || 'user@example.com',
    }
  });
});

router.post('/login', async (req: Request, res: Response): Promise<any> => {
  const { email } = req.body;
  const userId = 'demo-user-login';
  return res.json({
    success: true,
    token: generateToken(userId),
    user: {
      id: userId,
      fullName: 'Portfolio User',
      email: email || 'user@example.com',
    }
  });
});

export default router;