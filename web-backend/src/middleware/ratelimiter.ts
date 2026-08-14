import { Request, Response, NextFunction } from 'express';

// In-memory rate limiting store for stateless portfolio mode
const scanCounts: Record<string, { count: number; resetTime: number }> = {};

export const checkRateLimit = async (
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void | Response> => {
  try {
    const isLoggedIn = !!req.user;
    const identifier = isLoggedIn ? req.user!.id : (req.ip || 'unknown-guest');
    const maxAllowedScans = isLoggedIn ? 50 : 20;

    const now = Date.now();
    const userRecord = scanCounts[identifier];

    if (!userRecord || now > userRecord.resetTime) {
      scanCounts[identifier] = { count: 1, resetTime: now + 24 * 60 * 60 * 1000 };
      return next();
    }

    if (userRecord.count >= maxAllowedScans) {
      return res.status(429).json({
        success: false,
        message: 'Daily scan limit reached. Please try again tomorrow.',
        scansUsed: userRecord.count,
        limit: maxAllowedScans,
      });
    }

    userRecord.count += 1;
    return next();
  } catch (error) {
    console.error('🔴 Rate Limiter Error:', (error as Error).message);
    return next();
  }
};