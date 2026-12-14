import { z } from 'zod';

/**
 * Validates req.body against a strict Zod schema and strips/rejects unexpected fields.
 */
export function validateBody(schema) {
  return (req, res, next) => {
    const parsed = schema.safeParse(req.body);
    if (!parsed.success) {
      return res.status(400).json({
        error: 'Validation failed',
        details: parsed.error.issues.map((i) => ({
          field: i.path.join('.'),
          message: i.message,
        })),
      });
    }
    req.validatedBody = parsed.data;
    next();
  };
}

export const safeHttpsUrl = z
  .string()
  .trim()
  .url()
  .refine((val) => val.startsWith('https://'), {
    message: 'External URLs must use HTTPS protocol',
  });

export const safeImagePathOrHttpsUrl = z
  .string()
  .trim()
  .min(1)
  .max(400)
  .refine((val) => val.startsWith('/images/') || val.startsWith('https://'), {
    message: 'Image must be a local /images/ asset or an HTTPS URL',
  });
