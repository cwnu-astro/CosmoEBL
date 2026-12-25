import type { APIRoute } from 'astro';
import license from '../../../../LICENSE?raw';

// Read the repository's license so the website always serves the same terms.
export const GET: APIRoute = () =>
  new Response(license, {
    headers: { 'Content-Type': 'text/plain; charset=utf-8' },
  });
