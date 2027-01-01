import { dev } from '$app/environment';
import { error } from '@sveltejs/kit';

// Early mock lessons, kept for local work. They include a league of same-rank
// players, which Riot's rules on ranking alternatives rule out in public.
export const load = () => {
	if (!dev) throw error(404, 'Not found');
};
