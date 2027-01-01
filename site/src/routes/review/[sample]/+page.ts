import { error } from '@sveltejs/kit';
import { getSample } from '$lib/game/walkthrough';
import type { PageLoad } from './$types';

export const load: PageLoad = ({ params }) => {
	const sample = getSample(params.sample);
	if (!sample) throw error(404, 'No sample game here');
	return { sample };
};
